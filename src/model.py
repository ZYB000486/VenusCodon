from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModel, AutoTokenizer

from .codon import AA_PAD, AA_TO_ID, GRID_PAD_ID, MASK_ID, PAD_ID, VOCAB_SIZE


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 4096, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        positions = torch.arange(max_seq_len).float()
        freqs = torch.einsum("i,j->ij", positions, inv_freq)
        emb = torch.repeat_interleave(freqs, 2, dim=-1)
        self.register_buffer("cos", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.size(-2)
        cos = self.cos[:, :, :seq_len, :].to(dtype=q.dtype, device=q.device)
        sin = self.sin[:, :, :seq_len, :].to(dtype=q.dtype, device=q.device)
        return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class SMDMBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_dim: int, dropout: float) -> None:
        super().__init__()
        if dim % n_heads:
            raise ValueError("dim must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.w1 = nn.Linear(dim, mlp_dim, bias=False)
        self.w3 = nn.Linear(dim, mlp_dim, bias=False)
        self.w2 = nn.Linear(mlp_dim, dim, bias=False)
        self.dropout = dropout

    def init_weights(self, n_layer: int) -> None:
        dim = self.qkv.in_features
        for module in (self.qkv, self.proj, self.w1, self.w2, self.w3):
            nn.init.normal_(module.weight, mean=0.0, std=math.sqrt(2.0 / 5.0 / dim))
        nn.init.normal_(self.proj.weight, mean=0.0, std=1.0 / math.sqrt(dim) / n_layer)
        nn.init.normal_(self.w2.weight, mean=0.0, std=1.0 / math.sqrt(dim) / n_layer)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        batch, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(batch, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = rope(q, k)
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn = attn.transpose(1, 2).contiguous().view(batch, seq_len, dim)
        x = x + self.proj(attn)
        h = self.norm2(x)
        x = x + self.w2(F.silu(self.w1(h)) * self.w3(h))
        return x


class LastLayerMix(nn.Module):
    def __init__(self, hidden_size: int, n_layers: int) -> None:
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(n_layers)])
        self.logits = nn.Parameter(torch.zeros(n_layers))
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, hidden_states: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        selected = hidden_states[-len(self.norms) :]
        weights = torch.softmax(self.logits, dim=0)
        mixed = None
        for weight, norm, hidden in zip(weights, self.norms, selected):
            value = norm(hidden)
            mixed = value * weight if mixed is None else mixed + value * weight
        return mixed * self.scale


class ESMCodonDenoiser(nn.Module):
    def __init__(
        self,
        esm_model_dir: str,
        num_species: int,
        num_clades: int,
        max_positions: int = 1024,
        decoder_dim: int = 1024,
        decoder_layers: int = 12,
        decoder_heads: int = 16,
        decoder_mlp_dim: int = 4096,
        last_n_esm_layers: int = 8,
        species_dropout: float = 0.1,
        clade_dropout: float = 0.1,
        dropout: float = 0.05,
        checkpoint_esm: bool = True,
        checkpoint_decoder: bool = True,
    ) -> None:
        super().__init__()
        self.esm = AutoModel.from_pretrained(
            esm_model_dir,
            local_files_only=True,
            add_pooling_layer=False,
        )
        if hasattr(self.esm, "contact_head"):
            for param in self.esm.contact_head.parameters():
                param.requires_grad = False
        if hasattr(self.esm.config, "use_cache"):
            self.esm.config.use_cache = False
        self.esm.config.output_hidden_states = True
        if checkpoint_esm and hasattr(self.esm, "gradient_checkpointing_enable"):
            self.esm.gradient_checkpointing_enable()
        tokenizer = AutoTokenizer.from_pretrained(esm_model_dir, local_files_only=True)
        self.esm_vocab = tokenizer.get_vocab()
        esm_dim = int(self.esm.config.hidden_size)
        max_esm_positions = int(getattr(self.esm.config, "max_position_embeddings", max_positions + 2))
        if max_positions + 2 > max_esm_positions:
            raise ValueError(f"max_positions={max_positions} exceeds ESM limit {max_esm_positions - 2}")

        self.register_buffer("aa_to_esm", self._build_aa_to_esm(self.esm_vocab), persistent=False)
        self.esm_pad_id = int(self.esm_vocab["<pad>"])
        self.esm_cls_id = int(self.esm_vocab["<cls>"])
        self.esm_eos_id = int(self.esm_vocab["<eos>"])
        self.stop_hidden = nn.Parameter(torch.zeros(esm_dim))

        self.layer_mix = LastLayerMix(esm_dim, last_n_esm_layers)
        self.esm_to_decoder = nn.Linear(esm_dim, decoder_dim, bias=False)
        self.condition_gate = nn.Parameter(torch.ones(decoder_dim))
        self.mask_ratio_proj = nn.Linear(1, decoder_dim, bias=False)

        self.codon_emb = nn.Embedding(VOCAB_SIZE, decoder_dim, padding_idx=GRID_PAD_ID)
        self.species_emb = nn.Embedding(num_species + 1, decoder_dim)
        self.clade_emb = nn.Embedding(num_clades + 1, decoder_dim)
        self.null_species_id = num_species
        self.null_clade_id = 0
        self.species_dropout = species_dropout
        self.clade_dropout = clade_dropout

        self.rope = RotaryEmbedding(decoder_dim // decoder_heads, max_seq_len=max_positions)
        self.blocks = nn.ModuleList(
            [SMDMBlock(decoder_dim, decoder_heads, decoder_mlp_dim, dropout) for _ in range(decoder_layers)]
        )
        self.norm = RMSNorm(decoder_dim)
        self.lm_head = nn.Linear(decoder_dim, VOCAB_SIZE, bias=False)
        self.checkpoint_decoder = checkpoint_decoder
        self.init_decoder_weights(decoder_layers)

    @staticmethod
    def _build_aa_to_esm(esm_vocab: Dict[str, int]) -> torch.Tensor:
        aa_vocab_size = max(AA_TO_ID.values()) + 1
        mapping = torch.full((aa_vocab_size,), int(esm_vocab["<pad>"]), dtype=torch.long)
        fallback_id = int(esm_vocab["<mask>"])
        for aa, aa_id in AA_TO_ID.items():
            mapping[aa_id] = int(esm_vocab.get(aa, fallback_id))
        return mapping

    def init_decoder_weights(self, layers: int) -> None:
        emb_std = math.sqrt(2.0 / 5.0 / self.codon_emb.embedding_dim)
        for emb in (self.codon_emb, self.species_emb, self.clade_emb):
            nn.init.normal_(emb.weight, mean=0.0, std=emb_std)
        nn.init.normal_(self.esm_to_decoder.weight, mean=0.0, std=emb_std)
        nn.init.zeros_(self.mask_ratio_proj.weight)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=emb_std)
        nn.init.normal_(self.stop_hidden, mean=0.0, std=1.0 / math.sqrt(self.stop_hidden.numel()))
        for block in self.blocks:
            block.init_weights(layers)

    def _apply_condition_dropout(self, species: torch.Tensor, clade: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        species = species.clone()
        clade = clade.clone()
        if self.training and self.species_dropout > 0:
            drop = torch.rand_like(species.float()) < self.species_dropout
            species = torch.where(drop, torch.full_like(species, self.null_species_id), species)
        if self.training and self.clade_dropout > 0:
            drop = torch.rand_like(clade.float()) < self.clade_dropout
            clade = torch.where(drop, torch.full_like(clade, -1), clade)
        clade = torch.where(clade.ge(0), clade + 1, torch.zeros_like(clade))
        return species, clade

    def encode_aa(self, aa_ids: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = aa_ids.shape
        valid = aa_ids.ne(AA_PAD)
        lengths = valid.sum(dim=1)
        mapped = self.aa_to_esm[aa_ids.clamp_min(0)]
        input_ids = torch.full(
            (batch_size, seq_len + 2),
            self.esm_pad_id,
            dtype=torch.long,
            device=aa_ids.device,
        )
        attention_mask = torch.zeros_like(input_ids)
        input_ids[:, 0] = self.esm_cls_id
        attention_mask[:, 0] = 1
        input_ids[:, 1 : seq_len + 1] = torch.where(
            valid,
            mapped,
            torch.full_like(mapped, self.esm_pad_id),
        )
        attention_mask[:, 1 : seq_len + 1] = valid.long()
        eos_pos = lengths + 1
        input_ids.scatter_(1, eos_pos[:, None], self.esm_eos_id)
        attention_mask.scatter_(1, eos_pos[:, None], 1)
        output = self.esm(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, return_dict=True)
        mixed = self.layer_mix(tuple(h[:, 1 : seq_len + 1] for h in output.hidden_states))
        stop_id = AA_TO_ID["*"]
        stop_mask = aa_ids.eq(stop_id).unsqueeze(-1)
        mixed = torch.where(stop_mask, self.stop_hidden.view(1, 1, -1).to(mixed.dtype), mixed)
        return self.esm_to_decoder(mixed)

    def encode(
        self,
        aa_ids: torch.Tensor,
        codon_grid: torch.Tensor,
        species: torch.Tensor,
        clade: torch.Tensor,
        mask_ratio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        aa_context = self.encode_aa(aa_ids)
        species, clade = self._apply_condition_dropout(species, clade)
        padding = aa_ids.eq(AA_PAD) | codon_grid.eq(GRID_PAD_ID)
        if mask_ratio is None:
            valid = ~padding
            masked = valid & codon_grid.eq(GRID_MASK_ID)
            mask_ratio = masked.sum(dim=1).to(aa_context.dtype) / valid.sum(dim=1).clamp_min(1).to(aa_context.dtype)
        ratio_context = self.mask_ratio_proj(mask_ratio.to(aa_context.dtype).view(-1, 1)).unsqueeze(1)
        x = (
            self.codon_emb(codon_grid)
            + self.species_emb(species).unsqueeze(1)
            + self.clade_emb(clade).unsqueeze(1)
            + aa_context * self.condition_gate.view(1, 1, -1)
            + ratio_context
        )
        attn_mask = None
        if padding.any():
            attn_mask = torch.zeros((padding.size(0), 1, 1, padding.size(1)), dtype=x.dtype, device=x.device)
            attn_mask = attn_mask.masked_fill(padding[:, None, None, :], torch.finfo(x.dtype).min)
        for block in self.blocks:
            if self.training and self.checkpoint_decoder:
                x = checkpoint(block, x, self.rope, attn_mask, use_reentrant=False)
            else:
                x = block(x, self.rope, attn_mask)
        return x

    def forward(
        self,
        aa_ids: torch.Tensor,
        codon_grid: torch.Tensor,
        species: torch.Tensor,
        clade: torch.Tensor,
        mask_ratio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        encoded = self.encode(aa_ids, codon_grid, species, clade, mask_ratio)
        logits = self.lm_head(self.norm(encoded))
        logits[..., PAD_ID] = -1e9
        logits[..., MASK_ID] = -1e9
        return logits


def parameter_count(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(
        param.numel()
        for param in model.parameters()
        if (param.requires_grad or not trainable_only)
    )
