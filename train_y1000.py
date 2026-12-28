#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from src.codon import AA_PAD, AA_TO_ID, GRID_MASK_ID, GRID_PAD_ID, VOCAB_SIZE, build_legal_tables
from src.data import load_maps, prepare_packed_splits, scan_maps, write_maps
from src.model import ESMCodonDenoiser, parameter_count


DEFAULT_MAX_TOKENS_PER_GPU = 544 * 1024


def load_config(path: str | Path) -> Dict[str, Any]:
    config_path = Path(path).resolve()
    with open(config_path) as handle:
        cfg = json.load(handle)
    cfg["_config_path"] = str(config_path)
    cfg["_config_dir"] = str(config_path.parent)
    return cfg


def resolve_path(cfg: Dict[str, Any], value: str | Path | None, default: str | Path) -> Path:
    path = Path(default if value is None else value)
    if not path.is_absolute():
        path = Path(cfg["_config_dir"]) / path
    return path


def build_model_from_config(cfg: Dict[str, Any]) -> ESMCodonDenoiser:
    return ESMCodonDenoiser(
        esm_model_dir=cfg["esm_model_dir"],
        num_species=int(cfg.get("num_species", 1154)),
        num_clades=int(cfg.get("num_clades", 108)),
        max_positions=int(cfg.get("max_codons", 1024)),
        decoder_dim=int(cfg.get("decoder_d_model", 1024)),
        decoder_layers=int(cfg.get("decoder_layers", 12)),
        decoder_heads=int(cfg.get("decoder_heads", 16)),
        decoder_mlp_dim=int(cfg.get("decoder_mlp_dim", 4096)),
        last_n_esm_layers=int(cfg.get("last_n_esm_layers", 8)),
        species_dropout=float(cfg.get("species_dropout", 0.1)),
        clade_dropout=float(cfg.get("clade_dropout", 0.1)),
        dropout=float(cfg.get("dropout", 0.05)),
        checkpoint_esm=bool(cfg.get("checkpoint_esm", True)),
        checkpoint_decoder=bool(cfg.get("checkpoint_decoder", True)),
    )


def make_synthetic_batch(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    legal_ids: torch.Tensor,
    legal_mask: torch.Tensor,
    mask_frac: float = 0.5,
    mask_policy: str = "bernoulli",
    mask_sampler: str = "random",
    all_mask_prob: float = 0.0,
) -> Dict[str, torch.Tensor]:
    aa_max = max(AA_TO_ID.values()) - 1
    aa_ids = torch.randint(1, aa_max + 1, (batch_size, seq_len), device=device)
    candidate_ids = legal_ids[aa_ids]
    candidate_mask = legal_mask[aa_ids]
    candidate_counts = candidate_mask.sum(dim=-1).clamp_min(1)
    choice = torch.floor(torch.rand((batch_size, seq_len), device=device) * candidate_counts.float()).long()
    target = candidate_ids.gather(-1, choice.unsqueeze(-1)).squeeze(-1)
    lengths = torch.full((batch_size,), seq_len, dtype=torch.long, device=device)
    valid = torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
    mask = sample_mask(
        lengths,
        valid,
        mask_policy=mask_policy,
        mask_frac=mask_frac,
        mask_sampler=mask_sampler,
        all_mask_prob=all_mask_prob,
    )
    codon_grid = target.clone()
    codon_grid[mask] = GRID_MASK_ID
    mask_counts = mask.sum(dim=1).to(torch.float32)
    sequence_lengths = lengths.to(torch.float32)
    species = torch.randint(0, 1154, (batch_size,), device=device)
    clade = torch.randint(-1, 108, (batch_size,), device=device)
    return {
        "aa_ids": aa_ids,
        "codon_grid": codon_grid,
        "target": target,
        "species": species,
        "clade": clade,
        "mask": mask,
        "mask_counts": mask_counts,
        "mask_ratio": mask_counts / sequence_lengths.clamp_min(1.0),
        "sequence_lengths": sequence_lengths,
        "valid_tokens": torch.tensor(batch_size * seq_len, device=device, dtype=torch.float64),
    }


def normalize_mask_policy(mask_policy: str | None) -> str:
    policy = (mask_policy or "bernoulli").lower().replace("-", "_")
    aliases = {
        "fixed": "bernoulli",
        "fixed_frac": "bernoulli",
        "bernoulli_50": "bernoulli",
        "uniform": "uniform_count",
        "uniform_n": "uniform_count",
        "mdm": "uniform_count",
        "mdm_elbo": "uniform_count",
        "mdm_uniform": "uniform_count",
        "mdm_uniform_count": "uniform_count",
    }
    policy = aliases.get(policy, policy)
    if policy not in {"bernoulli", "uniform_count"}:
        raise ValueError(f"unsupported mask_policy: {mask_policy}")
    return policy


def normalize_mask_sampler(mask_sampler: str | None) -> str:
    sampler = (mask_sampler or "random").lower().replace("-", "_")
    aliases = {
        "rand": "random",
        "uniform": "random",
        "ld": "low_discrepancy",
        "lowdisc": "low_discrepancy",
        "low_discrepancy_sampler": "low_discrepancy",
        "stratified": "low_discrepancy",
    }
    sampler = aliases.get(sampler, sampler)
    if sampler not in {"random", "low_discrepancy"}:
        raise ValueError(f"unsupported mask_sampler: {mask_sampler}")
    return sampler


def normalize_loss_weighting(loss_weighting: str | None) -> str:
    weighting = (loss_weighting or "masked_token_mean").lower().replace("-", "_")
    aliases = {
        "token_mean": "masked_token_mean",
        "legacy": "masked_token_mean",
        "old": "masked_token_mean",
        "elbo": "mdm_elbo",
        "discrete_elbo": "mdm_elbo",
        "uniform_count_elbo": "mdm_elbo",
        "sequence_mean": "mdm_elbo",
    }
    weighting = aliases.get(weighting, weighting)
    if weighting not in {"masked_token_mean", "mdm_elbo"}:
        raise ValueError(f"unsupported loss_weighting: {loss_weighting}")
    return weighting


def resolve_mask_policy(args: argparse.Namespace, cfg: Dict[str, Any]) -> str:
    return normalize_mask_policy(getattr(args, "mask_policy", None) or cfg.get("mask_policy", "bernoulli"))


def resolve_mask_sampler(args: argparse.Namespace, cfg: Dict[str, Any]) -> str:
    return normalize_mask_sampler(getattr(args, "mask_sampler", None) or cfg.get("mask_sampler", "random"))


def resolve_loss_weighting(args: argparse.Namespace, cfg: Dict[str, Any]) -> str:
    configured = getattr(args, "loss_weighting", None) or cfg.get("loss_weighting")
    if configured is None and "elbo" in str(cfg.get("objective", "")).lower():
        configured = "mdm_elbo"
    return normalize_loss_weighting(configured)


def resolve_mask_frac(args: argparse.Namespace, cfg: Dict[str, Any]) -> float:
    value = getattr(args, "mask_frac", None)
    if value is None:
        value = cfg.get("mask_frac", 0.5)
    return float(0.5 if value is None else value)


def resolve_all_mask_prob(args: argparse.Namespace, cfg: Dict[str, Any]) -> float:
    value = getattr(args, "all_mask_prob", None)
    if value is None:
        value = cfg.get("all_mask_prob", 0.0)
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"all_mask_prob must be in [0, 1], got {value}")
    return value


def sample_mask(
    lengths: torch.Tensor,
    valid: torch.Tensor,
    *,
    mask_policy: str,
    mask_frac: float = 0.5,
    mask_sampler: str = "random",
    all_mask_prob: float = 0.0,
) -> torch.Tensor:
    policy = normalize_mask_policy(mask_policy)
    sampler = normalize_mask_sampler(mask_sampler)
    if not 0.0 <= float(all_mask_prob) <= 1.0:
        raise ValueError(f"all_mask_prob must be in [0, 1], got {all_mask_prob}")
    batch_size, max_len = valid.shape
    if policy == "uniform_count":
        scores = torch.rand((batch_size, max_len), device=valid.device)
        scores = scores.masked_fill(~valid, float("inf"))
        if sampler == "low_discrepancy":
            # Stratified samples cover [0, 1) once per batch, then are randomly
            # assigned to rows. This preserves the uniform marginal for n while
            # reducing batch-to-batch variance in masked-count coverage.
            offset = torch.rand((), device=valid.device)
            u = (torch.arange(batch_size, dtype=torch.float32, device=valid.device) + offset) / float(batch_size)
            u = u[torch.randperm(batch_size, device=valid.device)]
        else:
            u = torch.rand((batch_size,), device=valid.device)
        counts = torch.floor(u * lengths.float()).long() + 1
        order = scores.argsort(dim=1)
        ranks = order.argsort(dim=1)
        mask = (ranks < counts[:, None]) & valid
    else:
        mask = (torch.rand((batch_size, max_len), device=valid.device) < mask_frac) & valid
        empty_rows = mask.sum(dim=1).eq(0)
        if empty_rows.any():
            rows = empty_rows.nonzero(as_tuple=False).flatten()
            forced_pos = torch.floor(torch.rand((rows.numel(),), device=valid.device) * lengths[rows].float()).long()
            mask[rows, forced_pos] = True
    if all_mask_prob > 0.0:
        full_rows = torch.rand((batch_size,), device=valid.device) < float(all_mask_prob)
        if full_rows.any():
            mask[full_rows] = valid[full_rows]
    return mask


def denoising_stats(
    logits: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    legal_ids: torch.Tensor,
    legal_mask: torch.Tensor,
    token_to_local: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mask = batch["mask"]
    mask_positions = mask.nonzero(as_tuple=False)
    row_idx = mask_positions[:, 0]
    aa_masked = batch["aa_ids"][mask]
    target = batch["target"][mask]
    selected_logits = logits[mask]
    candidates = legal_ids[aa_masked]
    candidate_valid = legal_mask[aa_masked]
    candidate_logits = selected_logits.gather(1, candidates)
    candidate_logits = candidate_logits.masked_fill(~candidate_valid, -1e9)
    target_local = token_to_local[aa_masked, target]
    loss_vec = F.cross_entropy(candidate_logits.float(), target_local, reduction="none")
    pred_local = candidate_logits.argmax(dim=-1)
    pred = candidates.gather(1, pred_local[:, None]).squeeze(1)
    correct = pred.eq(target).sum().to(torch.float64)
    masked = mask.sum().to(torch.float64)
    return loss_vec, correct, masked, row_idx


def denoising_loss_stats(
    logits: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    legal_ids: torch.Tensor,
    legal_mask: torch.Tensor,
    token_to_local: torch.Tensor,
    loss_weighting: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    loss_vec, correct, masked, row_idx = denoising_stats(logits, batch, legal_ids, legal_mask, token_to_local)
    weighting = normalize_loss_weighting(loss_weighting)
    if weighting == "mdm_elbo":
        mask_counts = batch["mask_counts"].to(loss_vec.device, dtype=loss_vec.dtype).clamp_min(1.0)
        sequence_lengths = batch["sequence_lengths"].to(loss_vec.device, dtype=loss_vec.dtype).clamp_min(1.0)
        weighted = loss_vec * (sequence_lengths[row_idx] / mask_counts[row_idx])
        loss_numer = weighted.sum()
        loss_denom = sequence_lengths.sum()
    else:
        loss_numer = loss_vec.sum()
        loss_denom = masked.to(loss_vec.dtype).clamp_min(1.0)
    return loss_numer, loss_denom, correct, masked, loss_vec.sum()


def denoising_loss(
    logits: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    legal_ids: torch.Tensor,
    legal_mask: torch.Tensor,
    token_to_local: torch.Tensor,
    loss_weighting: str = "masked_token_mean",
) -> torch.Tensor:
    loss_numer, loss_denom, _correct, _masked, _unweighted = denoising_loss_stats(
        logits,
        batch,
        legal_ids,
        legal_mask,
        token_to_local,
        loss_weighting,
    )
    return loss_numer / loss_denom.clamp_min(1.0)


def configure_cuda(device_index: int | None = None) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if device_index is not None:
        torch.cuda.set_device(device_index)
        device = torch.device(f"cuda:{device_index}")
    else:
        device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    return device


def setup_distributed() -> Tuple[torch.device, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group(backend="nccl")
        device = configure_cuda(local_rank)
        return device, dist.get_rank(), local_rank, world_size
    return configure_cuda(), 0, 0, 1


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_rank0(rank: int) -> bool:
    return rank == 0


class PackedSplit:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"missing packed split: {self.path}")
        data = torch.load(self.path, map_location="cpu")
        self.aa = data["aa"]
        self.codon = data["codon"]
        self.offsets = data["offsets"]
        self.lengths = data["lengths"].to(torch.int32)
        self.species = data["species"]
        self.clade = data["clade"]
        self.num_records = int(self.lengths.numel())
        self.num_tokens = int(self.lengths.to(torch.int64).sum().item())

    def collate(
        self,
        indices: Sequence[int],
        device: torch.device,
        mask_frac: float,
        mask_policy: str = "bernoulli",
        mask_sampler: str = "random",
        all_mask_prob: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        if not indices:
            raise ValueError("empty batch")
        lengths = [int(self.lengths[idx]) for idx in indices]
        batch_size = len(indices)
        max_len = max(lengths)
        aa = torch.full((batch_size, max_len), AA_PAD, dtype=torch.long)
        target = torch.full((batch_size, max_len), GRID_PAD_ID, dtype=torch.long)
        species = torch.empty((batch_size,), dtype=torch.long)
        clade = torch.empty((batch_size,), dtype=torch.long)
        for row, idx in enumerate(indices):
            length = lengths[row]
            offset = int(self.offsets[idx])
            aa[row, :length] = self.aa[offset : offset + length].to(torch.long)
            target[row, :length] = self.codon[offset : offset + length].to(torch.long)
            species[row] = int(self.species[idx])
            clade[row] = int(self.clade[idx])

        aa = aa.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        species = species.to(device, non_blocking=True)
        clade = clade.to(device, non_blocking=True)
        lengths_tensor = torch.tensor(lengths, dtype=torch.long, device=device)
        positions = torch.arange(max_len, device=device).unsqueeze(0)
        valid = positions.lt(lengths_tensor.unsqueeze(1))
        mask = sample_mask(
            lengths_tensor,
            valid,
            mask_policy=mask_policy,
            mask_frac=mask_frac,
            mask_sampler=mask_sampler,
            all_mask_prob=all_mask_prob,
        )
        codon_grid = target.clone()
        codon_grid[mask] = GRID_MASK_ID
        mask_counts = mask.sum(dim=1).to(torch.float32)
        sequence_lengths = lengths_tensor.to(torch.float32)
        return {
            "aa_ids": aa,
            "codon_grid": codon_grid,
            "target": target,
            "species": species,
            "clade": clade,
            "mask": mask,
            "mask_counts": mask_counts,
            "mask_ratio": mask_counts / sequence_lengths.clamp_min(1.0),
            "sequence_lengths": sequence_lengths,
            "valid_tokens": torch.tensor(sum(lengths), dtype=torch.float64, device=device),
        }


def make_batches(
    lengths: torch.Tensor,
    max_tokens: int,
    *,
    seed: int,
    shuffle: bool,
    bucket_records: int = 8192,
) -> List[List[int]]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    num_records = int(lengths.numel())
    if num_records == 0:
        return []
    lengths_i32 = lengths.to(torch.int32)
    order = torch.argsort(lengths_i32)
    generator = torch.Generator()
    generator.manual_seed(seed)
    num_buckets = math.ceil(num_records / bucket_records)
    bucket_order = torch.randperm(num_buckets, generator=generator).tolist() if shuffle else list(range(num_buckets))
    batches: List[List[int]] = []
    for bucket_id in bucket_order:
        start = bucket_id * bucket_records
        end = min(start + bucket_records, num_records)
        bucket = order[start:end]
        if shuffle:
            bucket = bucket[torch.randperm(bucket.numel(), generator=generator)]
        current: List[int] = []
        current_max = 0
        for idx in bucket.tolist():
            length = int(lengths_i32[idx])
            next_max = max(current_max, length)
            if current and next_max * (len(current) + 1) > max_tokens:
                batches.append(current)
                current = [idx]
                current_max = length
            else:
                current.append(idx)
                current_max = next_max
        if current:
            batches.append(current)
    if shuffle and len(batches) > 1:
        perm = torch.randperm(len(batches), generator=generator).tolist()
        batches = [batches[idx] for idx in perm]
    return batches


def distribute_batches(
    batches: List[List[int]],
    rank: int,
    world_size: int,
    *,
    drop_remainder: bool,
) -> List[List[int]]:
    if world_size <= 1:
        return batches
    usable = (len(batches) // world_size) * world_size if drop_remainder else len(batches)
    return batches[rank:usable:world_size]


def _is_no_decay(name: str) -> bool:
    lowered = name.lower()
    return name.endswith(".bias") or "norm" in lowered or "layernorm" in lowered or "layer_norm" in lowered


def _esm_depth_from_top(name: str, num_layers: int) -> int:
    match = re.match(r"esm\.encoder\.layer\.(\d+)\.", name)
    if match:
        layer_idx = int(match.group(1))
        return max(0, num_layers - 1 - layer_idx)
    return num_layers


def build_optimizer(model: ESMCodonDenoiser, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    weight_decay = float(cfg.get("weight_decay", 0.01))
    decoder_peak_lr = float(cfg.get("decoder_peak_lr", 1e-4))
    decoder_min_lr = float(cfg.get("decoder_min_lr", 1e-5))
    esm_peak_lr = float(cfg.get("esm_peak_lr", 8e-6))
    esm_layer_decay = float(cfg.get("esm_layer_decay", 0.96))
    esm_min_lr_scale = float(cfg.get("esm_min_lr_scale", 0.2))
    num_esm_layers = int(getattr(model.esm.config, "num_hidden_layers", 30))

    grouped: Dict[Tuple[float, float, float], List[torch.nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if _is_no_decay(name) else weight_decay
        if name.startswith("esm."):
            scale = esm_layer_decay ** _esm_depth_from_top(name, num_esm_layers)
            peak_lr = esm_peak_lr * scale
            min_lr = peak_lr * esm_min_lr_scale
        else:
            peak_lr = decoder_peak_lr
            min_lr = decoder_min_lr
        grouped.setdefault((peak_lr, min_lr, wd), []).append(param)

    groups = [
        {"params": params, "lr": 0.0, "peak_lr": peak_lr, "min_lr": min_lr, "weight_decay": wd}
        for (peak_lr, min_lr, wd), params in grouped.items()
    ]
    kwargs = {"betas": (0.9, 0.95), "eps": 1e-8}
    try:
        return torch.optim.AdamW(groups, fused=True, **kwargs)
    except TypeError:
        return torch.optim.AdamW(groups, **kwargs)
    except RuntimeError:
        return torch.optim.AdamW(groups, **kwargs)


def set_optimizer_lrs(
    optimizer: torch.optim.Optimizer,
    step: int,
    total_steps: int,
    warmup_steps: int,
) -> None:
    total_steps = max(total_steps, 1)
    warmup_steps = max(warmup_steps, 1)
    for group in optimizer.param_groups:
        peak_lr = float(group["peak_lr"])
        min_lr = float(group["min_lr"])
        if step <= warmup_steps:
            lr = peak_lr * step / warmup_steps
        else:
            denom = max(total_steps - warmup_steps, 1)
            progress = min(1.0, max(0.0, (step - warmup_steps) / denom))
            lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
        group["lr"] = lr


def reduce_values(values: Sequence[float], device: torch.device, world_size: int) -> List[float]:
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    if world_size > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return [float(x) for x in tensor.cpu().tolist()]


def reduce_max_value(value: float, device: torch.device, world_size: int) -> float:
    tensor = torch.tensor([value], dtype=torch.float64, device=device)
    if world_size > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return float(tensor.item())


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    with open(path, "a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def save_model_checkpoint(
    output_dir: Path,
    model: torch.nn.Module,
    cfg: Dict[str, Any],
    payload: Dict[str, Any],
    name: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    unwrapped = model.module if hasattr(model, "module") else model
    state = {key: value.detach().cpu() for key, value in unwrapped.state_dict().items()}
    checkpoint = {
        "model": state,
        "config": {key: value for key, value in cfg.items() if not key.startswith("_")},
        "payload": payload,
    }
    target = output_dir / name
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(target)


def load_model_checkpoint(model: torch.nn.Module, checkpoint_path: str | Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = [
        name
        for name in missing
        if name.startswith("esm.contact_head.") or name.startswith("mask_ratio_proj.")
    ]
    real_missing = [name for name in missing if name not in allowed_missing]
    if real_missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={real_missing}, unexpected={unexpected}")


def plot_validation_curves(log_path: Path, output_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(json.dumps({"event": "plot_skipped", "reason": str(exc)}), flush=True)
        return

    validations = []
    train_steps = []
    if not log_path.exists():
        return
    with open(log_path) as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("event") == "validation":
                validations.append(record)
            elif record.get("event") == "train_step":
                train_steps.append(record)
    if not validations:
        return

    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    steps = [record["global_step"] for record in validations]
    val_loss = [record["val_loss"] for record in validations]
    val_acc = [record["val_masked_token_accuracy"] for record in validations]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(steps, val_loss, marker="o", linewidth=1.5)
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("val loss")
    axes[0].grid(alpha=0.25)
    axes[1].plot(steps, val_acc, marker="o", linewidth=1.5)
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("val masked accuracy")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "validation_curves.png", dpi=180)
    plt.close(fig)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataset: PackedSplit,
    batches: Sequence[Sequence[int]],
    device: torch.device,
    amp_dtype: torch.dtype,
    legal_ids: torch.Tensor,
    legal_mask: torch.Tensor,
    token_to_local: torch.Tensor,
    mask_frac: float,
    mask_policy: str,
    mask_sampler: str,
    all_mask_prob: float,
    loss_weighting: str,
    world_size: int,
) -> Dict[str, float]:
    model.eval()
    local_loss_numer = 0.0
    local_loss_denom = 0.0
    local_unweighted_nll = 0.0
    local_correct = 0.0
    local_masked = 0.0
    local_tokens = 0.0
    started = time.time()
    for batch_indices in batches:
        batch = dataset.collate(batch_indices, device, mask_frac, mask_policy, mask_sampler, all_mask_prob)
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits = model(
                batch["aa_ids"],
                batch["codon_grid"],
                batch["species"],
                batch["clade"],
                batch["mask_ratio"],
            )
            loss_numer, loss_denom, correct, masked, unweighted_nll = denoising_loss_stats(
                logits,
                batch,
                legal_ids,
                legal_mask,
                token_to_local,
                loss_weighting,
            )
        local_loss_numer += float(loss_numer.item())
        local_loss_denom += float(loss_denom.item())
        local_unweighted_nll += float(unweighted_nll.item())
        local_correct += float(correct.item())
        local_masked += float(masked.item())
        local_tokens += float(batch["valid_tokens"].item())
    loss_numer, loss_denom, unweighted_nll, correct, masked, tokens = reduce_values(
        [local_loss_numer, local_loss_denom, local_unweighted_nll, local_correct, local_masked, local_tokens],
        device,
        world_size,
    )
    loss = loss_numer / max(loss_denom, 1.0)
    unweighted_loss = unweighted_nll / max(masked, 1.0)
    model.train()
    return {
        "val_loss": loss,
        "val_perplexity": math.exp(min(loss, 50.0)),
        "val_unweighted_masked_ce": unweighted_loss,
        "val_unweighted_perplexity": math.exp(min(unweighted_loss, 50.0)),
        "val_masked_token_accuracy": correct / max(masked, 1.0),
        "val_masked_tokens": masked,
        "val_tokens": tokens,
        "val_elapsed_sec": time.time() - started,
        "mask_policy": mask_policy,
        "mask_sampler": mask_sampler,
        "all_mask_prob": all_mask_prob,
        "loss_weighting": loss_weighting,
    }


@torch.no_grad()
def evaluate_allmask_oneshot(
    model: torch.nn.Module,
    dataset: PackedSplit,
    batches: Sequence[Sequence[int]],
    device: torch.device,
    amp_dtype: torch.dtype,
    legal_ids: torch.Tensor,
    legal_mask: torch.Tensor,
    token_to_local: torch.Tensor,
    mask_policy: str,
    mask_sampler: str,
    world_size: int,
) -> Dict[str, float]:
    model.eval()
    local_correct = 0.0
    local_masked = 0.0
    local_tokens = 0.0
    started = time.time()
    for batch_indices in batches:
        batch = dataset.collate(
            batch_indices,
            device,
            0.5,
            mask_policy,
            mask_sampler,
            1.0,
        )
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits = model(
                batch["aa_ids"],
                batch["codon_grid"],
                batch["species"],
                batch["clade"],
                batch["mask_ratio"],
            )
            _loss_vec, correct, masked, _row_idx = denoising_stats(
                logits,
                batch,
                legal_ids,
                legal_mask,
                token_to_local,
            )
        local_correct += float(correct.item())
        local_masked += float(masked.item())
        local_tokens += float(batch["valid_tokens"].item())
    correct, masked, tokens = reduce_values(
        [local_correct, local_masked, local_tokens],
        device,
        world_size,
    )
    model.train()
    return {
        "val_allmask_oneshot_codon_accuracy": correct / max(masked, 1.0),
        "val_allmask_oneshot_correct_codons": correct,
        "val_allmask_oneshot_codons": masked,
        "val_allmask_oneshot_tokens": tokens,
        "val_allmask_oneshot_elapsed_sec": time.time() - started,
    }


def inspect_model(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    model = build_model_from_config(cfg)
    total = parameter_count(model, trainable_only=False)
    trainable = parameter_count(model, trainable_only=True)
    esm = sum(param.numel() for name, param in model.named_parameters() if name.startswith("esm."))
    decoder = total - esm
    print(
        json.dumps(
            {
                "total_params": total,
                "trainable_params": trainable,
                "esm_params": esm,
                "non_esm_params": decoder,
                "torch": torch.__version__,
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


def probe_batch(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    if args.no_checkpoint_decoder:
        cfg["checkpoint_decoder"] = False
    if args.no_checkpoint_esm:
        cfg["checkpoint_esm"] = False
    device = configure_cuda()
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = build_model_from_config(cfg).to(device)
    model.train()
    legal_ids, legal_mask, token_to_local = build_legal_tables(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("decoder_peak_lr", 1e-4)), weight_decay=0.01)
    mask_policy = normalize_mask_policy(args.mask_policy)
    mask_sampler = normalize_mask_sampler(args.mask_sampler)
    loss_weighting = normalize_loss_weighting(args.loss_weighting)
    results = []
    for batch_size in args.batch_sizes:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            batch = make_synthetic_batch(
                batch_size,
                args.seq_len,
                device,
                legal_ids,
                legal_mask,
                args.mask_frac,
                mask_policy,
                mask_sampler,
                args.all_mask_prob,
            )
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            started = time.time()
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(
                    batch["aa_ids"],
                    batch["codon_grid"],
                    batch["species"],
                    batch["clade"],
                    batch["mask_ratio"],
                )
                loss = denoising_loss(logits, batch, legal_ids, legal_mask, token_to_local, loss_weighting)
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            elapsed = time.time() - started
            peak = torch.cuda.max_memory_allocated(device) / 1024**3
            record = {
                "batch_size": batch_size,
                "seq_len": args.seq_len,
                "tokens": batch_size * args.seq_len,
                "loss": float(loss.item()),
                "elapsed_sec": elapsed,
                "tokens_per_sec": batch_size * args.seq_len / max(elapsed, 1e-9),
                "peak_gib": peak,
                "amp_dtype": str(amp_dtype),
                "checkpoint_decoder": bool(cfg.get("checkpoint_decoder", True)),
                "checkpoint_esm": bool(cfg.get("checkpoint_esm", True)),
                "mask_policy": mask_policy,
                "mask_sampler": mask_sampler,
                "all_mask_prob": args.all_mask_prob,
                "loss_weighting": loss_weighting,
            }
            results.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)
        except RuntimeError as exc:
            print(
                json.dumps(
                    {
                        "batch_size": batch_size,
                        "seq_len": args.seq_len,
                        "tokens": batch_size * args.seq_len,
                        "error": type(exc).__name__,
                        "message": str(exc)[:500],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            torch.cuda.empty_cache()
            break
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


def train(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    if getattr(args, "command", None) == "pretrain" and args.init_checkpoint:
        raise ValueError("pretrain does not accept --init-checkpoint; use train for continued training or fine-tuning")
    device, rank, _local_rank, world_size = setup_distributed()
    try:
        seed = int(args.seed if args.seed is not None else cfg.get("seed", 1337))
        torch.manual_seed(seed + rank)
        data_dir = resolve_path(cfg, args.data_dir, cfg.get("packed_data_dir", "data/packed"))
        output_dir = resolve_path(cfg, args.output_dir, cfg.get("output_dir", f"runs/{cfg['run_name']}"))
        log_path = output_dir / "train_log.jsonl"
        checkpoint_dir = output_dir / "checkpoints"
        if is_rank0(rank):
            output_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

        train_data = PackedSplit(data_dir / "train.pt")
        val_data = PackedSplit(data_dir / "val.pt")
        if is_rank0(rank):
            print(
                json.dumps(
                    {
                        "event": "data_loaded",
                        "data_dir": str(data_dir),
                        "train_records": train_data.num_records,
                        "train_tokens": train_data.num_tokens,
                        "val_records": val_data.num_records,
                        "val_tokens": val_data.num_tokens,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

        model = build_model_from_config(cfg)
        if args.init_checkpoint:
            load_model_checkpoint(model, args.init_checkpoint)
        model = model.to(device)
        unwrapped_model = model
        if world_size > 1:
            model = DistributedDataParallel(
                model,
                device_ids=[device.index],
                output_device=device.index,
                find_unused_parameters=False,
                gradient_as_bucket_view=True,
            )
            unwrapped_model = model.module
        model.train()

        legal_ids, legal_mask, token_to_local = build_legal_tables(device)
        optimizer = build_optimizer(unwrapped_model, cfg)
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        max_tokens = int(args.max_tokens_per_gpu or cfg.get("train_max_tokens_per_gpu", DEFAULT_MAX_TOKENS_PER_GPU))
        val_max_tokens = int(args.val_max_tokens_per_gpu or cfg.get("val_max_tokens_per_gpu", max_tokens))
        epochs = int(args.epochs or cfg.get("epochs", 1))
        grad_accum_steps = max(1, int(getattr(args, "grad_accum_steps", None) or cfg.get("grad_accum_steps", 1)))
        disable_no_sync = bool(getattr(args, "disable_no_sync", False) or cfg.get("disable_no_sync", False))
        mask_frac = resolve_mask_frac(args, cfg)
        mask_policy = resolve_mask_policy(args, cfg)
        mask_sampler = resolve_mask_sampler(args, cfg)
        all_mask_prob = resolve_all_mask_prob(args, cfg)
        loss_weighting = resolve_loss_weighting(args, cfg)
        cfg["mask_policy"] = mask_policy
        cfg["mask_sampler"] = mask_sampler
        cfg["all_mask_prob"] = all_mask_prob
        cfg["loss_weighting"] = loss_weighting
        cfg["mask_frac"] = mask_frac
        evals_per_epoch = max(1, int(cfg.get("evals_per_epoch", 10)))
        grad_clip = float(cfg.get("grad_clip", 1.0))
        warmup_ratio = float(cfg.get("warmup_ratio", 0.03))
        steps_per_epoch_est = max(1, math.ceil(train_data.num_tokens / max_tokens / world_size / grad_accum_steps))
        total_steps = int(args.max_steps or steps_per_epoch_est * epochs)
        warmup_steps = max(1, int(total_steps * warmup_ratio))
        val_batches_all = make_batches(val_data.lengths, val_max_tokens, seed=seed, shuffle=False)
        val_batches = distribute_batches(val_batches_all, rank, world_size, drop_remainder=False)
        if not val_batches:
            raise RuntimeError("no validation batches available on this rank")

        initial_best_val_loss = getattr(args, "initial_best_val_loss", None)
        if initial_best_val_loss is None:
            initial_best_val_loss = cfg.get("initial_best_val_loss")
        best_val = float(initial_best_val_loss) if initial_best_val_loss is not None else float("inf")
        best_val_acc = float(cfg.get("initial_best_val_acc", -float("inf")))
        no_improve = 0
        global_step = 0
        stop_training = False
        for epoch in range(epochs):
            epoch_start_time = time.time()
            train_batches_all = make_batches(train_data.lengths, max_tokens, seed=seed + epoch, shuffle=True)
            train_batches = distribute_batches(train_batches_all, rank, world_size, drop_remainder=True)
            if not train_batches:
                raise RuntimeError("no training batches available on this rank")
            update_steps_this_epoch = max(1, math.ceil(len(train_batches) / grad_accum_steps))
            eval_interval = int(args.eval_every_steps or max(1, math.ceil(update_steps_this_epoch / evals_per_epoch)))
            if is_rank0(rank):
                epoch_start_record = {
                    "event": "epoch_start",
                    "epoch": epoch,
                    "global_step": global_step,
                    "global_batches": len(train_batches_all),
                    "rank_batches": len(train_batches),
                    "rank_optimizer_steps": update_steps_this_epoch,
                    "eval_interval_steps": eval_interval,
                    "max_tokens_per_gpu": max_tokens,
                    "val_max_tokens_per_gpu": val_max_tokens,
                    "grad_accum_steps": grad_accum_steps,
                    "disable_no_sync": disable_no_sync,
                    "world_size": world_size,
                    "mask_policy": mask_policy,
                    "mask_sampler": mask_sampler,
                    "all_mask_prob": all_mask_prob,
                    "loss_weighting": loss_weighting,
                }
                if initial_best_val_loss is not None:
                    epoch_start_record["initial_best_val_loss"] = float(initial_best_val_loss)
                print(json.dumps(epoch_start_record, sort_keys=True), flush=True)
                append_jsonl(log_path, epoch_start_record)

            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            accum_target = grad_accum_steps
            optimizer_step_in_epoch = 0
            accum_started = time.time()
            accum_stats = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            for local_step, batch_indices in enumerate(train_batches, start=1):
                if args.max_steps and global_step >= args.max_steps:
                    break
                if accum_count == 0:
                    accum_started = time.time()
                    accum_target = min(grad_accum_steps, len(train_batches) - local_step + 1)
                    accum_stats = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                    torch.cuda.reset_peak_memory_stats(device)
                    set_optimizer_lrs(optimizer, global_step + 1, total_steps, warmup_steps)
                    optimizer.zero_grad(set_to_none=True)
                batch = train_data.collate(batch_indices, device, mask_frac, mask_policy, mask_sampler, all_mask_prob)
                will_step = accum_count + 1 >= accum_target
                sync_context = (
                    model.no_sync()
                    if world_size > 1 and hasattr(model, "no_sync") and not will_step and not disable_no_sync
                    else contextlib.nullcontext()
                )
                with sync_context:
                    with torch.autocast(device_type="cuda", dtype=amp_dtype):
                        logits = model(
                            batch["aa_ids"],
                            batch["codon_grid"],
                            batch["species"],
                            batch["clade"],
                            batch["mask_ratio"],
                        )
                        loss_numer, loss_denom, correct, masked, unweighted_nll = denoising_loss_stats(
                            logits,
                            batch,
                            legal_ids,
                            legal_mask,
                            token_to_local,
                            loss_weighting,
                        )
                        loss = loss_numer / loss_denom.clamp_min(1.0)
                    (loss / float(accum_target)).backward()
                accum_count += 1
                accum_stats[0] += float(loss_numer.detach().item())
                accum_stats[1] += float(loss_denom.detach().item())
                accum_stats[2] += float(unweighted_nll.detach().item())
                accum_stats[3] += float(correct.detach().item())
                accum_stats[4] += float(masked.detach().item())
                accum_stats[5] += float(batch["valid_tokens"].item())
                if not will_step:
                    continue

                grad_norm = torch.nn.utils.clip_grad_norm_(unwrapped_model.parameters(), grad_clip)
                optimizer.step()
                torch.cuda.synchronize(device)
                peak_allocated_gib = torch.cuda.max_memory_allocated(device) / 1024**3
                peak_reserved_gib = torch.cuda.max_memory_reserved(device) / 1024**3
                global_step += 1
                optimizer_step_in_epoch += 1

                should_log = global_step % int(args.log_every) == 0 or optimizer_step_in_epoch == 1
                should_eval = optimizer_step_in_epoch % eval_interval == 0 or local_step == len(train_batches)
                if should_log:
                    reduced = reduce_values(
                        [
                            accum_stats[0],
                            accum_stats[1],
                            accum_stats[2],
                            accum_stats[3],
                            accum_stats[4],
                            accum_stats[5],
                        ],
                        device,
                        world_size,
                    )
                    total_loss_numer, total_loss_denom, total_unweighted_nll, total_correct, total_masked, total_tokens = reduced
                    max_peak_allocated_gib = reduce_max_value(peak_allocated_gib, device, world_size)
                    max_peak_reserved_gib = reduce_max_value(peak_reserved_gib, device, world_size)
                    elapsed = time.time() - accum_started
                    current_lrs = {
                        "decoder_lr": max(group["lr"] for group in optimizer.param_groups if group["peak_lr"] >= float(cfg.get("decoder_peak_lr", 1e-4))),
                        "esm_top_lr": max(group["lr"] for group in optimizer.param_groups if group["peak_lr"] < float(cfg.get("decoder_peak_lr", 1e-4))),
                    }
                    log_record = {
                        "event": "train_step",
                        "epoch": epoch,
                        "global_step": global_step,
                        "rank_step": local_step,
                        "rank_optimizer_step": optimizer_step_in_epoch,
                        "micro_batches": accum_count,
                        "grad_accum_steps": grad_accum_steps,
                        "disable_no_sync": disable_no_sync,
                        "train_loss": total_loss_numer / max(total_loss_denom, 1.0),
                        "train_unweighted_masked_ce": total_unweighted_nll / max(total_masked, 1.0),
                        "train_masked_token_accuracy": total_correct / max(total_masked, 1.0),
                        "train_masked_tokens": total_masked,
                        "train_tokens": total_tokens,
                        "mask_policy": mask_policy,
                        "mask_sampler": mask_sampler,
                        "all_mask_prob": all_mask_prob,
                        "loss_weighting": loss_weighting,
                        "elapsed_sec": elapsed,
                        "tokens_per_sec": total_tokens / max(elapsed, 1e-9),
                        "peak_allocated_gib": max_peak_allocated_gib,
                        "peak_reserved_gib": max_peak_reserved_gib,
                        "grad_norm": float(grad_norm),
                        **current_lrs,
                    }
                    if is_rank0(rank):
                        print(json.dumps(log_record, sort_keys=True), flush=True)
                        append_jsonl(log_path, log_record)

                if should_eval:
                    metrics = evaluate(
                        unwrapped_model,
                        val_data,
                        val_batches,
                        device,
                        amp_dtype,
                        legal_ids,
                        legal_mask,
                        token_to_local,
                        mask_frac,
                        mask_policy,
                        mask_sampler,
                        all_mask_prob,
                        loss_weighting,
                        world_size,
                    )
                    allmask_metrics = evaluate_allmask_oneshot(
                        unwrapped_model,
                        val_data,
                        val_batches,
                        device,
                        amp_dtype,
                        legal_ids,
                        legal_mask,
                        token_to_local,
                        mask_policy,
                        mask_sampler,
                        world_size,
                    )
                    metrics.update(allmask_metrics)
                    min_delta = float(args.early_stop_min_delta if args.early_stop_min_delta is not None else cfg.get("early_stop_min_delta", 0.0))
                    eval_record = {
                        "event": "validation",
                        "epoch": epoch,
                        "global_step": global_step,
                        **metrics,
                    }
                    improved = metrics["val_loss"] < best_val - min_delta
                    if improved:
                        best_val = metrics["val_loss"]
                        no_improve = 0
                        eval_record["best_val_loss"] = best_val
                    else:
                        no_improve += 1
                    val_acc = metrics.get("val_allmask_oneshot_codon_accuracy")
                    checkpoint_improved = val_acc is not None and float(val_acc) > best_val_acc
                    if checkpoint_improved:
                        best_val_acc = float(val_acc)
                        eval_record["best_val_acc"] = best_val_acc
                    eval_record["early_stop_no_improve"] = no_improve
                    patience = int(args.early_stop_patience if args.early_stop_patience is not None else cfg.get("early_stop_patience", 0))
                    if patience > 0 and no_improve >= patience:
                        stop_training = True
                        eval_record["early_stop"] = True
                    if is_rank0(rank):
                        print(json.dumps(eval_record, sort_keys=True), flush=True)
                        append_jsonl(log_path, eval_record)
                        plot_validation_curves(log_path, output_dir)
                        if checkpoint_improved and not args.no_save_best:
                            save_model_checkpoint(checkpoint_dir, model, cfg, eval_record, "best_model.pt")
                    if world_size > 1:
                        dist.barrier()
                    if stop_training:
                        break
                accum_count = 0

            epoch_elapsed_sec = reduce_max_value(time.time() - epoch_start_time, device, world_size)
            if is_rank0(rank):
                epoch_record = {
                    "event": "epoch_finished",
                    "epoch": epoch,
                    "global_step": global_step,
                    "rank_steps_completed": local_step,
                    "rank_optimizer_steps_completed": optimizer_step_in_epoch,
                    "grad_accum_steps": grad_accum_steps,
                    "elapsed_sec": epoch_elapsed_sec,
                    "hours": epoch_elapsed_sec / 3600.0,
                    "stopped": bool(stop_training or (args.max_steps and global_step >= args.max_steps)),
                }
                print(json.dumps(epoch_record, sort_keys=True), flush=True)
                append_jsonl(log_path, epoch_record)
            if world_size > 1:
                dist.barrier()

            if stop_training or (args.max_steps and global_step >= args.max_steps):
                break

        final_record = {"event": "train_finished", "global_step": global_step, "best_val_loss": best_val, "best_val_acc": best_val_acc}
        if initial_best_val_loss is not None:
            final_record["initial_best_val_loss"] = float(initial_best_val_loss)
        if is_rank0(rank):
            print(json.dumps(final_record, sort_keys=True), flush=True)
            append_jsonl(log_path, final_record)
            if not args.no_save_final:
                save_model_checkpoint(checkpoint_dir, model, cfg, final_record, "final_model.pt")
        if world_size > 1:
            dist.barrier()
    finally:
        cleanup_distributed()


def evaluate_checkpoint(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    device = configure_cuda()
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 1337))
    torch.manual_seed(seed)
    data_dir = resolve_path(cfg, args.data_dir, cfg.get("packed_data_dir", "data/packed"))
    dataset = PackedSplit(data_dir / f"{args.split}.pt")
    model = build_model_from_config(cfg)
    load_model_checkpoint(model, args.checkpoint)
    model = model.to(device)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    legal_ids, legal_mask, token_to_local = build_legal_tables(device)
    max_tokens = int(args.max_tokens or cfg.get("val_max_tokens_per_gpu", DEFAULT_MAX_TOKENS_PER_GPU))
    batches = make_batches(dataset.lengths, max_tokens, seed=seed, shuffle=False)
    metrics = evaluate(
        model,
        dataset,
        batches,
        device,
        amp_dtype,
        legal_ids,
        legal_mask,
        token_to_local,
        resolve_mask_frac(args, cfg),
        resolve_mask_policy(args, cfg),
        resolve_mask_sampler(args, cfg),
        resolve_all_mask_prob(args, cfg),
        resolve_loss_weighting(args, cfg),
        1,
    )
    payload = {
        "event": "evaluate_checkpoint",
        "checkpoint": str(args.checkpoint),
        "data_dir": str(data_dir),
        "split": args.split,
        **metrics,
    }
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def prepare(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    map_dir = Path(args.out_dir)
    if not args.force and (map_dir / "species_to_label.json").exists() and (map_dir / "clade_to_label.json").exists():
        species_to_label, clade_to_label = load_maps(map_dir)
        maps_reused = True
    else:
        species_to_label, clade_to_label = scan_maps(cfg["input_csv"])
        write_maps(map_dir, species_to_label, clade_to_label)
        maps_reused = False
    payload: Dict[str, Any] = {
        "input_csv": cfg["input_csv"],
        "map_dir": str(map_dir),
        "maps_reused": maps_reused,
        "num_species": len(species_to_label),
        "num_clades": len(clade_to_label),
    }
    if args.write_packed:
        packed_dir = resolve_path(cfg, args.packed_dir, cfg.get("packed_data_dir", "data/packed"))
        metadata = prepare_packed_splits(
            cfg["input_csv"],
            packed_dir,
            species_to_label,
            clade_to_label,
            int(cfg.get("max_codons", 1024)),
            force=args.force,
            progress_rows=args.progress_rows,
        )
        payload["packed_dir"] = str(packed_dir)
        payload["packed_meta"] = metadata
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_parser = sub.add_parser("inspect-model")
    inspect_parser.add_argument("--config", required=True)

    def add_train_args(train_parser: argparse.ArgumentParser, *, allow_init_checkpoint: bool) -> None:
        train_parser.add_argument("--config", required=True)
        train_parser.add_argument("--data-dir", default=None)
        train_parser.add_argument("--output-dir", default=None)
        train_parser.add_argument("--epochs", type=int, default=None)
        train_parser.add_argument("--max-steps", type=int, default=None)
        train_parser.add_argument("--max-tokens-per-gpu", type=int, default=None)
        train_parser.add_argument("--val-max-tokens-per-gpu", type=int, default=None)
        train_parser.add_argument("--grad-accum-steps", type=int, default=None)
        train_parser.add_argument(
            "--disable-no-sync",
            action="store_true",
            help="Synchronize DDP gradients on every micro-batch even when gradient accumulation is enabled.",
        )
        train_parser.add_argument("--mask-frac", type=float, default=None)
        train_parser.add_argument("--all-mask-prob", type=float, default=None)
        train_parser.add_argument(
            "--mask-policy",
            choices=["bernoulli", "uniform_count", "uniform", "mdm_elbo"],
            default=None,
            help="uniform_count/mdm_elbo samples n uniformly from 1..L, matching the discrete masked-model ELBO mask distribution.",
        )
        train_parser.add_argument(
            "--mask-sampler",
            choices=["random", "low_discrepancy", "ld", "stratified"],
            default=None,
            help="low_discrepancy stratifies the sampled masked-token count across rows in each batch.",
        )
        train_parser.add_argument(
            "--loss-weighting",
            choices=["masked_token_mean", "mdm_elbo", "elbo"],
            default=None,
            help="mdm_elbo averages masked-token CE per sequence, equivalent to the paper's 1/n weighting.",
        )
        train_parser.add_argument("--seed", type=int, default=None)
        train_parser.add_argument("--log-every", type=int, default=10)
        train_parser.add_argument("--eval-every-steps", type=int, default=None)
        if allow_init_checkpoint:
            train_parser.add_argument("--init-checkpoint", default=None)
        else:
            train_parser.set_defaults(init_checkpoint=None)
        train_parser.add_argument("--initial-best-val-loss", type=float, default=None)
        train_parser.add_argument("--early-stop-patience", type=int, default=None)
        train_parser.add_argument("--early-stop-min-delta", type=float, default=None)
        train_parser.add_argument("--no-save-best", action="store_true")
        train_parser.add_argument("--no-save-final", action="store_true")

    train_parser = sub.add_parser("train")
    add_train_args(train_parser, allow_init_checkpoint=True)

    pretrain_parser = sub.add_parser("pretrain")
    add_train_args(pretrain_parser, allow_init_checkpoint=False)

    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("--config", required=True)
    eval_parser.add_argument("--checkpoint", required=True)
    eval_parser.add_argument("--data-dir", required=True)
    eval_parser.add_argument("--split", default="test")
    eval_parser.add_argument("--max-tokens", type=int, default=None)
    eval_parser.add_argument("--mask-frac", type=float, default=None)
    eval_parser.add_argument("--all-mask-prob", type=float, default=None)
    eval_parser.add_argument("--mask-policy", choices=["bernoulli", "uniform_count", "uniform", "mdm_elbo"], default=None)
    eval_parser.add_argument("--mask-sampler", choices=["random", "low_discrepancy", "ld", "stratified"], default=None)
    eval_parser.add_argument("--loss-weighting", choices=["masked_token_mean", "mdm_elbo", "elbo"], default=None)
    eval_parser.add_argument("--seed", type=int, default=None)
    eval_parser.add_argument("--output-json", default=None)

    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--config", required=True)
    prepare_parser.add_argument("--out-dir", required=True)
    prepare_parser.add_argument("--write-packed", action="store_true")
    prepare_parser.add_argument("--packed-dir", default=None)
    prepare_parser.add_argument("--force", action="store_true")
    prepare_parser.add_argument("--progress-rows", type=int, default=100_000)

    probe_parser = sub.add_parser("probe-batch")
    probe_parser.add_argument("--config", required=True)
    probe_parser.add_argument("--batch-sizes", type=int, nargs="+", required=True)
    probe_parser.add_argument("--seq-len", type=int, default=1024)
    probe_parser.add_argument("--mask-frac", type=float, default=0.5)
    probe_parser.add_argument("--all-mask-prob", type=float, default=0.0)
    probe_parser.add_argument("--mask-policy", choices=["bernoulli", "uniform_count", "uniform", "mdm_elbo"], default="uniform_count")
    probe_parser.add_argument("--mask-sampler", choices=["random", "low_discrepancy", "ld", "stratified"], default="low_discrepancy")
    probe_parser.add_argument("--loss-weighting", choices=["masked_token_mean", "mdm_elbo", "elbo"], default="mdm_elbo")
    probe_parser.add_argument("--no-checkpoint-decoder", action="store_true")
    probe_parser.add_argument("--no-checkpoint-esm", action="store_true")
    probe_parser.add_argument("--output-json", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "inspect-model":
        inspect_model(args)
    elif args.command in {"train", "pretrain"}:
        train(args)
    elif args.command == "prepare":
        prepare(args)
    elif args.command == "probe-batch":
        probe_batch(args)
    elif args.command == "evaluate":
        evaluate_checkpoint(args)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
