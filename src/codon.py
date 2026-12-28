from __future__ import annotations

from typing import Dict, List, Tuple

import torch


CODONS = [a + b + c for a in "TCAG" for b in "TCAG" for c in "TCAG"]

CODON_TO_AA = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

AA_PAD = 0
AA_TO_ID = {aa: i + 1 for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY*")}
ID_TO_AA = {idx: aa for aa, idx in AA_TO_ID.items()}

PAD_ID = 0
MASK_ID = 1
CODON_OFFSET = 2
GRID_PAD_ID = 0
GRID_MASK_ID = 1
GRID_OFFSET = 2
CODON_TO_GRID_ID = {codon: i + GRID_OFFSET for i, codon in enumerate(CODONS)}
GRID_ID_TO_CODON = {v: k for k, v in CODON_TO_GRID_ID.items()}
VOCAB_SIZE = GRID_OFFSET + len(CODONS)


def split_codons(cds: str) -> List[str] | None:
    cds = cds.upper().replace("U", "T")
    if len(cds) % 3:
        return None
    codons = [cds[i : i + 3] for i in range(0, len(cds), 3)]
    if any(codon not in CODON_TO_AA for codon in codons):
        return None
    return codons


def build_legal_tables(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    aa_vocab = max(AA_TO_ID.values()) + 1
    by_aa: Dict[int, List[int]] = {idx: [] for idx in range(aa_vocab)}
    for codon, grid_id in CODON_TO_GRID_ID.items():
        by_aa[AA_TO_ID[CODON_TO_AA[codon]]].append(grid_id)
    max_candidates = max(len(ids) for ids in by_aa.values())
    legal_ids = torch.zeros((aa_vocab, max_candidates), dtype=torch.long)
    legal_mask = torch.zeros((aa_vocab, max_candidates), dtype=torch.bool)
    token_to_local = torch.full((aa_vocab, VOCAB_SIZE), -1, dtype=torch.long)
    for aa_id, ids in by_aa.items():
        for local_idx, token_id in enumerate(sorted(ids)):
            legal_ids[aa_id, local_idx] = token_id
            legal_mask[aa_id, local_idx] = True
            token_to_local[aa_id, token_id] = local_idx
    return legal_ids.to(device), legal_mask.to(device), token_to_local.to(device)
