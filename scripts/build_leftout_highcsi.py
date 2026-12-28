#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.codon import CODON_TO_AA, CODON_TO_GRID_ID, VOCAB_SIZE
from src.data import load_maps


SPLITS = ("train", "val", "test")
BANNED_SPECIES_TEXT = (
    "pichia pastoris",
    "komagataella phaffii",
    "komagataella pastoris",
    "saccharomyces cerevisiae",
)


def load_split(path: Path) -> Dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu")


def load_species_meta(
    input_csv: Path,
    species_to_label: Dict[str, int],
) -> Dict[int, Dict[str, str]]:
    remaining = set(species_to_label)
    meta: Dict[int, Dict[str, str]] = {}
    with open(input_csv, newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            species_id = row["species_id"]
            if species_id not in remaining:
                continue
            label = species_to_label[species_id]
            meta[label] = {
                "species_id": species_id,
                "species_name": row.get("species_name", ""),
                "local_label": row.get("local_label", ""),
                "tree_tip_id": row.get("tree_tip_id", ""),
                "raw_clade_id": row.get("clade_id", ""),
            }
            remaining.remove(species_id)
            if not remaining:
                break
    return meta


def is_banned_species(meta: Dict[str, str]) -> bool:
    text = " ".join(meta.get(key, "") for key in ("species_name", "local_label", "tree_tip_id")).lower()
    return any(banned in text for banned in BANNED_SPECIES_TEXT)


def summarize_species(
    splits: Dict[str, Dict[str, torch.Tensor]],
    num_species: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    record_counts = np.zeros(num_species, dtype=np.int64)
    token_counts = np.zeros(num_species, dtype=np.int64)
    species_clade = np.full(num_species, -2, dtype=np.int32)
    for data in splits.values():
        species = data["species"].numpy().astype(np.int64, copy=False)
        clade = data["clade"].numpy().astype(np.int32, copy=False)
        lengths = data["lengths"].numpy().astype(np.int64, copy=False)
        np.add.at(record_counts, species, 1)
        np.add.at(token_counts, species, lengths)
        unique_species, first_idx = np.unique(species, return_index=True)
        species_clade[unique_species] = clade[first_idx]
    return record_counts, token_counts, species_clade


def select_leftout_species(
    record_counts: np.ndarray,
    token_counts: np.ndarray,
    species_clade: np.ndarray,
    species_meta: Dict[int, Dict[str, str]],
    top_k_clades: int,
) -> Tuple[List[int], List[Dict[str, Any]]]:
    clade_summaries = []
    for clade in sorted(set(int(x) for x in species_clade.tolist() if int(x) >= 0)):
        species = np.flatnonzero(species_clade == clade)
        if species.size == 0:
            continue
        clade_summaries.append(
            {
                "clade": clade,
                "num_species": int(species.size),
                "records": int(record_counts[species].sum()),
                "tokens": int(token_counts[species].sum()),
                "species": species,
            }
        )
    clade_summaries.sort(key=lambda item: (item["num_species"], item["records"], item["tokens"]), reverse=True)
    selected_species: List[int] = []
    selected_meta: List[Dict[str, Any]] = []
    for item in clade_summaries[:top_k_clades]:
        candidates = [
            int(species)
            for species in item["species"].tolist()
            if not is_banned_species(species_meta.get(int(species), {}))
        ]
        if not candidates:
            raise RuntimeError(f"no non-banned species candidate for clade {item['clade']}")
        chosen = max(candidates, key=lambda species: (record_counts[species], token_counts[species], -species))
        selected_species.append(chosen)
        meta = species_meta.get(chosen, {})
        selected_meta.append(
            {
                "clade_label": int(item["clade"]),
                "clade_num_species": int(item["num_species"]),
                "species_label": int(chosen),
                "species_id": meta.get("species_id", ""),
                "species_name": meta.get("species_name", ""),
                "local_label": meta.get("local_label", ""),
                "tree_tip_id": meta.get("tree_tip_id", ""),
                "records": int(record_counts[chosen]),
                "tokens": int(token_counts[chosen]),
            }
        )
    return selected_species, selected_meta


def codon_adaptiveness(
    splits: Dict[str, Dict[str, torch.Tensor]],
    num_species: int,
    chunk_records: int,
) -> np.ndarray:
    counts = np.zeros((num_species, VOCAB_SIZE), dtype=np.int64)
    for split, data in splits.items():
        started = time.time()
        species = data["species"].numpy().astype(np.int64, copy=False)
        lengths = data["lengths"].numpy().astype(np.int64, copy=False)
        offsets = data["offsets"].numpy().astype(np.int64, copy=False)
        codons = data["codon"].numpy().astype(np.int64, copy=False)
        for start in range(0, len(lengths), chunk_records):
            end = min(start + chunk_records, len(lengths))
            if start == end:
                continue
            offset0 = int(offsets[start])
            offset1 = int(offsets[end - 1] + lengths[end - 1])
            species_tokens = np.repeat(species[start:end], lengths[start:end])
            np.add.at(counts, (species_tokens, codons[offset0:offset1]), 1)
        print(json.dumps({"event": "codon_counts", "split": split, "elapsed_sec": time.time() - started}), flush=True)

    by_aa: Dict[str, List[int]] = {}
    for codon, grid_id in CODON_TO_GRID_ID.items():
        by_aa.setdefault(CODON_TO_AA[codon], []).append(grid_id)

    weights = np.full((num_species, VOCAB_SIZE), 1e-6, dtype=np.float32)
    for species in range(num_species):
        for codon_ids in by_aa.values():
            values = counts[species, codon_ids].astype(np.float32)
            max_value = float(values.max())
            if len(codon_ids) == 1:
                weights[species, codon_ids] = 1.0
            elif max_value > 0:
                weights[species, codon_ids] = np.maximum(values / max_value, 1e-6)
    return np.log(weights)


def score_split(
    data: Dict[str, torch.Tensor],
    log_weights: np.ndarray,
    chunk_records: int,
) -> np.ndarray:
    species = data["species"].numpy().astype(np.int64, copy=False)
    lengths = data["lengths"].numpy().astype(np.int64, copy=False)
    offsets = data["offsets"].numpy().astype(np.int64, copy=False)
    codons = data["codon"].numpy().astype(np.int64, copy=False)
    scores = np.empty((len(lengths),), dtype=np.float32)
    for start in range(0, len(lengths), chunk_records):
        end = min(start + chunk_records, len(lengths))
        offset0 = int(offsets[start])
        offset1 = int(offsets[end - 1] + lengths[end - 1])
        species_tokens = np.repeat(species[start:end], lengths[start:end])
        log_values = log_weights[species_tokens, codons[offset0:offset1]]
        starts = offsets[start:end] - offset0
        sums = np.add.reduceat(log_values, starts)
        scores[start:end] = np.exp(sums / lengths[start:end])
    return scores


def top_fraction_mask(scores: np.ndarray, eligible: np.ndarray, fraction: float) -> Tuple[np.ndarray, float]:
    eligible_scores = scores[eligible]
    if eligible_scores.size == 0:
        return np.zeros_like(eligible, dtype=bool), float("nan")
    k = max(1, int(math.ceil(eligible_scores.size * fraction)))
    threshold = float(np.partition(eligible_scores, -k)[-k])
    return eligible & (scores >= threshold), threshold


def empty_packed() -> Dict[str, torch.Tensor]:
    return {
        "aa": torch.empty((0,), dtype=torch.uint8),
        "codon": torch.empty((0,), dtype=torch.uint8),
        "offsets": torch.empty((0,), dtype=torch.int64),
        "lengths": torch.empty((0,), dtype=torch.int16),
        "species": torch.empty((0,), dtype=torch.int16),
        "clade": torch.empty((0,), dtype=torch.int16),
    }


def save_masked_records(
    selections: Iterable[Tuple[Dict[str, torch.Tensor], np.ndarray, np.ndarray | None]],
    out_path: Path,
) -> Dict[str, int]:
    parts = []
    total_records = 0
    total_tokens = 0
    has_csi = False
    for data, mask, scores in selections:
        indices = np.flatnonzero(mask)
        lengths = data["lengths"][torch.from_numpy(indices)].to(torch.int64) if indices.size else torch.empty((0,), dtype=torch.int64)
        tokens = int(lengths.sum().item())
        parts.append((data, indices, scores, lengths))
        total_records += int(indices.size)
        total_tokens += tokens
        has_csi = has_csi or scores is not None

    if total_records == 0:
        out = empty_packed()
        if has_csi:
            out["csi"] = torch.empty((0,), dtype=torch.float32)
        torch.save(out, out_path)
        return {"records": 0, "tokens": 0}

    out = {
        "aa": torch.empty((total_tokens,), dtype=torch.uint8),
        "codon": torch.empty((total_tokens,), dtype=torch.uint8),
        "offsets": torch.empty((total_records,), dtype=torch.int64),
        "lengths": torch.empty((total_records,), dtype=torch.int16),
        "species": torch.empty((total_records,), dtype=torch.int16),
        "clade": torch.empty((total_records,), dtype=torch.int16),
    }
    if has_csi:
        out["csi"] = torch.empty((total_records,), dtype=torch.float32)

    record_cursor = 0
    token_cursor = 0
    for data, indices, scores, _lengths in parts:
        if indices.size == 0:
            continue
        idx_tensor = torch.from_numpy(indices)
        count = int(indices.size)
        out["lengths"][record_cursor : record_cursor + count] = data["lengths"][idx_tensor]
        out["species"][record_cursor : record_cursor + count] = data["species"][idx_tensor]
        out["clade"][record_cursor : record_cursor + count] = data["clade"][idx_tensor]
        if has_csi:
            if scores is None:
                out["csi"][record_cursor : record_cursor + count] = torch.nan
            else:
                out["csi"][record_cursor : record_cursor + count] = torch.from_numpy(scores[indices])
        for src_idx in indices.tolist():
            length = int(data["lengths"][src_idx])
            offset = int(data["offsets"][src_idx])
            out["offsets"][record_cursor] = token_cursor
            out["aa"][token_cursor : token_cursor + length] = data["aa"][offset : offset + length]
            out["codon"][token_cursor : token_cursor + length] = data["codon"][offset : offset + length]
            record_cursor += 1
            token_cursor += length

    torch.save(out, out_path)
    return {"records": total_records, "tokens": total_tokens}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--maps-dir", required=True)
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--top-k-clades", type=int, default=5)
    parser.add_argument("--high-csi-fraction", type=float, default=0.10)
    parser.add_argument("--chunk-records", type=int, default=20000)
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    out_dir = Path(args.out_dir)
    pretrain_dir = out_dir / "pretrain"
    highcsi_dir = out_dir / "highcsi"
    leftout_dir = out_dir / "species_leftout"
    for directory in (pretrain_dir, highcsi_dir, leftout_dir):
        directory.mkdir(parents=True, exist_ok=True)

    species_to_label, clade_to_label = load_maps(args.maps_dir)
    splits = {split: load_split(source_dir / f"{split}.pt") for split in SPLITS}
    num_species = len(species_to_label)
    species_meta = load_species_meta(Path(args.input_csv), species_to_label)
    record_counts, token_counts, species_clade = summarize_species(splits, num_species)
    leftout_species, leftout_meta = select_leftout_species(
        record_counts,
        token_counts,
        species_clade,
        species_meta,
        args.top_k_clades,
    )
    leftout_set = set(leftout_species)
    print(json.dumps({"event": "leftout_selected", "leftout_species": leftout_meta}, ensure_ascii=False), flush=True)

    log_weights = codon_adaptiveness(splits, num_species, args.chunk_records)
    scores = {}
    pretrain_masks = {}
    highcsi_masks = {}
    highcsi_thresholds = {}
    stats: Dict[str, Any] = {"pretrain": {}, "highcsi": {}, "species_leftout": {}}
    for split, data in splits.items():
        split_scores = score_split(data, log_weights, args.chunk_records)
        scores[split] = split_scores
        species = data["species"].numpy().astype(np.int64, copy=False)
        pretrain_mask = ~np.isin(species, list(leftout_set))
        high_mask, threshold = top_fraction_mask(split_scores, pretrain_mask, args.high_csi_fraction)
        pretrain_masks[split] = pretrain_mask
        highcsi_masks[split] = high_mask
        highcsi_thresholds[split] = threshold

    for split, data in splits.items():
        stats["pretrain"][split] = save_masked_records(
            [(data, pretrain_masks[split], scores[split])],
            pretrain_dir / f"{split}.pt",
        )
        stats["highcsi"][split] = save_masked_records(
            [(data, highcsi_masks[split], scores[split])],
            highcsi_dir / f"{split}.pt",
        )

    leftout_selections = []
    for split, data in splits.items():
        species = data["species"].numpy().astype(np.int64, copy=False)
        leftout_mask = np.isin(species, list(leftout_set))
        leftout_selections.append((data, leftout_mask, scores[split]))
    stats["species_leftout"]["test"] = save_masked_records(leftout_selections, leftout_dir / "test.pt")

    metadata = {
        "version": 1,
        "source_dir": str(source_dir),
        "high_csi_fraction": args.high_csi_fraction,
        "high_csi_thresholds": highcsi_thresholds,
        "leftout_species": leftout_meta,
        "banned_species_text": BANNED_SPECIES_TEXT,
        "stats": stats,
        "created_unix": time.time(),
    }
    (out_dir / "meta.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    for directory, key in ((pretrain_dir, "pretrain"), (highcsi_dir, "highcsi"), (leftout_dir, "species_leftout")):
        (directory / "meta.json").write_text(
            json.dumps({**metadata, "active_subset": key}, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        )
    print(json.dumps({"event": "done", "stats": stats}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
