from __future__ import annotations

import csv
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Tuple

import torch

from .codon import AA_TO_ID, CODON_TO_AA, CODON_TO_GRID_ID, split_codons


SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class EncodedRecord:
    aa_ids: List[int]
    codon_ids: List[int]
    species: int
    clade: int
    split: str
    length: int


def hash_split(key: str, train_pct: float = 0.98, val_pct: float = 0.01) -> str:
    value = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16) / float(16**16)
    if value < train_pct:
        return "train"
    if value < train_pct + val_pct:
        return "val"
    return "test"


def encode_row(
    row: Dict[str, str],
    species_to_label: Dict[str, int],
    clade_to_label: Dict[str, int],
    max_codons: int,
) -> EncodedRecord | None:
    aa = row["protein_seq"].strip().upper()
    codons = split_codons(row["cds_seq"])
    if codons is None:
        return None
    if len(codons) == len(aa) + 1 and CODON_TO_AA[codons[-1]] == "*" and not aa.endswith("*"):
        aa = f"{aa}*"
    if len(codons) != len(aa):
        return None
    if len(codons) == 0 or len(codons) > max_codons:
        return None
    if any(ch not in AA_TO_ID for ch in aa):
        return None
    if any(CODON_TO_AA[codon] != aa_ch for codon, aa_ch in zip(codons, aa)):
        return None
    species = species_to_label[row["species_id"]]
    raw_clade = int(row["clade_id"])
    clade = -1 if raw_clade < 0 else clade_to_label[str(raw_clade)]
    key = row.get("sequence_sha256") or f"{row['species_id']}:{row['cds_id']}"
    split = hash_split(key)
    return EncodedRecord(
        aa_ids=[AA_TO_ID[ch] for ch in aa],
        codon_ids=[CODON_TO_GRID_ID[codon] for codon in codons],
        species=species,
        clade=clade,
        split=split,
        length=len(codons),
    )


def scan_maps(input_csv: str | Path) -> Tuple[Dict[str, int], Dict[str, int]]:
    species_ids = set()
    clade_ids = set()
    with open(input_csv, newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            species_ids.add(row["species_id"])
            clade = int(row["clade_id"])
            if clade >= 0:
                clade_ids.add(str(clade))
    species_to_label = {species_id: idx for idx, species_id in enumerate(sorted(species_ids, key=int))}
    clade_to_label = {clade_id: idx for idx, clade_id in enumerate(sorted(clade_ids, key=int))}
    return species_to_label, clade_to_label


def write_maps(out_dir: str | Path, species_to_label: Dict[str, int], clade_to_label: Dict[str, int]) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "species_to_label.json").write_text(json.dumps(species_to_label, indent=2, sort_keys=True) + "\n")
    (out / "clade_to_label.json").write_text(json.dumps(clade_to_label, indent=2, sort_keys=True) + "\n")


def load_maps(map_dir: str | Path) -> Tuple[Dict[str, int], Dict[str, int]]:
    root = Path(map_dir)
    with open(root / "species_to_label.json") as handle:
        species_to_label = json.load(handle)
    with open(root / "clade_to_label.json") as handle:
        clade_to_label = json.load(handle)
    return {str(key): int(value) for key, value in species_to_label.items()}, {
        str(key): int(value) for key, value in clade_to_label.items()
    }


def iter_encoded_records(
    input_csv: str | Path,
    species_to_label: Dict[str, int],
    clade_to_label: Dict[str, int],
    max_codons: int,
) -> Iterator[EncodedRecord]:
    with open(input_csv, newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            record = encode_row(row, species_to_label, clade_to_label, max_codons)
            if record is not None:
                yield record


def pack_records(records: Iterable[EncodedRecord]) -> Dict[str, torch.Tensor]:
    aa_flat: List[int] = []
    codon_flat: List[int] = []
    offsets: List[int] = []
    lengths: List[int] = []
    species: List[int] = []
    clade: List[int] = []
    split: List[int] = []
    split_to_id = {"train": 0, "val": 1, "test": 2}
    cursor = 0
    for record in records:
        offsets.append(cursor)
        lengths.append(record.length)
        species.append(record.species)
        clade.append(record.clade)
        split.append(split_to_id[record.split])
        aa_flat.extend(record.aa_ids)
        codon_flat.extend(record.codon_ids)
        cursor += record.length
    return {
        "aa": torch.tensor(aa_flat, dtype=torch.uint8),
        "codon": torch.tensor(codon_flat, dtype=torch.uint8),
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "lengths": torch.tensor(lengths, dtype=torch.int16),
        "species": torch.tensor(species, dtype=torch.int16),
        "clade": torch.tensor(clade, dtype=torch.int16),
        "split": torch.tensor(split, dtype=torch.int8),
    }


def _empty_split_tensors(num_records: int, num_tokens: int) -> Dict[str, torch.Tensor]:
    return {
        "aa": torch.empty((num_tokens,), dtype=torch.uint8),
        "codon": torch.empty((num_tokens,), dtype=torch.uint8),
        "offsets": torch.empty((num_records,), dtype=torch.int64),
        "lengths": torch.empty((num_records,), dtype=torch.int16),
        "species": torch.empty((num_records,), dtype=torch.int16),
        "clade": torch.empty((num_records,), dtype=torch.int16),
    }


def _progress(phase: str, rows: int, stats: Dict[str, Dict[str, int]], started: float) -> None:
    payload: Dict[str, Any] = {
        "phase": phase,
        "rows_seen": rows,
        "elapsed_sec": round(time.time() - started, 1),
    }
    for split in SPLITS:
        payload[f"{split}_records"] = stats[split]["records"]
        payload[f"{split}_tokens"] = stats[split]["tokens"]
    print(json.dumps(payload, sort_keys=True), flush=True)


def prepare_packed_splits(
    input_csv: str | Path,
    out_dir: str | Path,
    species_to_label: Dict[str, int],
    clade_to_label: Dict[str, int],
    max_codons: int,
    *,
    force: bool = False,
    progress_rows: int = 100_000,
) -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    if meta_path.exists() and not force:
        with open(meta_path) as handle:
            return json.load(handle)

    stats = {split: {"records": 0, "tokens": 0} for split in SPLITS}
    skipped = 0
    rows_seen = 0
    started = time.time()
    with open(input_csv, newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows_seen += 1
            record = encode_row(row, species_to_label, clade_to_label, max_codons)
            if record is None:
                skipped += 1
            else:
                stats[record.split]["records"] += 1
                stats[record.split]["tokens"] += record.length
            if progress_rows > 0 and rows_seen % progress_rows == 0:
                _progress("count", rows_seen, stats, started)

    tensors = {
        split: _empty_split_tensors(stats[split]["records"], stats[split]["tokens"])
        for split in SPLITS
    }
    record_cursor = {split: 0 for split in SPLITS}
    token_cursor = {split: 0 for split in SPLITS}
    fill_stats = {split: {"records": 0, "tokens": 0} for split in SPLITS}
    rows_seen_fill = 0
    fill_started = time.time()
    with open(input_csv, newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows_seen_fill += 1
            record = encode_row(row, species_to_label, clade_to_label, max_codons)
            if record is None:
                continue
            split = record.split
            rec_pos = record_cursor[split]
            tok_pos = token_cursor[split]
            length = record.length
            split_tensors = tensors[split]
            split_tensors["offsets"][rec_pos] = tok_pos
            split_tensors["lengths"][rec_pos] = length
            split_tensors["species"][rec_pos] = record.species
            split_tensors["clade"][rec_pos] = record.clade
            split_tensors["aa"][tok_pos : tok_pos + length] = torch.tensor(record.aa_ids, dtype=torch.uint8)
            split_tensors["codon"][tok_pos : tok_pos + length] = torch.tensor(record.codon_ids, dtype=torch.uint8)
            record_cursor[split] += 1
            token_cursor[split] += length
            fill_stats[split]["records"] += 1
            fill_stats[split]["tokens"] += length
            if progress_rows > 0 and rows_seen_fill % progress_rows == 0:
                _progress("fill", rows_seen_fill, fill_stats, fill_started)

    for split in SPLITS:
        if record_cursor[split] != stats[split]["records"] or token_cursor[split] != stats[split]["tokens"]:
            raise RuntimeError(f"packed cursor mismatch for {split}")
        torch.save(tensors[split], out / f"{split}.pt")

    metadata: Dict[str, Any] = {
        "version": 1,
        "input_csv": str(input_csv),
        "max_codons": max_codons,
        "num_species": len(species_to_label),
        "num_clades": len(clade_to_label),
        "rows_seen": rows_seen,
        "skipped_records": skipped,
        "splits": stats,
        "created_unix": time.time(),
    }
    tmp_path = meta_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    tmp_path.replace(meta_path)
    return metadata
