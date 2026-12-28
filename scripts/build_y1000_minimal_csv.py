import os
#!/usr/bin/env python3
import csv
import hashlib
import io
import json
import re
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BASE = Path(os.environ.get("VENUSCODON_DATA_DIR", "./data/y1000"))
CDS_TAR = BASE / "y1000p_cds_files.tar"
PEP_TAR = BASE / "y1000p_pep_files.tar.gz"
OUT_DIR = BASE / "y1000_model_csv"
PHYLO_CODES = OUT_DIR / "y1000_tip_phylo_codes.tsv"
TAXONOMY_TSV = OUT_DIR / "y1000_species_taxonomy.tsv"
PEP_EXTRACTED = BASE / "y1000p_pep_extracted"
CSV_OUT = OUT_DIR / "y1000_cds_minimal.csv"
SUMMARY_OUT = OUT_DIR / "y1000_cds_minimal_summary.json"

RANKS = [
    "superkingdom",
    "kingdom",
    "phylum",
    "subphylum",
    "class",
    "order",
    "family",
    "genus",
    "species",
]

GENETIC_CODE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def norm_key(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def species_guess_from_tip(tip):
    parts = [p for p in tip.replace(" ", "_").split("_") if p]
    if len(parts) < 2:
        return tip.replace("_", " ")
    genus, second = parts[0], parts[1]
    if second in {"sp.", "sp", "cf.", "aff."}:
        return f"{genus} {second} {parts[2]}" if len(parts) >= 3 else f"{genus} {second}"
    if second in {"nov.", "nov"} and len(parts) >= 3:
        return f"{genus} {second} {parts[2]}"
    return f"{genus} {second}"


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def query_ncbi(name):
    empty = {
        "taxonomy_match_status": "not_found",
        "taxonomy_query": name,
        "taxonomy_query_used": "",
        "ncbi_taxid": "",
        "ncbi_scientific_name": "",
        "tax_lineage": "",
        **{r: "" for r in RANKS},
    }
    taxid = ""
    query_used = ""
    for term in [f"{name}[Scientific Name]", name]:
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode(
            {"db": "taxonomy", "term": term, "retmode": "json", "retmax": "5"}
        )
        try:
            import json as _json
            ids = _json.loads(fetch(url)).get("esearchresult", {}).get("idlist", [])
        except Exception:
            ids = []
        if ids:
            taxid = ids[0]
            query_used = term
            break
        time.sleep(0.2)
    if not taxid:
        return empty
    time.sleep(0.2)
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + urllib.parse.urlencode(
        {"db": "taxonomy", "id": taxid, "retmode": "xml"}
    )
    try:
        root = ET.fromstring(fetch(url))
        taxon = root.find(".//Taxon")
        sci = taxon.findtext("ScientificName") or ""
        lineage = taxon.findtext("Lineage") or ""
        by_rank = {r: "" for r in RANKS}
        for t in taxon.findall("./LineageEx/Taxon"):
            rank = t.findtext("Rank") or ""
            if rank in by_rank:
                by_rank[rank] = t.findtext("ScientificName") or ""
        rank = taxon.findtext("Rank") or ""
        if rank in by_rank:
            by_rank[rank] = sci
        return {
            "taxonomy_match_status": "found",
            "taxonomy_query": name,
            "taxonomy_query_used": query_used,
            "ncbi_taxid": taxid,
            "ncbi_scientific_name": sci,
            "tax_lineage": lineage + ("; " + sci if sci and not lineage.endswith(sci) else ""),
            **by_rank,
        }
    except Exception as e:
        empty["taxonomy_match_status"] = f"fetch_failed:{type(e).__name__}"
        empty["taxonomy_query_used"] = query_used
        empty["ncbi_taxid"] = taxid
        return empty


def load_phylo_codes():
    rows = {}
    with PHYLO_CODES.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            rows[row["local_label"]] = row
    return rows


def load_or_update_taxonomy(phylo_by_label):
    expected = sorted({species_guess_from_tip(r["tree_tip_id"]) for r in phylo_by_label.values()})
    cache = {}
    if TAXONOMY_TSV.exists():
        with TAXONOMY_TSV.open(encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                cache[row["species_name_guess"]] = row

    missing = [x for x in expected if x not in cache]
    if missing:
        fieldnames = [
            "species_name_guess",
            "taxonomy_match_status",
            "taxonomy_query",
            "taxonomy_query_used",
            "ncbi_taxid",
            "ncbi_scientific_name",
            *RANKS,
            "tax_lineage",
        ]
        mode = "a" if TAXONOMY_TSV.exists() and TAXONOMY_TSV.stat().st_size else "w"
        with TAXONOMY_TSV.open(mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            if mode == "w":
                writer.writeheader()
            for i, name in enumerate(missing, 1):
                rec = query_ncbi(name)
                row = {"species_name_guess": name, **{k: rec.get(k, "") for k in fieldnames if k != "species_name_guess"}}
                writer.writerow(row)
                cache[name] = row
                if i % 25 == 0:
                    f.flush()
                    print(f"taxonomy {i}/{len(missing)} newly queried", file=sys.stderr, flush=True)
                time.sleep(0.34)
    return cache


def safe_extract_pep():
    if PEP_EXTRACTED.exists():
        n = sum(1 for _ in PEP_EXTRACTED.rglob("*.pep"))
        if n >= 1154:
            return
    PEP_EXTRACTED.mkdir(exist_ok=True)
    with tarfile.open(PEP_TAR, "r:gz") as t:
        for m in t:
            if not m.isfile() or not m.name.endswith(".pep"):
                continue
            out = PEP_EXTRACTED / Path(m.name).name
            fh = t.extractfile(m)
            if fh is None:
                continue
            with out.open("wb") as f:
                f.write(fh.read())


def build_pep_lookup():
    safe_extract_pep()
    exact = {}
    normalized = {}
    for p in PEP_EXTRACTED.glob("*.pep"):
        name = p.name
        if name.endswith(".final.pep"):
            label = name[: -len(".final.pep")]
        elif name.endswith(".sgd.pep"):
            label = name[: -len(".sgd.pep")] + ".sgd"
        else:
            continue
        exact[label] = p
        normalized[norm_key(label)] = p
    return exact, normalized


def fasta_records(data):
    header = None
    parts = []
    for raw in data.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(b">"):
            if header is not None:
                yield header, b"".join(parts).decode("ascii", "replace")
            header = line[1:].decode("utf-8", "replace")
            parts = []
        else:
            parts.append(b"".join(line.split()).upper().replace(b"U", b"T"))
    if header is not None:
        yield header, b"".join(parts).decode("ascii", "replace")


def parse_pep_file(path):
    records = {}
    data = path.read_bytes()
    for header, seq in fasta_records(data):
        rec_id = header.split()[0]
        seq = seq.upper().replace("*", "").replace("_", "")
        records[rec_id] = seq
    return records


def translate(cds):
    aa = []
    for i in range(0, len(cds), 3):
        codon = cds[i : i + 3]
        if len(codon) != 3:
            return ""
        aa.append(GENETIC_CODE.get(codon, "X"))
    return "".join(aa)


def gene_key(cds_id, local_label):
    token = cds_id.split()[0]
    prefix = local_label + "."
    if token.startswith(prefix):
        return token[len(prefix) :]
    parts = token.split(".")
    if len(parts) >= 2 and parts[-2].startswith("g"):
        return ".".join(parts[-2:])
    return parts[-1]


def iter_cds_members():
    with tarfile.open(CDS_TAR, "r|") as outer:
        for member in outer:
            if member.isfile() and member.name.endswith(".final.cds.tar.gz"):
                yield outer, member


def main():
    OUT_DIR.mkdir(exist_ok=True)
    phylo_by_label = load_phylo_codes()
    pep_exact, pep_norm = build_pep_lookup()

    fieldnames = [
        "local_label",
        "tree_tip_id",
        "phylo_code_d6",
        "species_name",
        "cds_id",
        "gene_model_id",
        "protein_seq",
        "cds_seq",
        "sequence_sha256",
    ]
    summary = {
        "input_cds_records": 0,
        "written_records": 0,
        "skipped_len_not_mod3": 0,
        "skipped_missing_pep_file": 0,
        "skipped_missing_pep_record": 0,
        "skipped_internal_stop": 0,
        "skipped_translation_mismatch": 0,
        "taxonomy": "skipped_by_user_request",
    }

    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        with tarfile.open(CDS_TAR, "r|") as outer:
            for member in outer:
                if not member.isfile() or not member.name.endswith(".final.cds.tar.gz"):
                    continue
                local_label = Path(member.name).name[: -len(".final.cds.tar.gz")]
                phy = phylo_by_label.get(local_label)
                if phy is None:
                    continue
                pep_path = pep_exact.get(local_label) or pep_norm.get(norm_key(local_label))
                if pep_path is None:
                    pep_records = None
                else:
                    pep_records = parse_pep_file(pep_path)

                species_name = species_guess_from_tip(phy["tree_tip_id"])
                fh = outer.extractfile(member)
                if fh is None:
                    continue
                inner_bytes = fh.read()
                with tarfile.open(fileobj=io.BytesIO(inner_bytes), mode="r:gz") as inner:
                    for inner_member in inner:
                        if not inner_member.isfile():
                            continue
                        ifh = inner.extractfile(inner_member)
                        if ifh is None:
                            continue
                        for header, cds in fasta_records(ifh.read()):
                            summary["input_cds_records"] += 1
                            if len(cds) % 3 != 0:
                                summary["skipped_len_not_mod3"] += 1
                                continue
                            if pep_records is None:
                                summary["skipped_missing_pep_file"] += 1
                                continue
                            cds_id = header.split()[0]
                            gkey = gene_key(cds_id, local_label)
                            protein = pep_records.get(gkey)
                            if protein is None:
                                summary["skipped_missing_pep_record"] += 1
                                continue
                            translated = translate(cds)
                            if not translated:
                                summary["skipped_len_not_mod3"] += 1
                                continue
                            if "*" in translated[:-1]:
                                summary["skipped_internal_stop"] += 1
                                continue
                            translated_no_stop = translated[:-1] if translated.endswith("*") else translated
                            if translated_no_stop != protein:
                                summary["skipped_translation_mismatch"] += 1
                                continue
                            writer.writerow(
                                {
                                    "local_label": local_label,
                                    "tree_tip_id": phy["tree_tip_id"],
                                    "phylo_code_d6": phy["phylo_code_d6"],
                                    "species_name": species_name,
                                    "cds_id": cds_id,
                                    "gene_model_id": gkey,
                                    "protein_seq": protein,
                                    "cds_seq": cds,
                                    "sequence_sha256": hashlib.sha256(cds.encode("ascii", "replace")).hexdigest(),
                                }
                            )
                            summary["written_records"] += 1
                            if summary["written_records"] % 500000 == 0:
                                print(f"written {summary['written_records']} records", file=sys.stderr, flush=True)

    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"csv={CSV_OUT}")
    print(f"summary={SUMMARY_OUT}")


if __name__ == "__main__":
    main()
