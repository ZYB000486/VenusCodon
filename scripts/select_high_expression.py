#!/usr/bin/env python3
"""Build the re-scored High-expression selections from the SharedMLP scores of score_packed.py.

Same construction as build_crossmedian_two_views.py (crossmedian_..._20260704), with ONE component replaced:
  score top 10 %  : was the weighted mean percentile rank of 67 species scoring functions, now the CDS-only SharedMLP score = MEAN OF THE 3 SEEDS
  CAI/CSI top 10 %: unchanged (read from the original directory; it depends on the packed `csi` field only)
  abundance hits  : unchanged (read from the original directory; exact-sequence matches of the labelled abundance top 10 %)
  high_expression (canonical name; legacy engineering name `mixed_broadened`) = score10 U cai10 U abundance;  top_positions() = ceil(10 % * n) by argpartition.
Only the canonical High-expression view is written (the sibling `pure_high_expression` of the original directory is not rebuilt).
Per split: the score is a single model output, so the 'within-split percentile rank' step of the original is a monotone no-op for the top-10 % cut.
Seed sensitivity (reported, not used): the selection with seed 0 alone / pairs of seeds is compared with the 3-seed-mean selection."""
import json, math, os, sys, time
import numpy as np

BASE = os.environ.get("VENUSCODON_WORK_DIR", ".")
D = BASE + "/virtualcell_v4/sifig1_rm/rescore"
OLD = os.path.join(BASE, "data", "high_expression_prev")
NEW = os.path.join(BASE, "data", "high_expression")
SPLITS = ("train", "validation", "test", "leftout5species_test")
TOP = 0.1


def top_positions(values, frac):  # identical to build_crossmedian_two_views.top_positions
    n = len(values)
    k = max(1, int(math.ceil(n * frac)))
    return np.arange(n, dtype=np.int64) if k >= n else np.argpartition(values, n - k)[n - k:].astype(np.int64)


def save_indices(path, indices):  # identical file format to the original
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.array(sorted(map(int, indices)), dtype=np.int64)
    np.save(path + ".npy", arr)
    with open(path + ".tsv", "w") as f:
        f.write("record_index\n")
        f.writelines(f"{int(x)}\n" for x in arr)
    return arr


def main():
    full = D + "/full"
    done = [json.load(open(f"{full}/DONE_{s:02d}.json")) for s in range(8)]
    assert all(d["limit_per_split"] == 0 and d["nshards"] == 8 for d in done)
    summaries, prov = [], {"shards": done, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "head": done[0]["head"], "ckpt": done[0]["ckpt"]}
    for split in SPLITS:
        t0 = time.time()
        old_sum = json.load(open(f"{OLD}/splits/{split}/summary.json"))
        n = int(old_sum["total_records"])
        sc = np.full((n, 3), np.nan, np.float32)
        seen = np.zeros(n, bool)
        for s in range(8):
            idx = np.load(f"{full}/idx_{split}_s{s:02d}.npy")
            assert not seen[idx].any()
            seen[idx] = True
            sc[idx] = np.load(f"{full}/scores_{split}_s{s:02d}.npy")
        assert seen.all() and np.isfinite(sc).all(), (split, int((~seen).sum()))
        s0, s3 = sc[:, 0], sc.mean(1)
        score_set = set(map(int, top_positions(s3, TOP)))  # 3-seed mean (the delivered score)
        score0_set = set(map(int, top_positions(s0, TOP)))
        old_score = set(map(int, np.load(f"{OLD}/mixed_broadened/{split}/score_top10_record_indices.npy")))
        cai_set = set(map(int, np.load(f"{OLD}/mixed_broadened/{split}/cai_top10_record_indices.npy")))
        ab_set = set(map(int, np.load(f"{OLD}/mixed_broadened/{split}/abundance_top10_matched_record_indices.npy")))
        old_mixed = set(map(int, np.load(f"{OLD}/mixed_broadened/{split}/selected_record_indices.npy")))
        assert old_mixed == old_score | cai_set | ab_set, "original sets are not reproduced by their own union"
        mixed_set = score_set | cai_set | ab_set
        os.makedirs(f"{NEW}/splits/{split}", exist_ok=True)
        np.save(f"{NEW}/splits/{split}/sharedmlp_score.npy", s3.astype(np.float32))  # 3-seed mean
        np.save(f"{NEW}/splits/{split}/sharedmlp_scores_3seeds.npy", sc)
        r = f"{NEW}/high_expression/{split}"
        save_indices(f"{r}/selected_record_indices", mixed_set)
        save_indices(f"{r}/score_top10_record_indices", score_set)
        save_indices(f"{r}/cai_top10_record_indices", cai_set)
        save_indices(f"{r}/abundance_top10_matched_record_indices", ab_set)
        json.dump({"view": "high_expression", "legacy_name": "mixed_broadened", "split": split, "total_records": n, "score_top10_records": len(score_set),
                   "cai_top10_records": len(cai_set), "abundance_top10_matched_records": len(ab_set),
                   "selected_records": len(mixed_set), "selected_percent_of_split": 100.0 * len(mixed_set) / n},
                  open(f"{r}/summary.json", "w"), indent=2, sort_keys=True)
        inter = len(score_set & old_score)
        row = {"split": split, "total_records": n, "score_top10_records": len(score_set), "cai_top10_records": len(cai_set),
               "abundance_top10_matched_records": len(ab_set), "high_expression_records": len(mixed_set),
               "high_expression_percent": 100.0 * len(mixed_set) / n,
               "old_high_expression_records": len(old_mixed), "new_vs_old_score10_overlap": inter,
               "new_vs_old_score10_overlap_frac": inter / len(score_set), "new_vs_old_high_expression_jaccard": len(mixed_set & old_mixed) / len(mixed_set | old_mixed),
               "new_score10_in_cai10_frac": len(score_set & cai_set) / len(score_set), "old_score10_in_cai10_frac": len(old_score & cai_set) / len(old_score),
               "seed0_vs_3seedmean_score10_overlap_frac": len(score_set & score0_set) / len(score_set),
               "seed_pairs_score10_overlap_frac": [len(set(map(int, top_positions(sc[:, a], TOP))) & set(map(int, top_positions(sc[:, b], TOP)))) / len(score_set)
                                                   for a, b in ((0, 1), (0, 2), (1, 2))],
               "score_corr_seed0_3mean_pearson": float(np.corrcoef(s0, s3)[0, 1]), "elapsed_sec": round(time.time() - t0, 1)}
        json.dump(row, open(f"{NEW}/splits/{split}/summary.json", "w"), indent=2, sort_keys=True)
        summaries.append(row)
        print(json.dumps(row), flush=True)
    json.dump({"splits": summaries, "provenance": prov}, open(f"{NEW}/summary_all_splits.json", "w"), indent=2, sort_keys=True)
    keys = [k for k in summaries[0] if k != "seed_pairs_score10_overlap_frac"]
    with open(f"{NEW}/summary_all_splits.tsv", "w") as f:
        f.write("\t".join(keys) + "\n")
        for r in summaries:
            f.write("\t".join(str(r[k]) for k in keys) + "\n")


if __name__ == "__main__":
    main()
