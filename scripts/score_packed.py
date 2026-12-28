#!/usr/bin/env python3
"""Score the packed Y1000 splits (train / validation / test / leftout5species_test) with the CDS-only SharedMLP, one shard per GPU.

For every record: packed codon ids -> CDS string (CODONS TCAG order, id = index + 2) -> encoder tokens WITHOUT flanks (limits 1024 / 0 / 0, null
species) -> fold-encoder embedding [CLS | masked mean] -> standardise with the label-free statistics of the head file (fp16 rounding as in the
training pipeline, |z| clip 10) -> SharedMLP head(s), null species id.  Only the scores are stored, not the embeddings.

  python score_packed.py --shard 3 --nshards 8 --out-dir OUT          (CUDA_VISIBLE_DEVICES selects the card)

Output per shard in OUT: scores_<split>_s<shard>.npy (float32 [n, n_seeds]) and idx_<split>_s<shard>.npy (int64 record index in the split),
DONE_<shard>.json written last.  The encoder / tokenisation / batching code is imported from extract_cdsonly.py (the module that produced the
embeddings the heads were trained on), never copied."""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn

BASE = os.environ.get("VENUSCODON_WORK_DIR", ".")
D = BASE + "/virtualcell_v4/sifig1_rm"
sys.path.insert(0, D)
import extract_cdsonly as ex  # noqa: E402

PACKED = os.path.join(BASE, "data", "packed_leftout_highcsi")
SPLITS = {"train": "pretrain/train.pt", "validation": "pretrain/val.pt", "test": "pretrain/test.pt",
          "leftout5species_test": "species_leftout/test.pt"}
CODONS = [a + b + c for a in "TCAG" for b in "TCAG" for c in "TCAG"]
LUT = np.array([b"NNN", b"NNN"] + [c.encode() for c in CODONS], dtype="S3")  # packed id 0/1 = pad/mask, 2..65 = codons


class Head(nn.Module):
    """inference form of the SharedMLP (shared_cdsonly75.MLP): null species id => no species embedding is added."""

    def __init__(self, d_in=1536, hidden=256):
        super().__init__()
        self.fc1, self.fc2, self.head = nn.Linear(d_in, hidden), nn.Linear(hidden, hidden), nn.Linear(hidden, 1)
        self.sp_emb = nn.Embedding(76, hidden, padding_idx=0)
        self.act = nn.GELU()

    def forward(self, x):
        return self.head(self.act(self.fc2(self.act(self.fc1(x))))).squeeze(-1)


def load_split(name):
    path = f"{PACKED}/{SPLITS[name]}"
    try:
        d = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception:  # noqa: BLE001
        d = torch.load(path, map_location="cpu", weights_only=True)
    return d


def cds_strings(d, idx):
    codon, offs, lens = d["codon"].numpy(), d["offsets"].numpy(), d["lengths"].numpy()
    out = []
    for i in idx:
        o, n = int(offs[i]), int(lens[i])
        c = codon[o:o + n]
        out.append(LUT[c].tobytes().decode())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--nshards", type=int, required=True)
    ap.add_argument("--splits", default="train,validation,test,leftout5species_test")
    ap.add_argument("--head", default=D + "/rescore/head_full_f0.pt")
    ap.add_argument("--ckpt", default=BASE + "/virtualcell_v3/runs/encoder/fold0/s2/epoch_07.pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit-per-split", type=int, default=0, help="smoke test: only the first LIMIT records of each split's shard")
    ap.add_argument("--tok-workers", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=65536)
    ap.add_argument("--verify", type=int, default=16)
    ap.add_argument("--stall-minutes", type=float, default=10.0)
    a = ap.parse_args()
    sid = f"{a.shard:02d}"
    out = a.out_dir
    os.makedirs(out + "/logs", exist_ok=True)
    log = ex.Log(f"{out}/logs/score_{sid}.log", prefix=f"[s{a.shard}/{a.nshards}] ")
    t_start = time.time()
    hd = torch.load(a.head, map_location="cpu", weights_only=False)
    seeds = sorted(hd["heads"])
    log(f"head {a.head}: fold {hd['fold']} {hd['feature']}, {hd['steps']} steps, {hd['n_genes']} labelled genes, seeds {seeds}; encoder {a.ckpt}")

    # ---- 1. packed records of this shard -> CDS strings -> tokens (CPU, before CUDA init so that fork is safe)
    t0 = time.time()
    names, idx_of, cds = [], {}, []
    for name in a.splits.split(","):
        d = load_split(name)
        n = int(d["lengths"].shape[0])
        idx = np.arange(a.shard, n, a.nshards, dtype=np.int64)
        if a.limit_per_split:
            idx = idx[:a.limit_per_split]
        assert int(d["codon"].max()) <= 65 and int(d["codon"].min()) >= 2, "codon ids outside 2..65"
        assert int(d["lengths"][idx].max()) <= 1024
        idx_of[name] = idx
        cds.extend(cds_strings(d, idx))
        names.append(name)
        log(f"{name}: {n:,} records, {len(idx):,} in this shard")
        del d
    n_all = len(cds)
    empty = [""] * n_all
    t_str = time.time() - t0
    t0 = time.time()
    tok = ex.tokenize_genes(empty, cds, empty, (1024, 0, 0), workers=a.tok_workers)
    t_tok = time.time() - t0
    lens = tok["lens"]
    del cds
    order, batches = ex.plan_batches(lens, a.max_tokens, 1024)
    pad_total = int(sum((e - s) * L for s, e, L in batches))
    real_total = int(lens.sum())
    real_cum = np.cumsum(lens[order])
    log(f"{n_all:,} CDS (strings {t_str:.0f}s, tokenised {t_tok:.0f}s); tokens real {real_total:,} padded {pad_total:,} (+{100 * (pad_total / real_total - 1):.2f}%); "
        f"{len(batches):,} batches; len min/med/max {lens.min()}/{int(np.median(lens))}/{lens.max()}")

    # ---- 2. encoder + heads on the device
    dev = torch.device("cuda")
    torch.cuda.init()
    monitor = ex.GpuMonitor(log, 15.0, a.stall_minutes)
    monitor.start()
    model, minfo = ex.load_encoder(a.ckpt, dev, log)
    assert minfo["limits"]["max_codons"] == 1024
    log(f"encoder loaded: epoch {minfo['epoch']} step {minfo['step']}, {minfo['n_params']:,} params; missing={minfo['missing_keys']} unexpected={minfo['unexpected_keys']}")
    heads = []
    for s in seeds:
        h = Head().to(dev).eval()
        h.load_state_dict(hd["heads"][s], strict=True)
        heads.append(h)
    mean, std, clip = hd["mean"].to(dev), hd["std"].to(dev), float(hd["clip"])
    db = ex.DeviceBatcher(tok, np.zeros(n_all, dtype=np.int64), order, dev)  # null species for every gene
    torch.cuda.synchronize()
    rows_cap = 32
    specs = []
    for bi in sorted({0, len(batches) // 2, len(batches) - 1}):
        s_, e_, L_ = batches[bi]
        specs.append((s_, min(e_, s_ + rows_cap), L_))
    st = ex.attention_selftest(model, db, specs, dev, True, "auto")
    log(f"attention self-test: max rel err {st['max_rel_err']:.2e} -> {'OK' if st['max_rel_err'] <= 0.05 else 'FAILED'}")
    if st["max_rel_err"] > 0.05:
        return 4
    prog = ex.Progress(log, "rescore", n_all, real_total, pad_total, 20.0, True, f"{out}/status_{sid}.json", monitor, 0)
    prog.bind(real_cum)
    monitor.compute.set()
    t_c0 = time.time()
    prog.t0 = prog.last = t_c0
    emb = ex.run_embedding(model, db, batches, dev, True, torch.float16, tick=prog.tick)
    torch.cuda.synchronize()
    t_comp = time.time() - t_c0
    prog.tick(n_all, pad_total, final=True)
    monitor.compute.clear()
    log(f"embedding done: {n_all / t_comp:,.0f} genes/s, {fmt(t_comp)}")

    # ---- 3. exact-path spot check of the stored rows, then heads
    nonfinite = int((~torch.isfinite(emb).all(1)).sum())
    ver = None
    if a.verify:
        sel = sorted(set(np.linspace(0, n_all - 1, a.verify).astype(int).tolist()) | {int(order[0])})
        with torch.inference_mode():
            ref = np.zeros((len(sel), ex.DIM))
            for j, i in enumerate(sel):
                p, q = int(tok["offs"][i]), int(tok["offs"][i + 1])
                ids = torch.from_numpy(tok["ids"][p:q]).long().unsqueeze(0).to(dev)
                kind = torch.from_numpy(tok["kind"][p:q]).long().unsqueeze(0).to(dev)
                with ex.sdpa_kernel(ex.SDPBackend.MATH):
                    cls, mn = model.gene_embedding(ids, kind, torch.ones_like(ids, dtype=torch.bool), torch.zeros(1, dtype=torch.long, device=dev))
                ref[j] = torch.cat([cls, mn], 1)[0].double().cpu().numpy()
        got = emb[torch.tensor(sel, device=dev)].double().cpu().numpy()
        cosv = (got * ref).sum(1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(ref, axis=1) + 1e-30)
        ver = {"n": len(sel), "min_cosine": float(cosv.min()), "max_abs_over_rms": float(np.abs(got - ref).max() / np.sqrt((ref ** 2).mean()))}
        log(f"verify vs exact fp32 ({len(sel)} genes): min cosine {ver['min_cosine']:.8f}, max abs/rms {ver['max_abs_over_rms']:.4f}")
    scores = np.zeros((n_all, len(seeds)), np.float32)
    with torch.inference_mode():
        for i in range(0, n_all, 65536):
            z = ((emb[i:i + 65536].float() - mean) / std).clamp_(-clip, clip).half().float()  # same rounding as the stored training features
            scores[i:i + 65536] = torch.stack([h(z) for h in heads], 1).cpu().numpy()
    assert np.isfinite(scores).all(), "non-finite scores"

    # ---- 4. write per split
    p = 0
    for name in names:
        idx = idx_of[name]
        sc = scores[p:p + len(idx)]
        np.save(f"{out}/idx_{name}_s{sid}.npy", idx)
        np.save(f"{out}/scores_{name}_s{sid}.npy", sc)
        p += len(idx)
    json.dump({"shard": a.shard, "nshards": a.nshards, "n": n_all, "splits": {k: int(len(v)) for k, v in idx_of.items()}, "seeds": seeds,
               "head": a.head, "ckpt": a.ckpt, "nonfinite_emb_rows": nonfinite, "verify": ver, "gpu": monitor.summary(),
               "timing_s": {"strings": round(t_str, 1), "tokenise": round(t_tok, 1), "compute": round(t_comp, 1), "total": round(time.time() - t_start, 1)},
               "limit_per_split": a.limit_per_split, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, open(f"{out}/DONE_{sid}.json", "w"), indent=1)
    log(f"DONE: {n_all:,} records, non-finite embedding rows {nonfinite}, total {fmt(time.time() - t_start)}")
    monitor.stop_evt.set()
    return 0


def fmt(s):
    return ex.fmt_dur(s)


if __name__ == "__main__":
    sys.exit(main())
