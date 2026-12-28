#!/usr/bin/env python3
"""Final-inference codon accuracy: uniform-state (UDLM / Duo) sampler vs. masked-model decoders.

Uniform-state models (mask_policy == "uniform_state") are decoded with the sampler recommended by
UDLM (Schiff et al. 2024) / Duo (Sahoo et al. 2025):
  * start from the uniform prior z_1 over each position's synonymous codons;
  * "anc:N"  : N ancestral steps z_s ~ q(z_s | z_t, x_hat) on t_k = 1 - k (1-delta)/N, then a Greedy-Tail
               step (one more forward at t = delta + per-position argmax), i.e. N + 1 forward passes;
  * "mix:N"  : same schedule, but the transition is the exact mixture  sum_m x_hat_m q(z_s | z_t, x = e_m)
               (D3PM-style; exact when x_hat is the true posterior mean, which the CE term pushes towards);
  * "det:N"  : same schedule but each ancestral step takes the argmax of the posterior (NOT in the papers;
               a deterministic self-correcting variant);
  * "oneshot": N = 0, a single forward at t = 1 on pure noise + argmax.
Masked models are decoded with the existing decoders in scripts/evaluate_decode_modes.py:
  "oneshot" (all-[MASK] argmax), "refine" (repo default 4 rounds x 5%), "fhs:N" (N-step random-order
  parallel sampling, T = 1 -- the masked-diffusion counterpart of ancestral sampling).
Metric: codon accuracy over all valid positions vs. the natural CDS, ratio-estimator SE over sequences,
paired difference vs. the first model's one-shot on the identical sequences.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import train_y1000 as base
from src.codon import GRID_PAD_ID, build_legal_tables

DELTA = 1e-3
ROOT = Path(__file__).resolve().parent


def load_edm():
    spec = importlib.util.spec_from_file_location("edm", ROOT / "scripts" / "evaluate_decode_modes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cand_probs(logits: torch.Tensor, cand: torch.Tensor, cvalid: torch.Tensor) -> torch.Tensor:
    cl = logits.gather(-1, cand).float().masked_fill(~cvalid, -1e9)
    return torch.softmax(cl, dim=-1)


def uniform_posterior(probs, zl, cvalid, kk, alpha_t, alpha_s, mixture=False):
    """q(z_s | z_t, x) for uniform-state diffusion on each position's synonymous set, alpha_t < alpha_s.

    plug-in (UDLM / Duo): x := probs inside the closed form  q_j ~ a_j (alpha_s x_j + (1-alpha_s)/K),
        a_j = (1 - r) + K r 1[j = z_t], r = alpha_t / alpha_s.
    mixture (D3PM-style, exact if probs = E[x | z_t]):  sum_m probs_m * q(. | z_t, x = e_m).
    """
    num_cand = probs.size(-1)
    r = alpha_t / alpha_s
    a = (1.0 - r) + kk * r * F.one_hot(zl, num_cand).float()
    if not mixture:
        q = a * (alpha_s * probs + (1.0 - alpha_s) / kk) * cvalid
        return q / q.sum(-1, keepdim=True).clamp_min(1e-30)
    q = torch.zeros_like(probs)
    for m in range(num_cand):
        w = a * (alpha_s * F.one_hot(torch.full_like(zl, m), num_cand).float() + (1.0 - alpha_s) / kk) * cvalid
        q = q + probs[..., m : m + 1] * w / w.sum(-1, keepdim=True).clamp_min(1e-30)
    return q


@torch.no_grad()
def run_uniform_sampler(
    predict: Callable[[torch.Tensor, float], torch.Tensor],
    aa: torch.Tensor,
    valid: torch.Tensor,
    legal_ids: torch.Tensor,
    legal_mask: torch.Tensor,
    gen: torch.Generator,
    *,
    steps: int,
    mode: str = "ancestral",
    greedy_tail: bool = True,
    delta: float = DELTA,
):
    """Returns (codon grid ids [B, L], number of forward passes). ``predict(grid, t) -> logits [B, L, V]``."""
    device = aa.device
    cand = legal_ids[aa]
    cvalid = legal_mask[aa]
    kf = cvalid.sum(-1).clamp_min(1)
    num_cand = cand.size(-1)
    kk = kf.unsqueeze(-1).float()

    def grid_of(zl: torch.Tensor) -> torch.Tensor:
        ids = cand.gather(-1, zl.unsqueeze(-1)).squeeze(-1)
        return torch.where(valid, ids, torch.full_like(ids, GRID_PAD_ID))

    u = torch.rand(aa.shape, device=device, generator=gen)
    zl = torch.minimum((u * kf).long(), kf - 1)
    times = [1.0 - k * (1.0 - delta) / steps for k in range(steps + 1)] if steps > 0 else [1.0]
    nfe = 0
    for k in range(steps):
        t, s = times[k], times[k + 1]
        probs = cand_probs(predict(grid_of(zl), t), cand, cvalid)
        nfe += 1
        q = uniform_posterior(probs, zl, cvalid, kk, 1.0 - t, 1.0 - s, mixture=(mode == "mix"))
        q = torch.where(valid.unsqueeze(-1), q, torch.full_like(q, 1.0 / num_cand))
        if mode in ("ancestral", "mix"):
            zl = torch.multinomial(q.reshape(-1, num_cand), 1, generator=gen).reshape(aa.shape)
        elif mode == "det":
            zl = q.argmax(-1)
        else:
            raise ValueError(mode)
    if not greedy_tail:
        return grid_of(zl), nfe
    probs = cand_probs(predict(grid_of(zl), times[-1]), cand, cvalid)
    nfe += 1
    return grid_of(probs.argmax(-1)), nfe


def setup_device(cpu: bool):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if cpu or not torch.cuda.is_available():
        return torch.device("cpu"), 0, 1
    if world > 1:
        local = int(os.environ["LOCAL_RANK"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local)
        return torch.device(f"cuda:{local}"), dist.get_rank(), world
    torch.cuda.set_device(0)
    return torch.device("cuda:0"), 0, 1


def amp_factory(device: torch.device):
    if device.type == "cuda":
        return lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext


def load_model(path: str, device: torch.device):
    ck = torch.load(path, map_location="cpu")
    cfg = ck["config"]
    model = base.build_model_from_config(cfg)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    real_missing = [m for m in missing if not (m.startswith("esm.contact_head.") or m.startswith("mask_ratio_proj."))]
    if real_missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch {path}: {real_missing} {unexpected}")
    kind = "udlm" if str(cfg.get("mask_policy", "")).lower() in {"uniform_state", "udlm"} else "masked"
    return model.to(device).eval(), kind


def ratio_se(num: np.ndarray, den: np.ndarray):
    est = num.sum() / den.sum()
    resid = num - est * den
    return float(est), float(np.sqrt((resid**2).sum()) / den.sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True, help="name=ckpt ; first model's oneshot is the paired reference")
    parser.add_argument("--split", required=True)
    parser.add_argument("--subsample", type=int, default=0)
    parser.add_argument("--subsample-seed", type=int, default=20261015)
    parser.add_argument("--methods-udlm", default="oneshot,anc:8,anc:32,anc:128,mix:32,mix:128,det:8,det:32")
    parser.add_argument("--methods-mask", default="oneshot,refine,fhs:64")
    parser.add_argument("--max-tokens", type=int, default=262144)
    parser.add_argument("--limit-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device, rank, world = setup_device(args.cpu)
    amp = amp_factory(device)
    edm = load_edm()
    legal_ids, legal_mask, _ = build_legal_tables(device)
    ds = base.PackedSplit(args.split)
    if args.subsample and args.subsample < ds.num_records:
        rng = np.random.default_rng(args.subsample_seed)
        sub = np.sort(rng.choice(ds.num_records, size=args.subsample, replace=False))
    else:
        sub = np.arange(ds.num_records)
    sub_t = torch.as_tensor(sub, dtype=torch.long)
    batches_all = base.make_batches(ds.lengths[sub_t], args.max_tokens, seed=args.seed, shuffle=False)
    batches = base.distribute_batches(batches_all, rank, world, drop_remainder=False)
    if args.limit_batches:
        batches = batches[: args.limit_batches]
    if rank == 0:
        print(json.dumps({"event": "setup", "split": args.split, "records": int(len(sub)), "tokens": int(ds.lengths[sub_t].sum()),
                          "batches_all": len(batches_all), "world": world, "max_tokens": args.max_tokens}), flush=True)

    results: Dict[str, Dict[str, dict]] = {}
    perseq: Dict[str, Dict[str, np.ndarray]] = {}
    for item in args.models:
        name, path = item.split("=", 1)
        t_load = time.time()
        model, kind = load_model(path, device)
        methods = (args.methods_udlm if kind == "udlm" else args.methods_mask).split(",")
        stats = {m: {"idx": [], "correct": [], "n": [], "nfe": 0, "sec": 0.0} for m in methods}
        gens = {m: torch.Generator(device=device) for m in methods}
        for i, m in enumerate(methods):
            gens[m].manual_seed(args.seed * 7919 + rank * 131 + i)
        if rank == 0:
            print(json.dumps({"event": "model_loaded", "model": name, "kind": kind, "methods": methods, "sec": round(time.time() - t_load, 1)}), flush=True)
        for b_i, positions in enumerate(batches):
            indices = sub[np.asarray(positions)].tolist()
            batch = edm.collate_all_mask(ds, indices, device, condition_mode="full", null_species_id=int(model.null_species_id))
            with torch.no_grad(), amp():
                aa_context = model.encode_aa(batch["aa_ids"])
            ratio_state = {}

            def predict(grid, t, _batch=batch, _ctx=aa_context):
                ratio = torch.full((grid.size(0),), float(t), device=grid.device)
                with amp():
                    return edm.logits_with_cached_aa(model, _batch["aa_ids"], grid, _batch["species"], _batch["clade"], _ctx, ratio)

            for m in methods:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.time()
                with torch.no_grad():
                    if kind == "udlm":
                        mode, _, n = m.partition(":")
                        steps = 0 if mode == "oneshot" else int(n)
                        grid, nfe = run_uniform_sampler(
                            predict, batch["aa_ids"], batch["valid"], legal_ids, legal_mask, gens[m],
                            steps=steps, mode={"det": "det", "mix": "mix"}.get(mode, "ancestral"),
                        )
                    elif m == "oneshot":
                        grid, nfe = edm.run_one_shot(model, batch, aa_context, legal_ids, legal_mask, torch.bfloat16)
                    elif m == "refine":
                        grid, nfe = edm.run_refine(model, batch, aa_context, legal_ids, legal_mask, torch.bfloat16, refine_rounds=4, remask_frac=0.05)
                    elif m.startswith("fhs:"):
                        grid, nfe = edm.run_parallel_fhs(model, batch, aa_context, legal_ids, legal_mask, torch.bfloat16, gens[m], steps=int(m.split(":")[1]), temperature=1.0)
                    else:
                        raise ValueError(m)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                valid = batch["valid"]
                correct = ((grid == batch["target"]) & valid).sum(1).cpu().numpy()
                stats[m]["idx"].append(np.asarray(indices))
                stats[m]["correct"].append(correct)
                stats[m]["n"].append(valid.sum(1).cpu().numpy())
                stats[m]["nfe"] = nfe
                stats[m]["sec"] += time.time() - t0
            if rank == 0 and (b_i % 10 == 0 or b_i == len(batches) - 1):
                line = {m: round(float(np.concatenate(stats[m]["correct"]).sum() / np.concatenate(stats[m]["n"]).sum()), 4) for m in methods}
                print(json.dumps({"event": "progress", "model": name, "batch": b_i + 1, "of": len(batches), "rank0_running_acc": line}), flush=True)
        results[name] = {"kind": kind, "ckpt": path, "methods": {}}
        for m in methods:
            local = {k: np.concatenate(stats[m][k]) if stats[m][k] else np.zeros(0, dtype=np.int64) for k in ("idx", "correct", "n")}
            if world > 1:
                gathered: List[dict] = [None] * world
                dist.all_gather_object(gathered, {k: v.tolist() for k, v in local.items()})
                merged = {k: np.concatenate([np.asarray(g[k]) for g in gathered]) for k in ("idx", "correct", "n")}
            else:
                merged = local
            order = np.argsort(merged["idx"])
            perseq.setdefault(name, {})[m] = np.stack([merged["idx"][order], merged["correct"][order], merged["n"][order]])
            acc, se = ratio_se(merged["correct"].astype(np.float64), merged["n"].astype(np.float64))
            results[name]["methods"][m] = {"acc": acc, "se": se, "codons": int(merged["n"].sum()), "sequences": int(len(merged["idx"])),
                                           "nfe": int(stats[m]["nfe"]), "rank0_seconds": round(stats[m]["sec"], 1)}
        if rank == 0:
            print(json.dumps({"event": "model_done", "model": name, "methods": results[name]["methods"]}), flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if rank == 0:
        ref_name = args.models[0].split("=")[0]
        ref = perseq[ref_name]["oneshot"]
        for name, res in results.items():
            for m, row in res["methods"].items():
                cur = perseq[name][m]
                if np.array_equal(cur[0], ref[0]):
                    diff, dse = ratio_se((cur[1] - ref[1]).astype(np.float64), cur[2].astype(np.float64))
                    row["paired_diff_vs_ref_oneshot"] = diff
                    row["paired_diff_se"] = dse
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"split": args.split, "subsample": args.subsample, "ref": f"{ref_name}/oneshot", "results": results}, open(args.out, "w"), indent=2)
        np.savez_compressed(args.out.replace(".json", "_perseq.npz"), **{f"{n}__{m}": a for n, d in perseq.items() for m, a in d.items()})
        lines = ["| model | method | NFE | codon acc | ±1.96·SE | Δ vs ref one-shot (paired) |", "|---|---|---|---|---|---|"]
        for name, res in results.items():
            for m, r in res["methods"].items():
                d = r.get("paired_diff_vs_ref_oneshot")
                ds_ = f"{d * 100:+.2f} ± {1.96 * r['paired_diff_se'] * 100:.2f} pt" if d is not None else "-"
                lines.append(f"| {name} | {m} | {r['nfe']} | {r['acc']:.4f} | {1.96 * r['se']:.4f} | {ds_} |")
        text = "\n".join(lines)
        print(text, flush=True)
        Path(args.out.replace(".json", ".md")).write_text(text + "\n")
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
