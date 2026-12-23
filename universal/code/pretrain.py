"""One-time pretraining of the universal model (run on a free Kaggle CPU notebook; resumable).

    python -m triad_app.drl.universal.pretrain --out universal_v1 --hours 11

Stages (each skipped if its output already exists, so a second session continues):
  1. pool.pkl     300 generated networks (270 training, 30 validation), each prepared like a real company
  2. uvae.pt      the universal VAE on scaled windows of the training networks (B2 runs, paper disruptions)
  3. seed_<k>/    role-shared HAPPO, 3 seeds side by side; every VAL_EVERY iterations the actors are scored
                  deterministically on the validation networks against B6 (cost and recovery weeks)
  4. actors_best.pt  the validation checkpoint chosen by the guard's rule (cost within 0.5 % of B2, recovery no
                  worse than B6, then lowest recovery, then cost), over all seeds; MODEL_CARD.json describes it
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch

N_POOL, N_VAL = int(os.environ.get("TRIAD_U_POOL", 300)), int(os.environ.get("TRIAD_U_VAL", 30))
CHUNK = float(os.environ.get("TRIAD_U_CHUNK", 375))
VAL_EVERY = 150
VAL_SEEDS = (43000, 43001)


def _make(i):
    from triad_app.drl.universal import generator as GEN
    rng = np.random.default_rng(10_000 + i)
    return GEN.prepare(GEN.random_company(rng, i), quick=True)


def stage_pool(out, workers):
    f = out / "pool.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    t = time.time()
    with mp.get_context("spawn").Pool(workers) as p:
        pool = p.map(_make, range(N_POOL), chunksize=4)
    f.write_bytes(pickle.dumps(pool))
    print(f"pool: {len(pool)} networks in {time.time() - t:.0f}s; sizes {np.bincount([n.topo.n for n in pool])}", flush=True)
    return pool


def _win(args):
    from triad_app.drl.universal import features as FT
    nw, seeds = args
    X, c = FT.windows(nw, seeds, 260)
    keep = np.random.default_rng(len(X)).random(len(X)) < 0.35
    return X[keep], c[keep]


def stage_vae(out, pool, workers):
    from triad_app.drl.universal import features as FT
    f = out / "uvae.pt"
    if f.exists():
        return FT.load_uvae(f)
    t = time.time()
    with mp.get_context("spawn").Pool(workers) as p:
        parts = p.map(_win, [(nw, range(3)) for nw in pool[:N_POOL - N_VAL]], chunksize=4)
    X = np.concatenate([a for a, _ in parts]); c = np.concatenate([b for _, b in parts])
    print(f"VAE windows: {len(X):,} ({c.mean():.0%} clean) in {time.time() - t:.0f}s", flush=True)
    torch.set_num_threads(workers)
    u = FT.fit_uvae(X, c, epochs=30, log=lambda s: print(s, flush=True))
    FT.save_uvae(u, f)
    return u


def validate(actors, val, u):
    from triad_app.drl.universal import policy as UP
    rows = []
    for nw in val:
        b2 = UP.score(nw, "B2", VAL_SEEDS); b6 = UP.score(nw, "B6", VAL_SEEDS)
        p = UP.score(nw, "U", VAL_SEEDS, 300, u, actors)
        rows.append({"n": nw.topo.n, "b2c": b2[0], "b6c": b6[0], "b6r": b6[1], "c": p[0], "r": p[1]})
    feas = np.mean([r["c"] <= 1.005 * r["b2c"] and r["r"] <= r["b6r"] + 1e-9 for r in rows])
    return {"feasible_share": float(feas), "rec_vs_b6": float(np.mean([r["r"] - r["b6r"] for r in rows])),
            "cost_vs_b6_pct": float(np.mean([(r["c"] - r["b6c"]) / r["b6c"] * 100 for r in rows])), "rows": rows}


def train_seed(k, out, hours, n_envs):
    torch.set_num_threads(1)
    from triad_app.drl.universal import features as FT, trainer as TR
    pool = pickle.loads((out / "pool.pkl").read_bytes())
    u = FT.load_uvae(out / "uvae.pt")
    train, val = pool[:N_POOL - N_VAL], pool[N_POOL - N_VAL:]
    d = out / f"seed_{k}"; d.mkdir(exist_ok=True)
    tr = TR.Trainer(train, u, n_envs=n_envs, weeks=300, seed=k)
    if (d / "state.pt").exists():
        tr.load(torch.load(d / "state.pt", weights_only=False))
        print(f"seed {k}: resumed at iteration {tr.it}", flush=True)
    logf = open(d / "train_log.jsonl", "a")
    deadline = time.time() + hours * 3600
    while time.time() < deadline:
        tr.run(d, min(CHUNK, deadline - time.time()), ckpt_every=10 ** 9,
               log=lambda s: logf.write(s + "\n") or logf.flush())
        if tr.it:
            tr.actors.eval()
            v = validate(tr.actors, val, u)
            tr.actors.train()
            torch.save(tr.actors.state_dict(), d / f"actors_it{tr.it:06d}.pt")
            rec = {"it": tr.it, "lambda": tr.lam, **{k2: v[k2] for k2 in ("feasible_share", "rec_vs_b6", "cost_vs_b6_pct")}}
            with open(d / "val_log.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"seed {k} it {tr.it}: feasible {v['feasible_share']:.2f}, recovery vs B6 {v['rec_vs_b6']:+.3f} wk, "
                  f"cost vs B6 {v['cost_vs_b6_pct']:+.2f}%", flush=True)


def pick_best(out):
    best = None
    for f in sorted(out.glob("seed_*/val_log.jsonl")):
        for line in open(f):
            r = json.loads(line)
            key = (-r["feasible_share"], r["rec_vs_b6"], r["cost_vs_b6_pct"])
            if best is None or key < best[0]:
                best = (key, f.parent / f"actors_it{r['it']:06d}.pt", r)
    if best is None:
        return None
    import shutil
    shutil.copy(best[1], out / "actors_best.pt")
    card = {"model": "TRIAD-SC universal role-shared HAPPO v1", "checkpoint": str(best[1].relative_to(out)),
            "validation": best[2], "pool": {"networks": N_POOL, "validation": N_VAL}, "val_seeds": VAL_SEEDS,
            "obs_dim": 58, "action": "delta in [-4,4] x throughput/10 over B6", "time": time.strftime("%Y-%m-%d %H:%M")}
    (out / "MODEL_CARD.json").write_text(json.dumps(card, indent=1))
    print("best:", json.dumps(card["validation"]), flush=True)
    return card


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="universal_v1")
    ap.add_argument("--hours", type=float, default=11.0)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4)))
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--pool", type=int, default=N_POOL)
    ap.add_argument("--val", type=int, default=N_VAL)
    ap.add_argument("--chunk", type=float, default=VAL_EVERY * 2.5, help="seconds of training between validations")
    a = ap.parse_args()
    globals().update(N_POOL=a.pool, N_VAL=a.val, CHUNK=a.chunk)
    os.environ.update(TRIAD_U_POOL=str(a.pool), TRIAD_U_VAL=str(a.val), TRIAD_U_CHUNK=str(a.chunk))
    out = Path(a.out); out.mkdir(exist_ok=True)
    t0 = time.time()
    pool = stage_pool(out, a.workers)
    stage_vae(out, pool, a.workers)
    left = a.hours - (time.time() - t0) / 3600 - min(0.4, 0.1 * a.hours)   # time for the final choice and save
    seeds = [int(s) for s in a.seeds.split(",")]
    procs = [mp.get_context("spawn").Process(target=train_seed, args=(k, out, left, a.envs)) for k in seeds]
    for p in procs: p.start()
    for p in procs: p.join()
    pick_best(out)


if __name__ == "__main__":
    main()
