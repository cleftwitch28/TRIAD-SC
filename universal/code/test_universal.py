"""Sealed test of the universal model on company networks it has never seen (rule: UNIVERSAL_rule.md).

    python -m triad_app.drl.universal.test_universal --universal universal_v1 --out universal_test

For each of 30 new random networks (generator seeds 90000+i, never used in pretraining, whose pool used
10000..10299), the app's own steps are run as for a real company: prepare (B2 tuned per node, B5/B6 rule chosen),
then adapt = zero-shot universal policy + the guard on seeds 42000-42011. The policy the guard deploys (the
universal residual, or B6 if the guard keeps B6) is then scored with B2 and B6 on 20 fresh test seeds
46000-46019 of 300 weeks. Per network: mean weekly cost and mean recovery weeks (paper Eq. 6, anchored on B2).

Primary tests (cluster bootstrap over networks, 10,000 resamples, seed 2026), deployed policy against B2:
  H1  one-sided 95% upper bound of the mean cost difference < +1% of B2
  H2  95% interval of the mean recovery difference (weeks) entirely below zero
The claim holds if both hold. Against B6, the share of networks on which the DRL was deployed and the time to
adapt are reported without a verdict. Run once; a fail is reported as a fail.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
import zipfile
from pathlib import Path

import numpy as np

N_TEST = int(os.environ.get("TRIAD_UT_NETS", 30))
NET_SEED0 = 90_000
GUARD_SEEDS = tuple(range(42000, 42012))
TEST_SEEDS = tuple(range(46000, 46000 + int(os.environ.get("TRIAD_UT_SEEDS", 20))))
WEEKS = 300
B, BOOT_SEED, H1_MARGIN = 10_000, 2026, 1.0


def _one(args):
    i, udir, out = args
    import torch
    torch.set_num_threads(1)
    from triad_app.drl.universal import features as FT, generator as GEN, policy as UP
    u = FT.load_uvae(Path(udir) / "uvae.pt")
    t0 = time.time()
    netw = GEN.prepare(GEN.random_company(np.random.default_rng(NET_SEED0 + i), 900 + i), quick=True)
    t_prep = time.time() - t0
    res = UP.adapt(netw, u, Path(udir) / "actors_best.pt", Path(out) / f"net_{i:02d}", finetune_seconds=0,
                   guard_seeds=GUARD_SEEDS, weeks=WEEKS, log=lambda *_: None)
    t_adapt = time.time() - t0
    actors = UP.load_actors(Path(udir) / "actors_best.pt")
    b2 = UP.score(netw, "B2", TEST_SEEDS, WEEKS)
    b6 = UP.score(netw, "B6", TEST_SEEDS, WEEKS)
    zs = UP.score(netw, "U", TEST_SEEDS, WEEKS, u, actors)
    dep = zs if res["use_drl"] else b6
    row = {"net": i, "nodes": int(netw.topo.n), "use_drl": bool(res["use_drl"]),
           "b2": {"cost": b2[0], "rec": b2[1]}, "b6": {"cost": b6[0], "rec": b6[1]},
           "zero_shot": {"cost": zs[0], "rec": zs[1]}, "deployed": {"cost": dep[0], "rec": dep[1]},
           "minutes_prepare": t_prep / 60, "minutes_to_deploy": t_adapt / 60, "guard": res["table"]}
    print(f"net {i:02d} ({row['nodes']} nodes): {'DRL' if row['use_drl'] else 'B6 '} | cost vs B2 "
          f"{(dep[0] - b2[0]) / b2[0] * 100:+.2f}% | recovery vs B2 {dep[1] - b2[1]:+.2f} wk | "
          f"{t_adapt / 60:.1f} min", flush=True)
    return row


def boot(x, rng):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    return x[idx].mean(1)


def summarise(rows):
    rng = np.random.default_rng(BOOT_SEED)
    d_cost = [(r["deployed"]["cost"] - r["b2"]["cost"]) / r["b2"]["cost"] * 100 for r in rows]
    d_rec = [r["deployed"]["rec"] - r["b2"]["rec"] for r in rows]
    bc, br = boot(d_cost, rng), boot(d_rec, rng)
    h1_ub = float(np.percentile(bc, 95))
    h2_lo, h2_hi = (float(v) for v in np.percentile(br, [2.5, 97.5]))
    v6c = [(r["deployed"]["cost"] - r["b6"]["cost"]) / r["b6"]["cost"] * 100 for r in rows]
    v6r = [r["deployed"]["rec"] - r["b6"]["rec"] for r in rows]
    bc6, br6 = boot(v6c, rng), boot(v6r, rng)
    s = {"networks": len(rows), "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]], "weeks": WEEKS,
         "H1": {"mean_cost_diff_pct_vs_B2": float(np.mean(d_cost)), "upper95": h1_ub, "margin": H1_MARGIN,
                "pass": h1_ub < H1_MARGIN},
         "H2": {"mean_rec_diff_weeks_vs_B2": float(np.mean(d_rec)), "ci95": [h2_lo, h2_hi], "pass": h2_hi < 0},
         "descriptive": {
             "drl_deployed_share": float(np.mean([r["use_drl"] for r in rows])),
             "vs_B6_cost_pct": [float(np.mean(v6c))] + [float(v) for v in np.percentile(bc6, [2.5, 97.5])],
             "vs_B6_rec_weeks": [float(np.mean(v6r))] + [float(v) for v in np.percentile(br6, [2.5, 97.5])],
             "zero_shot_vs_B2_cost_pct": float(np.mean([(r["zero_shot"]["cost"] - r["b2"]["cost"]) / r["b2"]["cost"] * 100 for r in rows])),
             "zero_shot_vs_B2_rec_weeks": float(np.mean([r["zero_shot"]["rec"] - r["b2"]["rec"] for r in rows])),
             "minutes_to_deploy_median": float(np.median([r["minutes_to_deploy"] for r in rows])),
             "minutes_to_deploy_max": float(np.max([r["minutes_to_deploy"] for r in rows])),
             "nodes_range": [min(r["nodes"] for r in rows), max(r["nodes"] for r in rows)]}}
    s["claim_holds"] = s["H1"]["pass"] and s["H2"]["pass"]
    return s


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universal", required=True, help="folder or zip with actors_best.pt, uvae.pt, MODEL_CARD.json")
    ap.add_argument("--out", default="universal_test")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    udir = Path(a.universal)
    if udir.suffix == ".zip":
        zipfile.ZipFile(udir).extractall(out / "universal"); udir = out / "universal"
    for f in ("actors_best.pt", "uvae.pt"):
        assert (udir / f).exists(), f"missing {f} in {udir}"
    here = Path(__file__)
    stamp = {"test_code_sha256": sha(here), "actors_sha256": sha(udir / "actors_best.pt"),
             "uvae_sha256": sha(udir / "uvae.pt"), "start": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(json.dumps(stamp), flush=True)
    t = time.time()
    with mp.get_context("spawn").Pool(a.workers) as p:
        rows = p.map(_one, [(i, str(udir), str(out)) for i in range(N_TEST)], chunksize=1)
    s = summarise(rows)
    s.update(stamp); s["hours"] = (time.time() - t) / 3600
    (out / "universal_test_rows.json").write_text(json.dumps(rows, indent=1))
    (out / "universal_test_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: s[k] for k in ("H1", "H2", "claim_holds", "descriptive")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
