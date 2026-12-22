"""The batched simulator against the package simulator: weekly cost, backlog paths, features, warnings, metrics."""
import numpy as np, json, time, os
from simlib import *
from triad import resilience as RZ
os.chdir(SRC); import evaluate_v12 as EV
for name in ("serial_m5", "serial_fm", "grid_m5", "grid_fm", "willems_m5", "willems_fm"):
    T = Topo(name); B2 = {"serial_m5":[60,55,50],"serial_fm":[60,55,50],"grid_m5":[60,55,50,52,48,45],"grid_fm":[60,55,50,52,48,45],"willems_m5":[47,10,13,33,22,57,30,90],"willems_fm":[47,10,13,33,22,57,30,90]}[name]; worst=[0]*5
    for cond, s0 in (("train", 60000), ("heldout", 70000), ("compound", 74000), ("lead2", 75000)):
        seeds = list(range(s0, s0 + 12)); b = Bank(T, seeds, cond); sim = Sim(b, np.arange(12), B2); c, X = sim.run(X=True); rl, rc = metrics(b, np.arange(12), sim.y, sim.y)
        for j, s in enumerate(seeds):
            sc = EV.make_sched(T.p, C, cond, s, {}); x, _, recs = T.p.rollout(s, B2, sched=sc, policy=VC.static_policy(T.p, B2)); y = np.array([T.p.retail_backlog(r) for r in recs])
            m = RZ.metrics(recs, sc, T.p); re = RZ.rec_elig_anchored(recs, recs, sc, T.p)
            worst = [max(worst[0], abs(c[j] - np.mean([r["Total_Cost"] for r in recs[100:]]))), max(worst[1], np.abs(sim.y[j] - y).max()), max(worst[2], np.abs(X[j] - x).max()), max(worst[3], abs(rl[j] - m["res_loss"])), max(worst[4], 0 if np.isnan(re) and np.isnan(rc[j]) else abs(rc[j] - re))]
    print(name, "max abs diff cost / backlog / features / res_loss / rec_elig:", [f"{v:.2e}" for v in worst], flush=True)
