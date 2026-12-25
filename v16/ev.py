"""Development comparison (NOT a confirmation): B6, fixed cuts, DRL without (m0) and with (m1) the no-cut rule.
Checkpoint / cut size chosen on the 240 selection scenarios with the paper's guard, scored on development scenarios 40000-40999."""
import sys, json, os
import numpy as np, torch
import happo15m as H, eval15 as E
from simlib import *
name = sys.argv[1]; torch.set_num_threads(1)
T = Topo(name); r = E.rule_of(name); wm = H.WM(name); run = H.Runner(T, wm, r)
sel = Bank(T, list(range(280, 320)) + list(range(60000, 60200))); dev = Bank(T, range(40000, 40200 if T.p.fm is not None else 41000))
def m3(bank, c, y, ya): rl, rc = metrics(bank, np.arange(len(bank.seeds)), y, ya); return dict(cost=c, res_loss=rl, rec_elig=rc)
def static(bank, q, ya=None): s = Sim(bank, np.arange(len(bank.seeds)), **q); c = s.run(); y = s.y.copy(); return m3(bank, c, y, y if ya is None else ya), y
def cut(bank, d, calm, ya):
    """B6 plus a constant cut of d units at every node; calm: only in weeks that are not stressed. No learning."""
    n = len(bank.seeds); sc = np.arange(n); s = Sim(bank, sc, **run.b6); cost = np.zeros((n, T.n)); tot = np.zeros(n)
    for t in range(W):
        z = np.full((n, T.n), -float(d))
        if calm: z[H.stressed(bank, sc, s.y, t)] = 0
        s.step(t, z, None, cost)
        if t >= WARM: tot += cost.sum(1)
    return m3(bank, tot / (W - WARM), s.y.copy(), ya)
def drl(bank, sd, mask, ya): H.MASK = bool(mask); o = run.play(bank, np.arange(len(bank.seeds)), H.load_actors(sd), False); return m3(bank, o["cost"], o["y"], ya)
R = {}; Ys, Yd = static(sel, run.b2)[1], None
b2, Yd = static(dev, run.b2); R["B2"] = b2; b6, _ = static(dev, run.b6, Yd); R["B6"] = b6; s6, _ = static(sel, run.b6, Ys)
mean = lambda x: {k: float(np.nanmean(v)) for k, v in x.items()}; s6 = mean(s6); LIM = s6["rec_elig"] + 0.25
def guard(c): ok = [x for x in c + [(0, s6)] if x[1]["rec_elig"] <= LIM + 1e-9]; return min(ok, key=lambda x: x[1]["cost"])[0]
for calm in (0, 1):
    grid = [(d, mean(cut(sel, d, calm, Ys))) for d in (0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)]; d = guard(grid); k = "cut_calm" if calm else "cut_always"
    R[k] = cut(dev, d, calm, Yd) if d else R["B6"]; print(k, "chosen size", d, flush=True)
DR = {}
for m in (0, 1):
    DR[m] = []
    for s in range(5):
        f = f"drl/drl_{name}_s{s}_m{m}.pt"
        if not os.path.exists(f): continue
        ck = torch.load(f, weights_only=False)["ckpts"]; it = guard([(i, mean(drl(sel, a, m, Ys))) for i, a in ck])
        DR[m].append((it, drl(dev, dict(ck)[it], m, Yd) if it else R["B6"]))
    print("DRL m", m, "checkpoints", [x[0] for x in DR[m]], flush=True)
f = lambda z: f"{z['mean']:+.3f} [{z['lo']:+.3f},{z['hi']:+.3f}] up95 {z['up95']:+.3f}"
C6 = R["B6"]["cost"].mean(); print(name, "B6 means", mean(R["B6"]))
def show(k, ds):
    o = {q: E.hboot([x[q] - R["B6"][q] for x in ds]) for q in ("cost", "res_loss", "rec_elig")}
    print(f"{k:10s} vs B6: cost% {100*o['cost']['mean']/C6:+.2f} [{100*o['cost']['lo']/C6:+.2f},{100*o['cost']['hi']/C6:+.2f}] | rec {f(o['rec_elig'])} | res {f(o['res_loss'])} | H4 {o['cost']['hi'] < 0 and o['rec_elig']['up95'] < .5}")
    mg = 0.01 * R["B2"]["cost"].mean(); print("     seeds passing H1-H3 vs B2:", [all(E.verdict(x, R["B2"], mg)[1]) for x in ds], "| per seed cost% / rec / res:", [tuple(round(float(v), 2) for v in (100 * (x["cost"] - R["B6"]["cost"]).mean() / C6, np.nanmean(x["rec_elig"] - R["B6"]["rec_elig"]), (x["res_loss"] - R["B6"]["res_loss"]).mean())) for x in ds], flush=True)
show("cut_always", [R["cut_always"]]); show("cut_calm", [R["cut_calm"]])
for m in (0, 1):
    if DR[m]: show(f"DRL m{m}", [x[1] for x in DR[m]])
if DR[1]:
    for ref, rr in (("cut_calm", [R["cut_calm"]] * 5), ("DRL m0", [x[1] for x in DR[0]])):
        n = min(len(rr), len(DR[1])); print("DRL m1 minus", ref, {q: f(E.hboot([DR[1][i][1][q] - rr[i][q] for i in range(n)])) for q in ("cost", "res_loss", "rec_elig")})
np.savez_compressed(f"dev_{name}.npz", **{f"{k}__{q}": v for k, x in R.items() for q, v in x.items()}, **{f"m{m}s{i}__{q}": v for m in DR for i, x in enumerate(DR[m]) for q, v in x[1].items()})
