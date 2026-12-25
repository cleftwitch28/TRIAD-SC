"""Rule V16 (DRL with the no-cut rule over B6): checkpoint selection, then ONE confirmation run on fresh scenarios.
python confirm16.py select    guard on the 240 selection scenarios (both trainings), sizes of the fixed-cut control
python confirm16.py confirm   refuses to start if a frozen file changed or a result exists"""
import sys, os, json, time, hashlib
import numpy as np, torch
import happo15m as H, eval15 as E
from simlib import *
torch.set_num_threads(1)
PIPES = E.PIPES; OUT = HERE + "/results16"; os.makedirs(OUT, exist_ok=True)
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
SIZES = (0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
# Favorita: positions of the frozen permutations that no scenario of any version used: TEST 1800-2062, VAL 900-999, VAL 1900-1940
FREE = (("TEST", 1800, 2063), ("VAL", 900, 1000), ("VAL", 1900, 1941)); REPEAT = {1: 2, 2: 4, 3: 6}   # disruption draws per series set
def fresh(T):
    """Bank and cluster label of every scenario. M5: seeds 55000-55999, one cluster each. Favorita: every unused series set once per draw."""
    if T.p.fm is None: return Bank(T, range(55000, 56000)), np.arange(1000)
    q = int(T.ret.sum()); sets = [(p, a) for p, lo, hi in FREE for a in range(lo, hi - q + 1, q)]
    for i, z in enumerate(sets): FM_NEW[900_000 + i] = z
    ds = [900_000 + i for r in range(REPEAT[q]) for i in range(len(sets))]
    return Bank(T, range(55000, 55000 + len(ds)), demand_seeds=ds), np.array([d - 900_000 for d in ds])
def cboot(D, cl, B=10000, seed=0):
    """Two level bootstrap: training seeds, then clusters of scenarios that share a demand path. D: (seeds, scenarios)."""
    D = np.atleast_2d(np.asarray(D, float)); ok = np.isfinite(D).all(0); D, cl = D[:, ok], cl[ok]; u, inv = np.unique(cl, return_inverse=True)
    num = np.stack([np.bincount(inv, d, len(u)) for d in D]); den = np.bincount(inv, minlength=len(u)).astype(float); rng = np.random.default_rng(seed); m = np.empty(B)
    for b in range(B): s, c = rng.integers(0, len(D), len(D)), rng.integers(0, len(u), len(u)); m[b] = num[s][:, c].sum(1).mean() / den[c].sum()
    return dict(mean=float(D.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)), up95=float(np.percentile(m, 95)), n=int(D.shape[1]), clusters=len(u))
def m3(bank, c, y, ya): rl, rc = metrics(bank, np.arange(len(bank.seeds)), y, ya); return dict(cost=c, res_loss=rl, rec_elig=rc)
def static(bank, q, ya=None): s = Sim(bank, np.arange(len(bank.seeds)), **q); c = s.run(); y = s.y.copy(); return m3(bank, c, y, y if ya is None else ya), y
def cut(run, bank, d, ya):
    n = len(bank.seeds); T = bank.T; sc = np.arange(n); s = Sim(bank, sc, **run.b6); cost = np.zeros((n, T.n)); tot = np.zeros(n)
    for t in range(W):
        z = np.full((n, T.n), -float(d)); z[H.stressed(bank, sc, s.y, t)] = 0; s.step(t, z, None, cost)
        if t >= WARM: tot += cost.sum(1)
    return m3(bank, tot / (W - WARM), s.y.copy(), ya)
def drl(run, bank, sd, m, ya): H.MASK = bool(m); o = run.play(bank, np.arange(len(bank.seeds)), H.load_actors(sd), False); return m3(bank, o["cost"], o["y"], ya)
def setup(name): T = Topo(name); return T, H.Runner(T, H.WM(name), E.rule_of(name))
ckpts = lambda name, s, m: torch.load(f"{HERE}/drl/drl_{name}_s{s}_m{m}.pt", weights_only=False)["ckpts"]
def select():
    f = OUT + "/chosen16.json"; out = json.load(open(f)) if os.path.exists(f) else {}
    for name in sys.argv[2:] or PIPES:
        T, run = setup(name); bank = Bank(T, list(range(280, 320)) + list(range(60000, 60200))); _, ya = static(bank, run.b2); mean = lambda x: {k: float(np.nanmean(v)) for k, v in x.items()}; b6 = mean(static(bank, run.b6, ya)[0])
        g = lambda c: min([x for x in c + [(0, b6)] if x[1]["rec_elig"] <= b6["rec_elig"] + 0.25 + 1e-9], key=lambda x: x[1]["cost"])[0]
        o = dict(cut=g([(d, mean(cut(run, bank, d, ya))) for d in SIZES]))
        for m in (1, 0): o[f"m{m}"] = [g([(i, mean(drl(run, bank, a, m, ya))) for i, a in ckpts(name, s, m)]) if os.path.exists(f"{HERE}/drl/drl_{name}_s{s}_m{m}.pt") else None for s in range(5)]
        out[name] = o; print(name, o, flush=True); json.dump(out, open(f, "w"), indent=1)
def run_bank(name, bank, ch):
    T, run = setup(name); b2, ya = static(bank, run.b2); R = dict(B2=[b2], B6=[static(bank, run.b6, ya)[0]]); R["cut"] = [cut(run, bank, ch["cut"], ya)] if ch["cut"] else R["B6"]
    for m in (1, 0):
        if None not in ch[f"m{m}"]: R[f"m{m}"] = [drl(run, bank, dict(ckpts(name, s, m))[i], m, ya) if i else R["B6"][0] for s, i in enumerate(ch[f"m{m}"])]
    return R
def report(name, R, cl):
    M = ("cost", "res_loss", "rec_elig"); J = dict(means={k: {q: float(np.mean([np.nanmean(x[q]) for x in v])) for q in M} for k, v in R.items()}); mg = 0.01 * R["B2"][0]["cost"].mean()
    def cmp(a, b): A, Z = R[a], R[b]; Z = Z if len(Z) == len(A) else Z * len(A); return {q: cboot([x[q] - z[q] for x, z in zip(A, Z)], cl) for q in M}
    for a, b in (("B6", "B2"), ("m1", "B6"), ("m1", "B2"), ("m1", "cut"), ("m1", "m0"), ("m0", "B6"), ("cut", "B6")):
        if a in R and b in R: J[f"{a}-{b}"] = cmp(a, b)
    d = J["m1-B6"]; J["H4"] = [bool(d["cost"]["hi"] < 0), bool(d["rec_elig"]["up95"] < 0.5)]; sp = []
    for x in R["m1"]: v = {q: cboot(x[q] - R["B2"][0][q], cl) for q in M}; sp.append(bool(v["cost"]["up95"] < mg and v["res_loss"]["hi"] < 0 and v["rec_elig"]["hi"] < 0))
    J["seeds_pass"] = sp; c6 = R["B6"][0]["cost"].mean(); f = lambda z, k=1.0: f"{k*z['mean']:+.2f} [{k*z['lo']:+.2f},{k*z['hi']:+.2f}]"
    print(f"\n{name}: n={d['cost']['n']} clusters={d['cost']['clusters']} H4 {'SHOWN' if all(J['H4']) else 'not shown'}; seeds passing H1-H3 vs B2 {sum(sp)}/5")
    for k in J:
        if "-" in k: z = J[k]; print(f"   {k:6s} cost% {f(z['cost'], 100/c6)} | rec {f(z['rec_elig'])} up95 {z['rec_elig']['up95']:+.2f} | res {f(z['res_loss'])}", flush=True)
    return J
def dev():
    ch = json.load(open(OUT + "/chosen16.json"))
    for name in sys.argv[2:] or PIPES:
        T = Topo(name); n = 200 if T.p.fm is not None else 1000; J = report(name, run_bank(name, Bank(T, range(40000, 40000 + n)), ch[name]), np.arange(n)); json.dump(J, open(f"{OUT}/dev_{name}.json", "w"), indent=1)
def confirm():
    for f, h in json.load(open(HERE + "/freeze_v16.json")).items(): assert sha(f"{HERE}/{f}") == h, f"{f} changed after the freeze"
    F = OUT + "/confirm_v16.json"; assert not os.path.exists(F), "the confirmation has already been run"; ch = json.load(open(OUT + "/chosen16.json")); J = {}
    for name in PIPES:
        T = Topo(name); bank, cl = fresh(T); R = run_bank(name, bank, ch[name]); J[name] = report(name, R, cl); np.savez_compressed(f"{OUT}/confirm_{name}.npz", cluster=cl, **{f"{k}_{i}__{q}": v for k, x in R.items() for i, y in enumerate(x) for q, v in y.items()})
    k = sum(all(J[p]["H4"]) for p in J); print(f"\nHEADLINE: DRL with the rule cheaper than B6 within the recovery limit on {k} of 6 pipelines"); json.dump(J, open(F, "w"), indent=1)
if __name__ == "__main__": dict(select=select, dev=dev, confirm=confirm)[sys.argv[1]]()
