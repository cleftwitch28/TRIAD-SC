"""Version 15 evaluation: development check, one confirmation run, withheld and stress conditions, historical replays."""
import sys, json, time, hashlib
from simlib import *
from rules import boot
PIPES = ("serial_m5", "serial_fm", "grid_m5", "grid_fm", "willems_m5", "willems_fm")
fm_rows("TEST", 54000, 500, 300)                         # confirmation: series 300 to 1799 of the test partition, never assigned before
fm_rows("VAL", 76000, 200, 300)                          # withheld mechanism: 300 to 899 of the validation partition
for i in range(5): fm_rows("VAL", 77000 + 1000 * i, 40, 1300 + 120 * i)     # stress: 1300 to 1899
STRESS = (("rate2", 77000), ("sev15", 78000), ("sev2", 79000), ("compound", 80000), ("lead2", 81000))
def hboot(D, seed=0, B=10000):
    D = np.asarray(D, float); D = D[:, np.isfinite(D).all(0)]; rng = np.random.default_rng(seed); ns, nc = D.shape; m = np.empty(B)
    for b in range(B): m[b] = D[rng.integers(0, ns, ns)].mean(0)[rng.integers(0, nc, nc)].mean()
    return dict(mean=float(D.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)), up95=float(np.percentile(m, 95)), n=nc, seeds=ns)
def rule_of(name): return json.load(open(HERE + "/rules_v15.json"))[name]
def policies(T, r):
    nd = {"ret": T.ret, "all": np.ones(T.n, np.int32)}; b5 = dict(S=r["B2"], aw=r["B5"]["aw"], wm=nd[r["B5"]["nodes"]])
    return dict(B2=dict(S=r["B2"]), B0=dict(S=[r["B0"]] * T.n), B5=b5, B6=dict(b5, ca=r["B6"]["ac"], ck=r["B6"]["k"], cm=nd[r["B6"]["nodes"]]))
def static(T, bank, r):
    P = policies(T, r); e = evaluate(bank, list(P.values())); return {k: {m: e[m][i] for m in e} for i, k in enumerate(P)}
def verdict(a, b, margin):
    d = {m: boot(a[m] - b[m]) for m in ("cost", "res_loss", "rec_elig")}; ok = (d["cost"]["up95"] < margin, d["res_loss"]["hi"] < 0, d["rec_elig"]["hi"] < 0); return d, ok
def dev(name):
    T = Topo(name); r = rule_of(name); n = 200 if T.p.fm is not None else 1000; b = Bank(T, range(40000, 40000 + n)); e = static(T, b, r); mg = 0.01 * e["B2"]["cost"].mean(); d, ok = verdict(e["B6"], e["B2"], mg); return n, e, d, ok, mg
if __name__ == "__main__" and sys.argv[1:2] == ["dev"]:
    for name in PIPES:
        n, e, d, ok, mg = dev(name); f = lambda z: f"{z['mean']:+.3f} [{z['lo']:+.3f}, {z['hi']:+.3f}]"
        print(f"{name} dev n={n}: " + "; ".join(f"{k} {e[k]['cost'].mean():.2f}/{e[k]['res_loss'].mean():.2f}/{np.nanmean(e[k]['rec_elig']):.2f}/{e[k]['fill'].mean():.3f}" for k in e) + f"\n   B6-B2 cost {f(d['cost'])} up95 {d['cost']['up95']:+.3f} (margin {mg:.3f}); res_loss {f(d['res_loss'])}; rec {f(d['rec_elig'])} -> {'GO' if all(ok) else 'NO-GO'}", flush=True)
