"""Ablation of the VAE world model on validation seeds 320-399 (descriptive).
Final design: 11 features, 12 weeks, latent 16, beta 1 with a 10-epoch ramp, log1p + standardise, clean windows only.
One element is changed at a time; every variant is trained with the same seeds, epochs, batch size and step size as
triad.core.train. Usage: python wm_ablation.py <pipeline> <n_seeds>. Writes wm_ablation_<pipeline>.json."""
import sys, json, time, os
SRC = os.environ.get("TRIAD_SRC", "v12_src")          # unpacked kaggle/v14/v12_src.zip (holds triad/ and assets/)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.chdir(SRC); sys.path.insert(0, SRC)
import numpy as np, torch
from triad import core as C
from triad.pipeline import Pipeline, chain_auc
torch.set_num_threads(2)
name, NS = sys.argv[1], int(sys.argv[2])
pipe = Pipeline(name); S = json.load(open(f"assets/{name}/S.json"))["S"]
t0 = time.time()
fit = pipe.build_split(C.FIT_SEEDS, C.TRAIN_MECHANISMS, S)
val = pipe.build_split(C.VAL_SEEDS, C.TRAIN_MECHANISMS, S)
vtd = pipe.build_split(C.VAL_SEEDS, C.HELD_OUT, S)
print("splits", fit["X"].shape, round(time.time() - t0, 1), "s", flush=True)
F = list(C.FEATURES)
KEEP11 = list(range(11)); KEEP9 = [F.index(f) for f in F if f not in ("gap", "dI")]; KEEP7 = [F.index(f) for f in ("I", "B", "d", "q1", "q2", "q3", "q4")]

def train(X, seed, D, d, beta, epochs=30, bs=C.BATCH, lr=1e-3, anneal=10):
    """same loop as triad.core.train (seeds, permutation generator, ramp)"""
    torch.manual_seed(seed); m = C.VAE(D=D, d=d); opt = torch.optim.Adam(m.parameters(), lr=lr)
    g = torch.Generator().manual_seed(1000 + seed)
    for ep in range(1, epochs + 1):
        b = beta * min(1.0, (ep - 1) / anneal) if anneal else beta
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), bs):
            xb = X[perm[i:i + bs]]
            xh, mu, lv, _ = m(xb)
            tot = C.vae_loss(xb, xh, mu, lv, b)[0]
            opt.zero_grad(); tot.backward(); opt.step()
    m.eval(); return m

@torch.no_grad()
def resid(m, Z, bs=16384):
    x = torch.from_numpy(Z); out = []
    for i in range(0, len(x), bs):
        mu, _ = m.encode(x[i:i + bs]); out.append(((m.decode(mu) - x[i:i + bs]) ** 2).numpy())
    return np.concatenate(out)

@torch.no_grad()
def mus(m, Z, bs=16384):
    x = torch.from_numpy(Z); return np.concatenate([m.encode(x[i:i + bs])[0].numpy() for i in range(0, len(x), bs)])

VAR = {  # label: (features, latent, beta, log1p, clean only)
    "final":            (KEEP11, 16, 1.0, True,  True),
    "9 features":       (KEEP9,  16, 1.0, True,  True),
    "7 features":       (KEEP7,  16, 1.0, True,  True),
    "latent 8":         (KEEP11, 8,  1.0, True,  True),
    "beta 0":           (KEEP11, 16, 0.0, True,  True),
    "beta 4":           (KEEP11, 16, 4.0, True,  True),
    "no log":           (KEEP11, 16, 1.0, False, True),
    "all windows":      (KEEP11, 16, 1.0, True,  False),
}
path = f"{OUT}/wm_ablation_{name}.json"
res = json.load(open(path)) if os.path.exists(path) else {}
for lab, (cols, d, beta, lg, clean) in VAR.items():
    if lab in res and len(res[lab]["trained"]) >= NS: continue
    t1 = time.time()
    sc = C.Scaler(log1p=lg).fit(fit["X"][fit["cs"]] if False else fit["X"])       # as in triad/assets.py: fitted on FIT windows
    Zf, Zv, Zt = (sc.transform(s["X"])[:, :, cols] for s in (fit, val, vtd))
    D = 12 * len(cols)
    Xtr = torch.from_numpy((Zf[fit["cs"]] if clean else Zf).reshape(-1, D)); vZ, tZ = Zv.reshape(-1, D), Zt.reshape(-1, D)
    row = {"trained": [], "withheld": []}
    if lab == "final": last4 = {"trained": [], "withheld": []}; maha = {"trained": [], "withheld": []}
    for k in range(NS):
        m = train(Xtr, k, D, d, beta)
        rv, rt = resid(m, vZ), resid(m, tZ)
        row["trained"].append(chain_auc(rv.sum(1).astype(float), val)); row["withheld"].append(chain_auc(rt.sum(1).astype(float), vtd))
        if lab == "final":
            sel = np.arange(D).reshape(12, -1)[-4:].ravel()
            last4["trained"].append(chain_auc(rv[:, sel].sum(1).astype(float), val)); last4["withheld"].append(chain_auc(rt[:, sel].sum(1).astype(float), vtd))
            Mu = mus(m, Xtr.numpy()); mean, P = Mu.mean(0), np.linalg.inv(np.cov(Mu.T))
            f = lambda Z: np.einsum("ij,jk,ik->i", mus(m, Z) - mean, P, mus(m, Z) - mean)
            maha["trained"].append(chain_auc(f(vZ).astype(float), val)); maha["withheld"].append(chain_auc(f(tZ).astype(float), vtd))
    res[lab] = row
    if lab == "final": res["score last 4 weeks"] = last4; res["Mahalanobis score"] = maha
    json.dump(res, open(path, "w"), indent=1)
    f2 = lambda v: f"{np.mean(v):.4f} (sd {np.std(v, ddof=1) if len(v) > 1 else 0:.4f})"
    print(f"{lab:14s} trained {f2(row['trained'])}  withheld {f2(row['withheld'])}  {time.time() - t1:.0f} s", flush=True)
    if lab == "final":
        for a, b in (("last 4", last4), ("maha", maha)): print(f"  {a:12s} trained {f2(b['trained'])}  withheld {f2(b['withheld'])}", flush=True)
print("done", round(time.time() - t0), "s")
