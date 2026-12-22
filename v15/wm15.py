"""World model for the decision layer: the paper's VAE (same size, loss and schedule), fitted on normal weeks of the
anchor policy B2. usage: python wm15.py <pipeline>"""
import sys, time, json
from simlib import *
import torch, torch.nn as nn
def fit(name, seed=0, epochs=30, threads=2, log=print):
    torch.set_num_threads(threads); t0 = time.time(); T = Topo(name); R = json.load(open(HERE + "/rules_v15.json"))[name]
    b = Bank(T, range(320)); s = Sim(b, np.arange(320), R["B2"]); c, X = s.run(X=True)                       # 320 fitting scenarios, trained mechanisms
    act = np.zeros((320, W), bool)
    for j, sc in enumerate(b.sched):
        for e in sc.events: act[j, e.onset:e.onset + e.duration] = True
    if T.p.fm is not None:                                                                                    # real earthquake weeks and the tiling seam
        real, seam = np.asarray(T.p.REAL), np.asarray(T.p.SEAMS)
        ev = np.zeros(W, bool); ev[[w for w in np.ravel(real) if w < W]] = True; act_fm = act | ev
    else: act_fm = act; seam = None
    LX = np.log1p(np.maximum(X[:, WARM:], 0)).astype(np.float32)                                              # (320, 300, n, 11)
    ends = np.arange(11, W - WARM); idx = ends[:, None] + np.arange(-11, 1)
    clean = np.array([[not act_fm[j, max(0, WARM + e - 11 - 26):WARM + e + 1].any() for e in ends] for j in range(320)])
    if seam is not None:
        sm = np.array([any(WARM + e - 11 < w <= WARM + e for w in np.ravel(seam)) for e in ends]); clean &= ~sm[None]
    # scaler: every window of the fitting seeds (weight of a week = number of windows that hold it)
    wt = np.zeros(W - WARM); np.add.at(wt, idx.ravel(), 1.0); q = wt / wt.sum() / (320 * T.n)
    mu = np.einsum("jtkf,t->f", LX.astype(np.float64), q); sd = np.sqrt(np.einsum("jtkf,t->f", (LX.astype(np.float64) - mu) ** 2, q)); sd = np.maximum(sd, 1e-6)
    Z = ((LX - mu) / sd).astype(np.float32); jj, ee = np.where(clean); Z = Z.transpose(0, 2, 1, 3)              # (320, n, 300, 11)
    m = len(jj) * T.n; log(f"{name}: {m:,} clean windows ({clean.mean():.1%} of windows), data {time.time()-t0:.0f} s"); K = np.repeat(np.arange(T.n), len(jj)); JJ = np.tile(jj, T.n); EE = np.tile(ee, T.n)
    torch.manual_seed(seed); g = torch.Generator().manual_seed(1000 + seed); net = C.VAE(); opt = torch.optim.Adam(net.parameters(), 1e-3); ZT = torch.from_numpy(Z); off = torch.arange(-11, 1)
    JJ, EE, K = map(torch.from_numpy, (JJ, EE, K)); cap = min(m, 300_000)
    for ep in range(epochs):
        beta = min(1.0, ep / 10); per = torch.randperm(m, generator=g)[:cap]; tot = 0.0
        for i in range(0, cap, 256):
            q_ = per[i:i + 256]; x = ZT[JJ[q_][:, None], K[q_][:, None], ends[0] + (EE[q_][:, None] - 0) + off].reshape(len(q_), -1) if False else ZT[JJ[q_][:, None], K[q_][:, None], torch.from_numpy(ends)[EE[q_]][:, None] + off].reshape(len(q_), -1)
            mu_, lv = net.encode(x); z = mu_ + torch.exp(0.5 * lv) * torch.randn_like(mu_); xh = net.decode(z)
            loss = ((xh - x) ** 2).sum(1).mean() + beta * (0.5 * (mu_ ** 2 + lv.exp() - lv - 1)).sum(1).mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += float(loss) * len(q_)
    torch.save(dict(state=net.state_dict(), mu=mu, sd=sd), f"{HERE}/wm_{name}.pt"); log(f"{name}: VAE fitted, loss {tot/cap:.2f}, {time.time()-t0:.0f} s"); return net, mu, sd
if __name__ == "__main__":
    for n_ in sys.argv[1:]: fit(n_)
