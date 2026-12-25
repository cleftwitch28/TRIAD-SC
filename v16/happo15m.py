"""Constrained HAPPO residual over B6 on the batched simulator (version 15).
One actor per node, one centralised critic, sequential updates in random order [HAPPO], PPO clip 0.2, GAE 0.95, gamma 0.95.
Observation of node i: VAE mean and log variance of its own last 12 weeks, log(1 + reconstruction error), the confidence of
the strongest active warning and the age of the newest one (35 numbers). Action: correction -4..+4 in units of a tenth of
the node's mean throughput, added to the B6 order. Constraint: recovery charge no higher than that of B6 itself on the same scenarios."""
import sys, time, json, copy
from simlib import *
import torch, torch.nn as nn
NA = 9; HID = 64; GAMMA = LAM_GAE = 0.95; ALPHA = 0.5; CLIP = 0.2; ENT = 0.001; EPOCHS = 5; MB = 4; MARGIN = 0.05; NCRIT = 6
import os
MASK = os.environ.get("NOCUT", "0") == "1"      # 1: no negative correction in a stressed week
def stressed(bank, sc, y, t):
    """Warning active now, or last week's retail backlog above 1.05 x the median of the 8 weeks before (known at decision time)."""
    p = bank.wp[sc, min(t, W - 1)] > 0
    if t >= 9: p = p | (y[:, t - 1] > 1.05 * np.median(y[:, t - 9:t - 1], axis=1) + 1e-6)
    return p
def msk(lp, st):
    """Log probabilities renormalised over the corrections 0..+4 where st is True."""
    q = lp.clone(); q[:, :4] = torch.where(st[:, None], torch.full_like(q[:, :4], -1e8), q[:, :4]); return torch.log_softmax(q, -1)
class Actor(nn.Module):
    def __init__(s, d=35):
        super().__init__(); s.f = nn.Sequential(nn.Linear(d, HID), nn.Tanh(), nn.Linear(HID, HID), nn.Tanh()); s.o = nn.Linear(HID, NA)
        nn.init.orthogonal_(s.o.weight, 0.01); s.o.bias.data.zero_(); s.o.bias.data[4] = float(np.log(12))
    def forward(s, x): return torch.log_softmax(s.o(s.f(x)), -1)
class Critic(nn.Module):
    """Centralised value function with one output per node (value of that node's blended reward)."""
    def __init__(s, d, n): super().__init__(); s.f = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, n))
    def forward(s, x): return s.f(x)
class WM:
    def __init__(s, name):
        d = torch.load(f"{HERE}/wm_{name}.pt", weights_only=False); s.net = C.VAE(); s.net.load_state_dict(d["state"]); s.net.eval(); s.mu, s.sd = d["mu"].astype(np.float32), d["sd"].astype(np.float32)
    @torch.no_grad()
    def __call__(s, w):                    # (rows, 12, 11) scaled windows -> (rows, 33)
        x = torch.from_numpy(w.reshape(len(w), -1)); m, lv = s.net.encode(x); e = ((s.net.decode(m) - x) ** 2).sum(1); return torch.cat([m, lv, torch.log1p(e)[:, None]], 1)
class RecCost:
    """Online recovery charge of a batch of scenarios, bands from the anchor's backlog path (vectorised state machine)."""
    def __init__(s, bank, sc, ya):
        on = bank.on[sc]; el = (on >= 0) & (on - 12 >= WARM) & (on + 52 < W); s.on = np.where(el, on, -999); B, m = on.shape; s.band = np.zeros((B, m)); s.md = bank.dem[sc] / (W - WARM)
        for b, i in zip(*np.where(el)): s.band[b, i] = np.median(ya[b, on[b, i] - 12:on[b, i]]) * 1.05 + 1e-6
        s.st, s.s = np.zeros((B, m), int), np.zeros((B, m)); s.tot = np.zeros(B)      # 0 wait, 1 impacted, 2 closed
    def step(s, t, y):
        o = s.on; op = (o <= t) & (t < o + 52) & (s.st < 2) & (o >= 0); hi = op & (y[:, None] > s.band); lo = op & ~hi
        c = np.where(hi, 1.0 + s.s, 0.0); s.s = np.where(hi, 0.0, np.where(lo, s.s + 1, s.s)); s.st = np.where(hi, 1, s.st); s.st = np.where(lo & (s.st == 1) & (s.s >= 4), 2, s.st)
        end = op & (t == o + 51) & (s.st == 1); c += np.where(end, s.s, 0.0); s.st = np.where(end, 2, s.st); r = c.sum(1); s.tot += r; return r
    def feats(s, t, y):
        o = s.on; op = (o <= t) & (t < o + 51) & (s.st < 2) & (o >= 0); f = np.zeros((len(o), NCRIT), np.float32); has = op.any(1); i = np.argmax(np.where(op, o, -10 ** 6), 1); b = np.arange(len(o))
        f[:, 0] = 1; f[:, 1] = s.st[b, i] == 1; f[:, 2] = (t + 1 - o[b, i]) / 52; f[:, 3] = s.s[b, i] / 4; f[:, 4] = np.clip((y - s.band[b, i]) / np.maximum(s.md, 1e-6), -1, 5); f[:, 5] = (s.s * op).sum(1) / 52; f[~has] = 0; return f
class Runner:
    """Plays a batch of scenarios with the residual policy; B6 underneath."""
    def __init__(s, T, wm, rule):
        s.T, s.wm, nodes = T, wm, {"ret": T.ret, "all": np.ones(T.n, np.int32)}; s.b2 = dict(S=rule["B2"]); s.b6 = dict(S=rule["B2"], aw=rule["B5"]["aw"], wm=nodes[rule["B5"]["nodes"]], ca=rule["B6"]["ac"], ck=rule["B6"]["k"], cm=nodes[rule["B6"]["nodes"]])
    def reference(s, bank, ya):
        """Weekly blended rewards and recovery charges of B6 itself on every scenario of a bank."""
        ns = len(bank.seeds); sim = Sim(bank, np.arange(ns), **s.b6); rc = RecCost(bank, np.arange(ns), ya); cost = np.zeros((ns, s.T.n)); r, c = np.zeros((W, ns, s.T.n), np.float32), np.zeros((W, ns), np.float32)
        for t in range(W): sim.step(t, None, None, cost); r[t] = -(ALPHA * cost + (1 - ALPHA) * cost.mean(1, keepdims=True)); c[t] = rc.step(t, sim.y[:, t])
        return r, c
    def play(s, bank, sc, actors, sample, ya=None, gen=None, sigma_log=False):
        T, B, n = s.T, len(sc), s.T.n; sim = Sim(bank, sc, **s.b6); rows = np.zeros((B * n, 11)); rows[:, 0] = 20.0; sc_ = lambda r: ((np.log1p(np.maximum(r, 0)) - s.wm.mu) / s.wm.sd).astype(np.float32)
        win = np.repeat(sc_(rows)[:, None], 12, 1); cost = np.zeros((B, n)); tot = np.zeros(B); buf = None; rc = RecCost(bank, sc, ya) if ya is not None else None
        if sample: buf = dict(o=torch.zeros(W + 1, B, n, 35), a=torch.zeros(W, B, n, dtype=torch.long), lp=torch.zeros(W, B, n), r=np.zeros((W, B, n), np.float32), c=np.zeros((W, B), np.float32), cr=torch.zeros(W + 1, B, NCRIT), st=torch.zeros(W, B, dtype=torch.bool))
        crit = np.zeros((B, NCRIT), np.float32); dlt = np.zeros((B, n)); chain = np.zeros((B, W)) if sigma_log else None
        for t in range(W + (1 if sample else 0)):
            w = np.empty((B, n, 2), np.float32); tt = min(t, W - 1); w[..., 0] = bank.wp[sc, tt][:, None]; w[..., 1] = bank.wa[sc, tt][:, None]
            z = s.wm(win).reshape(B, n, 33); o = torch.cat([z, torch.from_numpy(w)], 2)
            if sigma_log and t < W: chain[:, t] = np.expm1(z[..., 32].numpy()).sum(1)
            if sample: buf["o"][t] = o; buf["cr"][t] = torch.from_numpy(crit)
            if t == W: break
            st = torch.from_numpy(stressed(bank, sc, sim.y, t)) if MASK else None
            if sample and MASK: buf["st"][t] = st
            with torch.no_grad():
                for k in range(n):
                    lp = actors[k](o[:, k]); lp = msk(lp, st) if MASK else lp; a = torch.multinomial(lp.exp(), 1, generator=gen).squeeze(1) if sample else lp.argmax(1); dlt[:, k] = a.numpy() - 4
                    if sample: buf["a"][t, :, k] = a; buf["lp"][t, :, k] = lp.gather(1, a[:, None]).squeeze(1)
            sim.step(t, dlt, rows, cost); win[:, :-1] = win[:, 1:]; win[:, -1] = sc_(rows)
            if t >= WARM: tot += cost.sum(1)
            if rc is not None: c = rc.step(t, sim.y[:, t]); crit = rc.feats(t, sim.y[:, t])
            if sample: buf["r"][t] = -(ALPHA * cost + (1 - ALPHA) * cost.mean(1, keepdims=True)); buf["c"][t] = c
        out = dict(cost=tot / (W - WARM), y=sim.y, rc=rc.tot if rc is not None else None); return (out, buf) if sample else ((out, chain) if sigma_log else out)
def train(name, seed, iters, B=128, lr=1e-3, eta=100.0, lam0=10.0, out=None, log=print, every=10, start=30, mb=8, epochs=3, tag=""):
    torch.set_num_threads(1); torch.manual_seed(100 + seed); g = torch.Generator().manual_seed(200 + seed); T = Topo(name); rule = json.load(open(HERE + "/rules_v15.json"))[name]; wm = WM(name); run = Runner(T, wm, rule); n = T.n
    actors = [Actor() for _ in range(n)]; critic = Critic(35 * n + NCRIT, n); oa = [torch.optim.Adam(a.parameters(), lr, eps=1e-5) for a in actors]; oc = torch.optim.Adam(critic.parameters(), 1e-3, eps=1e-5)
    lam, t0, cks, hist = lam0, time.time(), [], []; vm, vs = torch.zeros(n), torch.ones(n); rng = np.random.default_rng(300 + seed); bank = None; pos = 0
    for it in range(iters):
        if bank is None or pos + B > len(bank.seeds):
            s0 = 2_000_000 + seed * 1_000_000 + it * 10_000; bank = Bank(T, range(s0, s0 + 1280), demand_seeds=(rng.integers(0, 280, 1280).tolist() if T.p.fm is not None else None)); pos = 0
            s2 = Sim(bank, np.arange(1280), **run.b2); s2.run(); ya_all = s2.y.copy(); r6, c6 = run.reference(bank, ya_all); _, rb, cb = metrics(bank, np.arange(1280), ya_all, ya_all, True); cbase = np.where(cb >= 0, cb, 0).sum(1)
        sc = np.arange(pos, pos + B); pos += B; o, b = run.play(bank, sc, actors, True, ya_all[sc], g)
        r = torch.from_numpy(((b["r"] - r6[:, sc]) - lam * (b["c"] - c6[:, sc])[..., None]) / (1 + lam)) / 10.0
        with torch.no_grad():
            s_ = torch.cat([b["o"].reshape(W + 1, B, -1), b["cr"]], 2); v = critic(s_) * vs + vm
            adv = torch.zeros(W, B, n); last = torch.zeros(B, n)
            for t in reversed(range(W)): last = r[t] + GAMMA * v[t + 1] - v[t] + GAMMA * LAM_GAE * last; adv[t] = last
            ret = adv + v[:-1]
        mr, sr = ret.mean((0, 1)), ret.reshape(-1, n).std(0) + 1e-6; vm, vs = (0.9 * vm + 0.1 * mr, 0.9 * vs + 0.1 * sr) if it else (mr, sr)
        N_ = W * B; O = b["o"][:-1].reshape(N_, n, 35); A = b["a"].reshape(N_, n); LP = b["lp"].reshape(N_, n); AD = adv.reshape(N_, n); ST = b["st"].reshape(N_); M = torch.ones(N_); frac = 1 - it / iters
        for op_ in oa: op_.param_groups[0]["lr"] = lr * max(frac, 0.05)
        for k in torch.randperm(n, generator=g).tolist():
            ad = AD[:, k]; ad = (ad - ad.mean()) / (ad.std() + 1e-8) * M
            for ep in range(epochs):
                pr = torch.randperm(N_, generator=g)
                for i in range(mb):
                    q = pr[i::mb]; lp = actors[k](O[q, k]); lp = msk(lp, ST[q]) if MASK else lp; l = lp.gather(1, A[q, k][:, None]).squeeze(1); rt_ = torch.exp(l - LP[q, k]); loss = -torch.min(rt_ * ad[q], rt_.clamp(1 - CLIP, 1 + CLIP) * ad[q]).mean() + ENT * (lp.exp() * lp).sum(1).mean()
                    oa[k].zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(actors[k].parameters(), 0.5); oa[k].step()
            with torch.no_grad(): M = M * torch.exp((msk(actors[k](O[:, k]), ST) if MASK else actors[k](O[:, k])).gather(1, A[:, k][:, None]).squeeze(1) - LP[:, k])
        S_ = s_[:-1].reshape(N_, -1); Rn = ((ret - vm) / vs).reshape(N_, n)
        for ep in range(epochs):
            pr = torch.randperm(N_, generator=g)
            for i in range(mb): q = pr[i::mb]; l = ((critic(S_[q]) - Rn[q]) ** 2).mean(); oc.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 0.5); oc.step()
        cp, cbs = float(o["rc"].sum()), float(c6[:, sc].sum()); viol = (cp - cbs) / cbs; lam = float(np.clip(lam + eta * viol, 0, 200)); hist.append((it, float(o["cost"].mean()), cp / cbs, lam))
        if (it + 1) % every == 0 or it == 0: log(f"{name} s{seed} it {it+1}: train cost {o['cost'].mean():.2f}, C_pol/C_B6 {cp/cbs:.3f}, lambda {lam:.2f}, P(0) {float(torch.exp(b['lp'][b['a']==4]).mean()):.2f}, {time.time()-t0:.0f} s")
        if it + 1 >= start and (it + 1) % every == 0: cks.append((it + 1, [copy.deepcopy(a.state_dict()) for a in actors]))
    torch.save(dict(ckpts=cks, hist=hist, seconds=time.time() - t0, steps=iters * B * W), f"{out or HERE}/drl_{name}_s{seed}{tag}.pt"); return cks
def score(T, wm, rule, bank, plist):
    """B2, B6 and residual policies (lists of actors) on one bank: cost, resilience loss, recovery time per scenario."""
    torch.set_num_threads(1); run = Runner(T, wm, rule); ns = len(bank.seeds); sc = np.arange(ns); res = []; ya = None
    for q in (run.b2, run.b6): s = Sim(bank, sc, **q); c = s.run(); ya = s.y.copy() if ya is None else ya; res.append((c, *metrics(bank, sc, s.y, ya), fill(bank, sc, s.y)))
    for A in plist: o = run.play(bank, sc, A, False); res.append((o["cost"], *metrics(bank, sc, o["y"], ya), fill(bank, sc, o["y"])))
    return res
def load_actors(sds):
    A = [Actor() for _ in sds]
    for a, d in zip(A, sds): a.load_state_dict(d); a.eval()
    return A
if __name__ == "__main__": train(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), log=lambda s: print(s, flush=True))
