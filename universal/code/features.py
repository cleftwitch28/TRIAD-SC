"""Scale-free inputs shared by every network.

Every one of the 11 window features is a quantity (stock, backlog, demand seen, pipeline slots, order, arrivals,
gap, |change in stock|), so dividing by the site's expected weekly throughput makes "2.0" mean "two weeks of normal
flow" in any company. The universal VAE is the paper's VAE (same size, same loss) trained on such windows from many
generated networks; a new company only recalibrates its alarm threshold tau.

Site context (12 numbers, known before any week is played): role one-hot (4), echelon / (echelons - 1), inbound
lead / 6, number of suppliers / 3, number of customers / 3, backlog-to-holding cost ratio / 10, S / throughput / 10,
B5 warning uplift a_w / 12, B6 catch-up a_c / 8.
"""
from __future__ import annotations

import numpy as np
import torch

from ... import engine as G
from ...sim import core as C
from ...sim import net as N

ROLES = ("supplier", "plant", "warehouse", "retail")
CTX_DIM = 12
F = len(C.FEATURES)


def thr_of(netw):
    return np.maximum(np.asarray(netw.throughput, float), 1e-6)


def scaled(X, thr):
    """X (..., n, F) in units -> weeks of throughput."""
    return X / thr.reshape((1,) * (X.ndim - 2) + (-1, 1))


def role_of(netw, k):
    r = str(netw.company.nodes.loc[k, "role"]).strip().lower()
    if r in ROLES:
        return r
    return "supplier" if k in netw.topo.top else "retail" if k in netw.retail else "plant"


def context(netw):
    topo, thr = netw.topo, thr_of(netw)
    L = max(topo.level) if topo.n > 1 else 1
    r5, r6 = netw.rule.get("B5", {}), netw.rule.get("B6", {})
    out = np.zeros((topo.n, CTX_DIM), np.float32)
    for k in range(topo.n):
        role = role_of(netw, k)
        out[k, ROLES.index(role)] = 1
        lead = topo.top_lead.get(k, 2) if k in topo.top else max(topo.arc_lead(s, k) for s in topo.suppliers[k])
        out[k, 4:] = [topo.level[k] / max(L, 1), lead / 6, len(topo.suppliers[k]) / 3, len(topo.customers[k]) / 3,
                      netw.b / max(netw.h, 1e-9) / 10, float(netw.S[k]) / thr[k] / 10,
                      float(r5.get("a_w", 0) if k in r5.get("warn_nodes", []) else 0) / 12,
                      float(r6.get("a_c", 0) if k in r6.get("catch_nodes", []) else 0) / 8]
    return out


def role_index(netw):
    return np.array([ROLES.index(role_of(netw, k)) for k in range(netw.topo.n)])


# ------------------------------------------------------------------ universal VAE
def windows(netw, seeds, weeks=260):
    """Scaled 12-week windows per node from B2 runs with the paper's training disruptions, and their clean flags."""
    thr = thr_of(netw)
    out, clean, keys = [], [], []
    for s in seeds:
        sch = G.schedule(netw, s, weeks)
        X, lab, _, _ = G.rollout(netw, s, weeks, G.make_policy(netw, "B2", netw.S), sched=sch)
        Xw, ech, end_t, _ = N.make_windows_net(scaled(X, thr), lab)
        _, cl = C.my_labels(lab["active"], end_t)
        out.append(Xw.astype(np.float32)); clean.append(cl); keys.append(s * 100000 + end_t)
    windows.keys = np.concatenate(keys)                 # (seed, week) of every window, for chain sums
    return np.concatenate(out), np.concatenate(clean)


def fit_uvae(Xw, clean, epochs=30, log=print):
    sc = C.Scaler(log1p=C.USE_LOG1P).fit(Xw[clean])
    Z = sc.transform(Xw).reshape(len(Xw), -1).astype(np.float32)
    Zc = torch.from_numpy(Z[clean])
    log(f"universal VAE: {len(Zc):,} clean windows of {len(Z):,}")
    C.Xtr, C.Xva = Zc, Zc[: min(len(Zc), 40000)]
    model, hist = C.train(0, epochs=epochs, bs=C.BATCH, anneal_epochs=min(10, epochs))
    model.eval()
    return {"model": model, "scaler": sc, "history": [{k: h[k] for k in ("epoch", "tr_total", "va_total")} for h in hist]}


def save_uvae(u, path):
    torch.save({"state": u["model"].state_dict(), "mu": u["scaler"].mu, "sd": u["scaler"].sd,
                "history": u.get("history", [])}, path)


def load_uvae(path):
    ck = torch.load(path, weights_only=False, map_location="cpu")
    m = C.VAE(); m.load_state_dict(ck["state"]); m.eval()
    sc = C.Scaler(log1p=C.USE_LOG1P); sc.mu, sc.sd = ck["mu"], ck["sd"]
    return {"model": m, "scaler": sc, "history": ck.get("history", [])}


@torch.no_grad()
def encode(u, bufs):
    """bufs (m, W, F) scaled windows -> z (m,16), logvar (m,16), e (m,)"""
    Z = u["scaler"].transform(np.maximum(bufs, 0).astype(np.float32)).reshape(len(bufs), -1).astype(np.float32)
    x = torch.from_numpy(Z)
    mu, lv = u["model"].encode(x)
    e = ((u["model"].decode(mu) - x) ** 2).sum(1)
    return mu.numpy(), lv.numpy(), e.numpy()


def calibrate_tau(u, netw, seeds=range(500, 510), weeks=260):
    """The company's alarm threshold under the universal VAE: 95th percentile of the chain score on clean weeks."""
    Xw, clean = windows(netw, seeds, weeks)
    _, _, e = encode(u, Xw)
    n = netw.topo.n
    _, inv = np.unique(windows.keys, return_inverse=True)   # make_windows_net: node outer, week inner
    chain = np.bincount(inv, weights=e)
    cl = np.bincount(inv, weights=clean.astype(float)) == n
    return float(np.quantile(chain[cl], 0.95)) if cl.any() else float(np.quantile(chain, 0.95))
