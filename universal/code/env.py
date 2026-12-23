"""Batched environments for role-shared HAPPO: each env plays one network (any size) for one episode.

Per site and week the actor sees OBS_DIM numbers:
  universal-VAE [z (16), log sigma^2 (16), log1p e (1)] on the site's own scaled 12-week window,
  warning [confidence, age / window] (2), site context (12, features.context), the site's last scaled week (11,
  log1p) -> 58.
The action is the paper's correction index a in {0..8}: order = max(0, B6 order + (a - 4) x throughput / 10).
Reward (training): own cost x 10 / mean throughput, blended 50/50 with the team mean, then the paper's Lagrangian
recovery term (R - lambda C) / (1 + lambda) with C from the recovery cost machine (recovery.py) on retail backlog.
"""
from __future__ import annotations

import numpy as np

from ... import engine as G
from ...sim import core as C
from ...sim import net as N
from .. import common as K
from . import features as FT
from .recovery import RecoveryCost, series_cost

OBS_DIM = 2 * C.LATENT + 1 + 2 + FT.CTX_DIM + FT.F
ACTION_DIM = K.ACTION_DIM
ALPHA = 0.5
N_ROLES = len(FT.ROLES)


class NetEnv:
    def __init__(self, netw, seed, weeks=300, train=True, anchor=True):
        self.netw, self.seed, self.weeks, self.train = netw, int(seed), weeks, train
        self.n = netw.topo.n
        self.thr = FT.thr_of(netw)
        self.unit = self.thr / 10.0
        self.rscale = 10.0 / float(np.mean(self.thr))
        self.ctx = FT.context(netw)
        self.roles = FT.role_index(netw)
        self.sched = G.schedule(netw, self.seed, weeks)
        self.warnings = G.gen_warnings(self.sched, self.seed, weeks)
        self.b6 = G.make_policy(netw, "B6", netw.S, netw.rule.get("B6"), self.warnings)
        self.rng = np.random.default_rng(self.seed)
        self.net = N.make_net(netw.topo)
        self.net["inv"] = list(netw.inv0)
        self.prev_inv = list(self.net["inv"])
        rows = np.zeros((self.n, FT.F)); rows[:, 0] = self.net["inv"]
        self.last = FT.scaled(rows[None], self.thr)[0]
        self.hist = K.History(self.n)
        self.hist.push(self.last)
        self.t, self.recs, self.cost = 0, [], 0.0
        onsets = [a for a, _ in C.event_clusters(self.sched, weeks)]
        self.rc = RecoveryCost(onsets, weeks)
        self.md = float(sum(netw.demand_params[k][0] for k in netw.retail))
        self.anchor_rc = None
        if anchor and train:                   # B2's recovery cost on the same seed and schedule (the constraint)
            _, _, brecs, _ = G.rollout(netw, self.seed, weeks, G.make_policy(netw, "B2", netw.S), sched=self.sched)
            yb = [sum(r["Backlog"][k] for k in netw.retail) for r in brecs]
            self.anchor_rc = float(series_cost(yb, onsets, weeks=weeks)[0].sum())

    def warn(self):
        return K.warn_state(self.warnings, self.t)

    def step(self, actions):
        netw, topo, t = self.netw, self.netw.topo, self.t
        base = self.b6(self.net, topo, t)
        orders = [float(max(0.0, b + (int(a) - K.DELTA) * u)) for b, a, u in zip(base, actions, self.unit)]
        mult = self.sched.demand_multiplier(t)
        demand = {k: G.demand_draw(netw, k, t, self.rng, mult) for k in topo.retail}
        self.net, r = N.step_net(self.net, topo, t, demand, orders, sched=self.sched)
        costs = np.array([netw.h * r["Inventory"][k] + netw.b * r["Backlog"][k] for k in range(self.n)])
        r["Cost_Per_Node"], r["Total_Cost"] = list(costs), float(costs.sum())
        self.b6.observe(r)
        rows = K.node_rows(self.net, topo, t, demand, orders, r, self.prev_inv)
        self.prev_inv = list(r["Inventory"])
        self.last = FT.scaled(rows[None], self.thr)[0]
        self.hist.push(self.last)
        self.recs.append(r)
        self.t += 1
        own = -costs * self.rscale
        rew = ALPHA * own + (1 - ALPHA) * own.mean()
        c = self.rc.step(sum(r["Backlog"][k] for k in netw.retail))
        self.cost += r["Total_Cost"]
        return rew, c, self.t >= self.weeks


def observe(envs, uvae):
    """Batched observation of every site of every env: (sum n, OBS_DIM), plus per-env critic features."""
    bufs = np.concatenate([e.hist.buf for e in envs])
    z, lv, err = FT.encode(uvae, bufs)
    obs, i = [], 0
    for e in envs:
        p, age = e.warn()
        sl = slice(i, i + e.n); i += e.n
        o = np.concatenate([z[sl], lv[sl], np.log1p(err[sl])[:, None], np.tile([p, age], (e.n, 1)), e.ctx,
                            np.log1p(np.maximum(e.last, 0))], axis=1)
        obs.append(o.astype(np.float32))
    return obs


def critic_input(obs_list, envs):
    """Permutation-invariant pooling (Deep Sets): mean and max over sites, mean per role (zeros if absent), role
    counts, the recovery machine's 6 numbers and the time of the episode -> fixed size for any network."""
    out = []
    for o, e in zip(obs_list, envs):
        per_role = np.zeros((N_ROLES, OBS_DIM), np.float32)
        cnt = np.zeros(N_ROLES, np.float32)
        for r in range(N_ROLES):
            m = e.roles == r
            if m.any():
                per_role[r] = o[m].mean(0); cnt[r] = m.sum()
        crit = np.asarray(e.rc.critic_features(e.md), np.float32) if e.rc.y else np.zeros(6, np.float32)
        out.append(np.concatenate([o.mean(0), o.max(0), per_role.ravel(), cnt / 12.0, crit, [e.t / e.weeks]]))
    return np.stack(out).astype(np.float32)


CRITIC_DIM = OBS_DIM * (2 + N_ROLES) + N_ROLES + 6 + 1
