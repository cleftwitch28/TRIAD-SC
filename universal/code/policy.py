"""The universal role-shared policy inside the app: play it in engine.rollout, score it against B2/B6, adapt it to
one company (zero-shot or a short fine-tune) and decide with the guard whether to use it.

Guard (unchanged from phase 5): a candidate is feasible if its mean weekly cost is at most B2's + 0.5 % and its mean
recovery weeks are no worse than B6's; among feasible candidates the lowest recovery wins, ties by cost. If B6
wins, the app keeps B6.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch

from ... import engine as G
from .. import common as K
from . import env as E
from . import features as FT
from .trainer import RoleActors, Trainer


class UniversalPolicy:
    """B6 + the role-shared residual, deterministic (most likely correction), for engine.rollout."""

    def __init__(self, netw, uvae, actors, warnings):
        self.netw, self.u, self.actors, self.warnings = netw, uvae, actors, warnings
        self.b6 = G.make_policy(netw, "B6", netw.S, netw.rule.get("B6"), warnings)
        self.thr = FT.thr_of(netw); self.unit = self.thr / 10
        self.ctx, self.roles = FT.context(netw), torch.from_numpy(FT.role_index(netw))
        rows = np.zeros((netw.topo.n, FT.F)); rows[:, 0] = netw.inv0
        self.last = FT.scaled(rows[None], self.thr)[0]
        self.hist = K.History(netw.topo.n); self.hist.push(self.last)
        self.deltas = []

    @torch.no_grad()
    def __call__(self, net, topo, t):
        base = self.b6(net, topo, t)
        z, lv, e = FT.encode(self.u, self.hist.buf)
        p, age = K.warn_state(self.warnings, t)
        n = topo.n
        o = np.concatenate([z, lv, np.log1p(e)[:, None], np.tile([p, age], (n, 1)), self.ctx,
                            np.log1p(np.maximum(self.last, 0))], axis=1).astype(np.float32)
        a = self.actors.logits(torch.from_numpy(o), self.roles).argmax(1).numpy()
        self.deltas.append((a - K.DELTA).tolist())
        return [float(max(0.0, b + (int(x) - K.DELTA) * u)) for b, x, u in zip(base, a, self.unit)]

    def observe(self, rec):
        self.b6.observe(rec)

    def observe_rows(self, rows):
        self.last = FT.scaled(np.asarray(rows)[None], self.thr)[0]
        self.hist.push(self.last)


def load_actors(path):
    a = RoleActors(); a.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)); a.eval()
    return a


_B2 = {}


def score(netw, kind, seeds, weeks=300, uvae=None, actors=None):
    """Mean weekly cost and mean recovery weeks (paper Eq. 6, anchored on B2) over the seeds."""
    cost, rec = [], []
    for s in seeds:
        sch = G.schedule(netw, s, weeks)
        wr = G.gen_warnings(sch, s, weeks)
        key = (id(netw), s, weeks)
        if key not in _B2:
            _B2[key] = G.rollout(netw, s, weeks, G.make_policy(netw, "B2", netw.S), sched=sch)[2]
        rb = _B2[key]
        if kind == "B2":
            rp = rb
        elif kind == "B6":
            k6 = ("B6",) + key
            if k6 not in _B2:
                _B2[k6] = G.rollout(netw, s, weeks, G.make_policy(netw, "B6", netw.S, netw.rule.get("B6"), wr), sched=sch)[2]
            rp = _B2[k6]
        else:
            rp = G.rollout(netw, s, weeks, UniversalPolicy(netw, uvae, actors, wr), sched=sch)[2]
        m = G.metrics(netw, rp, sch, rb)
        cost.append(m["cost"]); rec.append(m["rec_elig"])
    return float(np.mean(cost)), float(np.mean(rec))


def guard(netw, cands, uvae, seeds, weeks=300, log=print):
    """cands: {label: actors}. Returns the guard's decision and its table."""
    b2c, b2r = score(netw, "B2", seeds, weeks)
    b6c, b6r = score(netw, "B6", seeds, weeks)
    tol = 0.005 * b2c
    rows = [("B6", b6c, b6r)]
    log(f"Guard on {len(seeds)} fresh scenarios: B2 {b2c:.1f}/week, recovery {b2r:.2f} wk; "
        f"B6 {b6c:.1f}, {b6r:.2f} wk; cost limit {b2c + tol:.1f}")
    for lab, a in cands.items():
        c, r = score(netw, "U", seeds, weeks, uvae, a)
        rows.append((lab, c, r))
        log(f"Guard: {lab} cost {c:.1f}, recovery {r:.2f} wk")
    feas = sorted([x for x in rows if x[1] <= b2c + tol and x[2] <= b6r + 1e-9], key=lambda x: (x[2], x[1]))
    pick = feas[0] if feas else rows[0]
    return {"chosen": pick[0], "use_drl": pick[0] != "B6", "b2": {"cost": b2c, "rec": b2r}, "tol": tol,
            "seeds": [seeds[0], seeds[-1]], "weeks": weeks,
            "table": [{"cand": a, "cost": round(b, 2), "rec": round(c, 3),
                       "feasible": b <= b2c + tol and c <= b6r + 1e-9} for a, b, c in rows]}


def adapt(netw, uvae, universal_path, out_dir, finetune_seconds=900, guard_seeds=range(42000, 42012),
          weeks=300, log=print):
    """Zero-shot candidate, optional fine-tune on this company (lower learning rate, same objective), then guard."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    base = load_actors(universal_path)
    cands = {"zero-shot": base}
    if finetune_seconds > 0:
        tr = Trainer([netw], uvae, n_envs=4, weeks=weeks, lr=1e-4, lr_c=3e-4, seed=7, train_seeds=(0, 280))
        tr.actors.load_state_dict(base.state_dict())
        log(f"Fine-tuning on this network for {finetune_seconds // 60} min ...")
        t0 = time.time()
        tr.run(out / "finetune", finetune_seconds, ckpt_every=10_000,
               log=lambda s: log(f"[{time.time() - t0:5.0f}s] " + s) if '"it": ' in s and int(s.split('"it": ')[1].split(",")[0]) % 25 == 0 else None)
        ft = copy.deepcopy(tr.actors).eval()
        torch.save(ft.state_dict(), out / "actors_finetuned.pt")
        cands["fine-tuned"] = ft
    res = guard(netw, cands, uvae, list(guard_seeds), weeks, log=log)
    res["paths"] = {"zero-shot": str(universal_path), "fine-tuned": str(out / "actors_finetuned.pt")}
    res["mode"] = "universal"
    return res
