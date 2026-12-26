"""Tests a change to the ordering policy on fresh scenarios and says what it gains and what it costs.

A custom policy ("MY") is B6 with other settings: its own base-stock levels S, warning order size a_w and catch-up
size a_c. Every candidate is played on the same scenarios as B2 and B6 (disruptions, warnings and demand as in the
paper), so the differences are paired. A difference is called clear only when its 95 % bootstrap interval excludes 0.
Seeds: SEARCH 47000.. to look for settings, CHECK 48000.. to judge them; none is used to tune B2, B5, B6 or the DRL.
"""
from __future__ import annotations

import threading

import numpy as np

from .. import engine as G

SEARCH, CHECK, WEEKS = tuple(range(47000, 47006)), tuple(range(48000, 48032)), 300
METRICS = ("cost", "rec_elig", "res_loss", "fill_rate")
STOCK = {"small": .05, "medium": .10, "large": .20}
WARN = {"small": 2, "medium": 4, "large": 6}
CATCH = {"small": 1, "medium": 2, "large": 4}
GOALS = {"less_stock": "lower stock targets", "more_stock": "higher stock targets",
         "stronger_warning": "bigger orders on a warning", "weaker_warning": "smaller orders on a warning",
         "stronger_catch_up": "bigger catch-up orders", "weaker_catch_up": "smaller catch-up orders"}


class Lab:
    """Scores policies for one prepared network; every rollout is cached."""

    def __init__(self, netw, seeds=CHECK, search=SEARCH, weeks=WEEKS):
        self.netw, self.seeds, self.search, self.weeks = netw, tuple(seeds), tuple(search), weeks
        self._b2, self._m, self._sch, self.lock = {}, {}, {}, threading.RLock()

    def base(self):
        return {"S": [float(x) for x in self.netw.S], "rule": _rule(self.netw.rule["B6"]), "changes": []}

    def _scen(self, s):
        if s not in self._sch:
            sch = G.schedule(self.netw, s, self.weeks)
            self._sch[s] = (sch, G.gen_warnings(sch, s, self.weeks))
            self._b2[s] = G.rollout(self.netw, s, self.weeks, G.make_policy(self.netw, "B2", self.netw.S), sched=sch)[2]
        return self._sch[s]

    def score(self, pol, seeds=None):
        """pol: 'B2' | 'B5' | 'B6' | a custom policy dict -> array (seeds, 4) of METRICS."""
        seeds = seeds or self.seeds
        if isinstance(pol, str):
            kind, S, rule = pol, self.netw.S, self.netw.rule.get(pol)
        else:
            kind, S, rule = "B6", np.array(pol["S"]), pol["rule"]
        sig = (kind, tuple(np.round(S, 6)), repr(rule))
        out = []
        with self.lock:
            for s in seeds:
                if (sig, s) not in self._m:
                    sch, warn = self._scen(s)
                    recs = self._b2[s] if kind == "B2" else G.rollout(
                        self.netw, s, self.weeks, G.make_policy(self.netw, kind, S, rule, warn), sched=sch)[2]
                    m = G.metrics(self.netw, recs, sch, self._b2[s])
                    self._m[(sig, s)] = [m[k] for k in METRICS]
                out.append(self._m[(sig, s)])
        return np.array(out)

    def against(self, pol, ref="B6", seeds=None):
        """Paired difference pol - ref, per metric: the mean, the 95 % interval and clear in {-1, 0, 1}."""
        a, b = self.score(pol, seeds), self.score(ref, seeds)          # ref may also be a custom policy
        d = a - b
        d[:, 0] = d[:, 0] / b[:, 0].mean() * 100                       # cost in % of the reference
        d[:, 2] = d[:, 2] / max(b[:, 2].mean(), 1e-9) * 100             # resilience loss in %
        d[:, 3] = d[:, 3] * 100                                         # fill rate in points
        idx = np.random.default_rng(2026).integers(0, len(d), (4000, len(d)))
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5], axis=0)
        return {k: {"d": float(d[:, i].mean()), "lo": float(lo[i]), "hi": float(hi[i]),
                    "clear": 1 if lo[i] > 1e-9 else -1 if hi[i] < -1e-9 else 0} for i, k in enumerate(METRICS)}

    # ------------------------------------------------------------------ changing the policy
    def change(self, cur, goal, strength="medium", site="all"):
        p = {"S": list(cur["S"]), "rule": dict(cur["rule"]), "changes": list(cur["changes"]), "new": []}
        names, r = self.netw.names, p["rule"]
        if goal in ("less_stock", "more_stock"):
            f = 1 + (STOCK[strength] if strength in STOCK else float(strength) / 100) * (1 if goal == "more_stock" else -1)
            ks = range(len(names)) if site == "all" else [names.index(site)]
            for k in ks:
                p["S"][k] *= f
            _note(p, f"stock targets {'up' if f > 1 else 'down'} {round(abs(f - 1) * 100, 1):g}% at " + ("every site" if site == "all" else site))
        elif goal.endswith("_warning"):
            old = r["a_w"]
            r["a_w"] = max(0, old + (WARN[strength] if strength in WARN else int(float(strength))) * (1 if goal.startswith("stronger") else -1))
            if r["a_w"] and not r["warn_nodes"]:
                r["warn_nodes"] = list(range(len(names)))
            _note(p, f"warning order size from {old} to {r['a_w']}")
        else:
            old = r["a_c"]
            r["a_c"] = max(0, old + (CATCH[strength] if strength in CATCH else int(float(strength))) * (1 if goal.startswith("stronger") else -1))
            if r["a_c"] and not r["catch_nodes"]:
                r["catch_nodes"] = list(range(len(names)))
            if r["a_c"] and r["k"] > 50:
                r["k"] = 1.05
            _note(p, f"catch-up order size from {old} to {r['a_c']}")
        return p

    def set_size(self, cur, setting, value):
        """Set the warning or the catch-up order size to a value."""
        old = cur["rule"]["a_w" if setting == "warning" else "a_c"]
        p = self.change(cur, ("stronger_" if value >= old else "weaker_") + setting, str(abs(value - old)))
        return p

    def optimise(self, cur, metric, limit):
        """Best setting on `metric` whose cost stays within `limit` % of the policy in use (None = no limit).
        Looks on the SEARCH scenarios; the caller judges the winner on the CHECK scenarios."""
        i = {"cost": 0, "recovery": 1, "res_loss": 2, "peak_backlog": 2, "fill_rate": 3}[metric]
        sg, ref = (-1 if metric == "fill_rate" else 1), self.score(cur, self.search)
        c0 = ref[:, 0].mean()
        best = None
        for f in (.85, .925, 1.0, 1.075, 1.15):
            for aw in sorted({max(0, cur["rule"]["a_w"] + x) for x in (-4, 0, 4)}):
                for ac in sorted({max(0, cur["rule"]["a_c"] + x) for x in (-1, 0, 2)}):
                    p = {"S": [x * f for x in cur["S"]], "rule": dict(cur["rule"], a_w=aw, a_c=ac), "changes": list(cur["changes"]), "new": []}
                    r = p["rule"]
                    if aw and not r["warn_nodes"]: r["warn_nodes"] = list(range(len(p["S"])))
                    if ac and not r["catch_nodes"]: r["catch_nodes"] = list(range(len(p["S"])))
                    if ac and r["k"] > 50: r["k"] = 1.05
                    m = self.score(p, self.search).mean(0)
                    dc = (m[0] - c0) / c0 * 100
                    if limit is not None and dc > limit:
                        continue
                    if metric == "cost" and m[1] > ref[:, 1].mean() + .5:      # cheaper, but not by recovering much later
                        continue
                    key = (sg * m[i], dc)
                    if best is None or key < best[0]:
                        best = (key, p, f, aw, ac)
        if best is None:
            return None
        _, p, f, aw, ac = best
        if f != 1:
            _note(p, f"stock targets {'up' if f > 1 else 'down'} {round(abs(f - 1) * 100, 1):g}% at every site")
        if aw != cur["rule"]["a_w"]:
            _note(p, f"warning order size from {cur['rule']['a_w']} to {aw}")
        if ac != cur["rule"]["a_c"]:
            _note(p, f"catch-up order size from {cur['rule']['a_c']} to {ac}")
        return p if p["new"] else None


def _note(p, text):
    """Record a change; two changes of the same setting become one, from its first to its last value."""
    p["new"].append(text)
    head = text.split(" from ")[0]
    old = next((c for c in p["changes"] if " from " in text and c.startswith(head + " from ")), None)
    if old:
        first, last = old.split(" from ")[1].split(" to ")[0], text.split(" to ")[-1]
        i = p["changes"].index(old)
        p["changes"][i:i + 1] = [] if first == last else [f"{head} from {first} to {last}"]
    else:
        p["changes"].append(text)


def _rule(r):
    r = dict(r)
    for k in ("warn_nodes", "catch_nodes"):
        r[k] = list(r.get(k) or [])
    r.setdefault("a_w", 0); r.setdefault("a_c", 0); r.setdefault("k", 99.0)
    return r


def verdict(d):
    """Gains, losses and advice from the paired differences to B6 (cost, recovery, resilience loss, fill rate)."""
    good = {"cost": -1, "rec_elig": -1, "res_loss": -1, "fill_rate": 1}
    # a clear but tiny difference is not worth a planner's attention
    floor = {"cost": .1, "rec_elig": .1, "res_loss": .5, "fill_rate": .05}
    gains = [k for k in METRICS if d[k]["clear"] == good[k] and abs(d[k]["d"]) >= floor[k]]
    losses = [k for k in METRICS if d[k]["clear"] == -good[k] and abs(d[k]["d"]) >= floor[k]]
    if losses and gains:
        advice = "it depends on your priority"
    elif losses:
        advice = "do not apply it"
    elif not gains:
        advice = "keep the current policy, no clear gain"
    elif d["cost"]["hi"] > 1.0:                    # the paper's 1 % cost margin is not met with confidence
        advice = "promising, but the cost could still rise"
    else:
        advice = "apply it"
    return gains, losses, advice
