# Copied unchanged from the paper code (v12_src/triad/recovery_cost.py), import path adapted.
"""v11 recovery cost (design claude/v11-design.md, section 3.1). New file, 5 Dec 2026.

For every ELIGIBLE disruption cluster k - exactly the clusters core.recovery_weeks scores with its defaults, as
Pipeline.metrics and recovery_censored call it: onset - REC_BASE_WIN >= VAE_WARMUP (100) and onset + REC_HORIZON <
weeks - a small state machine charges the recovery time week by week, from what is known at that week:

    band_k = median(y[o_k - 12 : o_k]) * (1 + REC_TOL) + 1e-6          (known at week o_k)
    week t with o_k <= t < o_k + 52, while the cluster is WAIT or IMPACTED:
        y_t >  band_k:  C += 1 + s;  s = 0;  status = IMPACTED
        y_t <= band_k:  s += 1;  if IMPACTED and s == REC_SUSTAIN (4): status = RECOVERED (no more cost)
        t == o_k + 51 and still IMPACTED:  C += s;  status = DONE        (censored)

Over its window a cluster's charges add up to its recovery weeks: the week the first 4-week in-band streak after the
impact starts, counted from the onset, if it recovers; 52 if it is censored; 0 if the signal never left the band.
That is what rec_elig averages. test_recovery_cost.py checks it against core.recovery_weeks.

y is the recovery signal of the evaluation: the retailer's backlog for serial chains (Env._rec_signal).
"""
import numpy as np

from ...sim import core as C

WAIT, IMPACTED, RECOVERED, DONE = 0, 1, 2, 3
N_CRIT = 6                                   # numbers the centralised critic gets (design 3.2)


def eligible(onset, weeks, warmup=C.VAE_WARMUP):
    """The rule core.recovery_weeks uses to decide which clusters it scores."""
    return onset - C.REC_BASE_WIN >= warmup and onset + C.REC_HORIZON < weeks


class RecoveryCost:
    """One episode: feed y_0, y_1, ... with step(); each call returns the cost C_{t+1} charged in that week."""

    def __init__(self, onsets, weeks, warmup=C.VAE_WARMUP):
        self.clusters = [{"o": int(o), "band": None, "st": WAIT, "s": 0, "paid": 0.0}
                         for o in sorted(set(onsets)) if eligible(o, weeks, warmup)]
        self.y = []
        self.total = 0.0

    def step(self, y_t):
        y_t = float(y_t)
        t = len(self.y)
        self.y.append(y_t)
        c = 0.0
        for k in self.clusters:
            o = k["o"]
            if not (o <= t < o + C.REC_HORIZON) or k["st"] in (RECOVERED, DONE):
                continue
            if k["band"] is None:
                k["band"] = float(np.median(self.y[o - C.REC_BASE_WIN:o])) * (1.0 + C.REC_TOL) + 1e-6
            if y_t > k["band"]:
                pay = 1.0 + k["s"]
                c += pay; k["paid"] += pay
                k["s"], k["st"] = 0, IMPACTED
            else:
                k["s"] += 1
                if k["st"] == IMPACTED and k["s"] == C.REC_SUSTAIN:
                    k["st"] = RECOVERED
            if t == o + C.REC_HORIZON - 1 and k["st"] == IMPACTED:
                c += k["s"]; k["paid"] += k["s"]
                k["st"] = DONE
        self.total += c
        return c

    def critic_features(self, mean_demand):
        """6 numbers describing the machine after the week just played (design 3.2), for the critic only:
        for the most recent cluster whose window is still open - open (0/1), impacted (0/1), weeks since onset / 52,
        s / 4, (y_t - band) / mean weekly demand clipped to [-1, 5] - and the uncharged weeks of all open clusters / 52."""
        t = len(self.y) - 1
        op = [k for k in self.clusters
              if k["o"] <= t < k["o"] + C.REC_HORIZON - 1 and k["st"] in (WAIT, IMPACTED)]
        if not op:
            return [0.0] * N_CRIT
        k = max(op, key=lambda q: q["o"])
        gap = (self.y[-1] - k["band"]) / max(float(mean_demand), 1e-6)
        return [1.0,
                1.0 if k["st"] == IMPACTED else 0.0,
                (t + 1 - k["o"]) / C.REC_HORIZON,
                k["s"] / C.REC_SUSTAIN,
                float(np.clip(gap, -1.0, 5.0)),
                sum(q["s"] for q in op) / C.REC_HORIZON]


def series_cost(y, onsets, weeks=None, warmup=C.VAE_WARMUP):
    """Whole series at once (base-stock runs, tests): (weekly costs, the finished machine)."""
    rc = RecoveryCost(onsets, len(y) if weeks is None else weeks, warmup)
    return np.array([rc.step(v) for v in y]), rc


