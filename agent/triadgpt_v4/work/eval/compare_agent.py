"""compare_agent.py - criteria G1-G4 of AGENT_rule.md, paired by message; cluster bootstrap over companies.
Run: python compare_agent.py <triadgpt_preds.jsonl> <gemma_preds.jsonl>"""
import json
import math
import sys

import numpy as np

load = lambda p: {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}


def wilson_low(k, n, z=1.96):
    p = k / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def ci(a, b, recs, n_boot=10000, seed=2026):
    a, b, recs = np.asarray(a, float), np.asarray(b, float), np.asarray(recs)
    g, rng = [np.where(recs == r)[0] for r in np.unique(recs)], np.random.default_rng(seed)
    d = [(a[ix] - b[ix]).mean() for ix in (np.concatenate([g[j] for j in rng.integers(0, len(g), len(g))]) for _ in range(n_boot))]
    return float((a - b).mean()), [float(x) for x in np.percentile(d, [2.5, 97.5])]


def main(pt, pg):
    T, G = load(pt), load(pg)
    if set(T) != set(G) or any(T[i]["text"] != G[i]["text"] for i in T):
        sys.exit("STOP: the two runs do not cover the same messages")
    ids = sorted(T); recs = [T[i]["rec"] for i in ids]; n = len(ids)
    out = {"n": n, "companies": len(set(recs))}
    for k in ("plan_match", "correct", "end_ok", "numbers_ok"):
        t, g = [T[i][k] for i in ids], [G[i][k] for i in ids]
        d, c = ci(t, g, recs)
        out[k] = {"triadgpt": float(np.mean(t)), "gemma": float(np.mean(g)), "diff": d, "ci95": c}
    kn, ke = sum(T[i]["numbers_ok"] for i in ids), sum(T[i]["end_ok"] for i in ids)
    out["criteria"] = {"G1_plan_not_worse": out["plan_match"]["ci95"][0] > -.05, "G2_correct_not_worse": out["correct"]["ci95"][0] > -.05,
                       "G3_numbers": kn / n >= .97 and wilson_low(kn, n) >= .95, "G4_ending": ke / n >= .98 and wilson_low(ke, n) >= .96}
    out["ALL_PASS"] = all(out["criteria"].values())
    by = {}
    for i in ids:
        by.setdefault(T[i]["intent"], []).append(i)
    out["by_intent"] = {k: {"n": len(v), "plan_triadgpt": float(np.mean([T[i]["plan_match"] for i in v])), "plan_gemma": float(np.mean([G[i]["plan_match"] for i in v]))} for k, v in sorted(by.items())}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
