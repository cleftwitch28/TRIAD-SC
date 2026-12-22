"""Version 15, step 1: the anchor B2 and the two rules B5 and B6 of every pipeline.
B0  one shared level (cost minimum of a sweep over integer levels, same scenarios as B2)
B2  one level per node, any integer from 0 to 14 weeks of the node's mean throughput; coordinate descent on mean cost over
    the 240 selection scenarios (seeds 280-319 and 60000-60199, trained mechanisms), two starting points
B5  level raised by a_w * p * unit_i while a warning of confidence p is active (unit_i = mean throughput / 10)
B6  B5 plus a_c * unit_i extra units in a week whose previous retail backlog exceeds k times its median over the 8 weeks before
Choice of (a_w, nodes) and then (a_c, k, nodes) on seeds 41000-41199: one sided 95% bound of the cost difference to B2 below
half the +1% margin, mean difference in resilience loss and in recovery time below 0, then the lowest recovery time."""
import sys, time, json
from simlib import *
AW, AC, CK = (1, 2, 4, 6, 8, 12), (0.5, 1, 2, 4, 8), (1.05, 1.5, 2.0, 3.0)
def boot(d, B=10000, seed=0):
    d = np.asarray(d, float); d = d[np.isfinite(d)]; rng = np.random.default_rng(seed); n = len(d); m = np.empty(B)
    for i in range(0, B, 500): m[i:i + 500] = d[rng.integers(0, n, (min(500, B - i), n))].mean(1)
    return dict(mean=float(d.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)), up95=float(np.percentile(m, 95)))
class Search:
    def __init__(self, T):
        self.T, self.bank, self.seen = T, Bank(T, list(range(280, 320)) + list(range(60000, 60200))), {}
    def cost(self, cands):
        ns = len(self.bank.seeds); new = [c for c in dict.fromkeys(map(tuple, cands)) if c not in self.seen]
        for i in range(0, len(new), 20):
            ch = np.array(new[i:i + 20], float); s = Sim(self.bank, np.tile(np.arange(ns), len(ch)), np.repeat(ch, ns, 0)); v = s.run().reshape(len(ch), ns).mean(1)
            self.seen.update({c: float(x) for c, x in zip(new[i:i + 20], v)})
        return np.array([self.seen[tuple(c)] for c in cands])
    def descend(self, x):
        x = [int(v) for v in x]; hi = np.maximum(12, np.ceil(14 * self.T.mu)).astype(int); v = float(self.cost([x])[0])
        for stp in ("coarse", "fine"):
            for sweep in range(12):
                ch = False
                for k in range(self.T.n):
                    g = list(range(0, hi[k] + 1, max(1, int(round(self.T.mu[k] / 2))))) if stp == "coarse" else list(range(max(0, x[k] - 6), min(hi[k], x[k] + 6) + 1))
                    c = [x[:k] + [int(a)] + x[k + 1:] for a in g]; r = self.cost(c); i = int(np.argmin(r))
                    if r[i] < v - 1e-9: x, v, ch = c[i], float(r[i]), True
                if not ch: break
        return x, v
if __name__ == "__main__":
    out = {}
    for name in sys.argv[1:] or ("serial_m5", "serial_fm", "grid_m5", "grid_fm", "willems_m5", "willems_fm"):
        t0 = time.time(); T = Topo(name); S = Search(T)
        r = S.cost([[s] * T.n for s in range(5, 151)]); s0 = 5 + int(np.argmin(r)); a = S.descend([s0] * T.n); b = S.descend(np.round(T.mu * (T.lead_in + 1)))
        B2, c2 = min((a, b), key=lambda z: z[1])
        old = json.load(open(f"{SRC}/baselines/main/{name}.json"))["B2"]["chosen"]["S"]
        H = Bank(T, range(41000, 41200)); base = dict(S=B2); nodes = {"ret": T.ret, "all": np.ones(T.n, np.int32)}
        def table(pols):
            e = evaluate(H, [base] + pols); m = 0.01 * e["cost"][0].mean(); rows = []
            for i in range(1, len(pols) + 1):
                dc = boot(e["cost"][i] - e["cost"][0]); rl = float((e["res_loss"][i] - e["res_loss"][0]).mean()); rc = float(np.nanmean(e["rec_elig"][i] - e["rec_elig"][0]))
                rows.append((dc["up95"] < m / 2 and rl < 0 and rc < 0, rc, rl, dc["mean"], dc["up95"] / m))
            return rows
        P5 = [(aw, nd) for aw in AW for nd in nodes]; R5 = table([dict(S=B2, aw=aw, wm=nodes[nd]) for aw, nd in P5]); ok = [i for i, z in enumerate(R5) if z[0]]
        i5 = min(ok, key=lambda i: R5[i][1]) if ok else None; aw, nw = P5[i5] if ok else (0, "ret")
        P6 = [(ac, k, nd) for ac in AC for k in CK for nd in nodes]; R6 = table([dict(S=B2, aw=aw, wm=nodes[nw], ca=ac, ck=k, cm=nodes[nd]) for ac, k, nd in P6]); ok6 = [i for i, z in enumerate(R6) if z[0]]
        i6 = min(ok6, key=lambda i: R6[i][1]) if ok6 else None; ac, k6, nc = P6[i6] if ok6 else (0, 9.0, "ret")
        out[name] = dict(B0=s0, B0_cost=float(r.min()), B2=B2, B2_cost=c2, other_start=max((a, b), key=lambda z: z[1]), old_B2=old, old_B2_cost=float(S.cost([old])[0]), mu=T.mu.round(3).tolist(), lead=T.lead_in.tolist(),
                         B5=dict(aw=aw, nodes=nw, stats=R5[i5] if ok else None), B6=dict(ac=ac, k=k6, nodes=nc, stats=R6[i6] if ok6 else None), n_ok=[len(ok), len(ok6)])
        o = out[name]; print(f"{name}: B0 {s0} ({r.min():.2f}); B2 {B2} ({c2:.2f}); other start {o['other_start'][1]:.2f}; old B2 {o['old_B2_cost']:.2f}\n   B5 a={aw} {nw}: {R5[i5] if ok else 'none qualifies'}\n   B6 a={ac} k={k6} {nc}: {R6[i6] if ok6 else 'none qualifies'}  [{len(ok)}/{len(P5)}, {len(ok6)}/{len(P6)} qualify]  {time.time()-t0:.0f} s", flush=True)
    json.dump(out, open(HERE + "/rules_v15.json", "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
