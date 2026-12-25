"""Error analysis of the confirmation run: every eligible disruption of the confirmation scenarios, its kind, span and
severity, and its recovery time under B2, B6 and the learned policy (from the saved cluster arrays)."""
import os, sys, json, numpy as np
V15 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, V15)
from simlib import *
import eval15 as E
RES = os.path.join(V15, "results")
def clusters_of(bank):
    """Per scenario, per cluster: (onset, span, kind, max severity, top flag) in the order of bank.on."""
    T = bank.T; top = set(k for k in range(T.n) if T.top[k]); out = []
    for sc in bank.sched:
        spans = C.event_clusters(sc, W); rows = []
        for a, b in spans:
            ev = [e for e in sc.events if a <= e.onset < b]; mech = {e.mechanism for e in ev}
            kind = "outage" if mech == {"supplier_outage"} else "spike" if mech == {"demand_spike"} else "delay" if mech == {"transport_delay"} else "mixed"
            sev = max(e.severity for e in ev); at_top = any(e.mechanism == "supplier_outage" and (T.p.serial or e.target in top) for e in ev)
            rows.append((a, b - a, kind, sev, at_top, len(ev)))
        out.append(rows)
    return out
def table(name, R=None, n=None, seeds=None):
    T = Topo(name); fm = T.p.fm is not None
    seeds = seeds or list(range(54000, 54500 if fm else 55000)); bank = Bank(T, seeds); meta = clusters_of(bank)
    if R is None:
        z = np.load(f"{RES}/confirm_{name}.npz"); R = {k.split("__")[0]: None for k in z.files}; R = {k: z[f"{k}__clusters"] for k in R if f"{k}__clusters" in z.files}
    rows = []
    for j, m in enumerate(meta):
        for i, (a, span, kind, sev, top, ne) in enumerate(m):
            r2 = R["B2"][j, i]
            if r2 < 0: continue
            d = dict(scen=j, onset=a, span=span, kind=kind, sev=sev, top=top, ne=ne, B2=r2, B6=R["B6"][j, i], B0=R["B0"][j, i], B5=R["B5"][j, i])
            dr = [R[k][j, i] for k in R if k.startswith("DRL")]
            if dr: d["DRL"] = float(np.mean(dr))
            rows.append(d)
    return rows
if __name__ == "__main__":
    out = {}
    for name in E.PIPES:
        rows = table(name); out[name] = rows
        r2 = np.array([r["B2"] for r in rows]); r6 = np.array([r["B6"] for r in rows]); k = np.array([r["kind"] for r in rows]); sp = np.array([r["span"] for r in rows])
        print(name, len(rows), "clusters; B2 >= 11:", (r2 >= 11).mean().round(3), "B6 >= 11:", (r6 >= 11).mean().round(3), "B6 slower:", (r6 > r2).mean().round(3), "B6 = 52:", (r6 >= 52).sum(), flush=True)
    json.dump(out, open(f"{RES}/clusters_v15.json", "w"))
