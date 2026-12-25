"""B6 and the residual policy in the package simulator, written independently of sim.c, against the batched version."""
import sys, json, numpy as np, torch
from simlib import *
import eval15 as E, happo15 as H
def b6_ref(T, r, bank, j, orders_log, delta=None):
    """Policy closure for Pipeline.rollout: reads only the package's state."""
    P = E.policies(T, r)["B6"]; S = P["S"]; y = []; serial = T.p.serial
    def f(state, *a):
        t = a[-1]
        if serial: ip_ = [C.inventory_position(state[i], state[i - 1]["backlog"] if i else 0.0) for i in range(3)]; yy = state[2]["backlog"]
        else: ip_ = [N.net_inventory_position(state, T.p.topo, k) for k in range(T.n)]; yy = sum(state["cust_backlog"].values())
        if t > 0: y.append(yy)
        p = bank.wp[j, t]; trig = t >= 9 and y[t - 1] > P["ck"] * float(np.median(y[t - 9:t - 1])) + 1e-6; out = []
        for k in range(T.n):
            lev = S[k] + (P["aw"] * T.unit[k] * p if p > 0 and P["wm"][k] else 0.0); q = max(0.0, lev - ip_[k])
            if trig and P["cm"][k]: q += P["ca"] * T.unit[k]
            d = 0.0 if delta is None else delta[t, k] * T.unit[k]; out.append(float(min(60, max(0, int(round(q + d))))))
        orders_log.append(out); return out
    return f
torch.set_num_threads(1); worst = {}
for name in ("serial_m5", "serial_fm", "grid_m5", "grid_fm", "willems_m5", "willems_fm"):
    T = Topo(name); r = E.rule_of(name); b = Bank(T, range(40000, 40006)); sc = np.arange(6); s = Sim(b, sc, **E.policies(T, r)["B6"]); c = s.run(); w = 0
    for j, sd in enumerate(b.seeds):
        log = []; _, _, recs = T.p.rollout(sd, r["B2"], sched=T.p.schedule(sd, allowed=C.TRAIN_MECHANISMS), policy=b6_ref(T, r, b, j, log)); w = max(w, abs(np.mean([q["Total_Cost"] for q in recs[100:]]) - c[j]), abs(np.array([T.p.retail_backlog(q) for q in recs]) - s.y[j]).max())
    worst[name] = w
print("B6, 36 episodes, largest difference in cost or backlog:", {k: f"{v:.1e}" for k, v in worst.items()})
if len(sys.argv) > 1:
    name, f, it = sys.argv[1], sys.argv[2], int(sys.argv[3]); T = Topo(name); r = E.rule_of(name); wm = H.WM(name); run = H.Runner(T, wm, r); b = Bank(T, range(40000, 40004)); sc = np.arange(4); A = H.load_actors(dict(torch.load(f, weights_only=False)["ckpts"])[it])
    # corrections recomputed from the package's own feature records
    o = run.play(b, sc, A, False); lg = []; import types
    for j, sd in enumerate(b.seeds):
        dl = np.zeros((W, T.n)); X = np.zeros((W, T.n, 11)); hist = np.zeros((12, T.n, 11)); hist[:, :, 0] = 20.0; h = [hist]
        # iterate: corrections of week t depend on records up to t-1, so rebuild them week by week from repeated prefixes
        y = None
        base = b6_ref(T, r, b, j, [])
        class Dl:                                  # lazily computed corrections
            def __getitem__(s_, key):
                t, k = key
                if k == 0:
                    rows = REC[-1] if REC else None
                    if rows is not None: h[0] = np.concatenate([h[0][1:], rows[None]])
                    z = wm(((np.log1p(np.maximum(h[0], 0)) - wm.mu) / wm.sd).astype(np.float32).transpose(1, 0, 2)); x = torch.cat([z, torch.tensor([[b.wp[j, t], b.wa[j, t]]] * T.n, dtype=torch.float32)], 1)
                    with torch.no_grad(): s_.d = [int(A[m](x[m:m + 1]).argmax()) - 4 for m in range(T.n)]
                return s_.d[k]
        REC = []; orig = N.step_net
        def spy(net, topo, t, demand, orders, sched=None):
            prev = list(net["inv"]); net, rec = orig(net, topo, t, demand, orders, sched=sched); rows = np.zeros((T.n, 11))
            for k in range(T.n):
                seen = demand[k] if k in topo.retail else sum(N.split_order(orders[c_], topo.suppliers[c_])[k] for c_ in topo.customers[k]); sl = [0.0] * 4
                for key in ([("ext", k)] if k in topo.top else [(q, k) for q in topo.suppliers[k]]):
                    for w_, q in net["pipe"][key]: sl[min(max(int(w_) - t, 1), 4) - 1] += q
                rows[k] = [rec["Inventory"][k], rec["Backlog"][k], seen] + sl + [orders[k], rec["Arrived"][k], max(orders[k] - sl[3], 0), abs(rec["Inventory"][k] - prev[k])]
            REC.append(rows); return net, rec
        N.step_net = spy; import triad.net as TN; TN.step_net = spy
        _, _, recs = T.p.rollout(sd, r["B2"], sched=T.p.schedule(sd, allowed=C.TRAIN_MECHANISMS), policy=b6_ref(T, r, b, j, [], Dl())); TN.step_net = orig
        lg.append(abs(np.mean([q["Total_Cost"] for q in recs[100:]]) - o["cost"][j]))
    print(name, "residual policy, 4 episodes, cost difference to the batched run:", [f"{v:.1e}" for v in lg])
