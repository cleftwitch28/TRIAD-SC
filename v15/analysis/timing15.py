"""Decision time per simulated week (one CPU core) and training time of the 30 residual policies -> results/timing.json."""
import os, time, json, sys, glob, numpy as np, torch
V15 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, V15)
from simlib import *
import happo15 as H, eval15 as E
torch.set_num_threads(1); out = {"b6": {}, "drl": {}}
for name in ("serial_m5", "grid_m5", "willems_m5"):
    T = Topo(name); r = E.rule_of(name); wm = H.WM(name); run = H.Runner(T, wm, r); bank = Bank(T, [41000]); sc = np.arange(1)
    d = torch.load(f"{V15}/drl/drl_{name}_s3.pt", weights_only=False); A = H.load_actors(d["ckpts"][-1][1])
    run.play(bank, sc, A, False); t = time.perf_counter()
    for _ in range(5): run.play(bank, sc, A, False)
    out["drl"][name] = (time.perf_counter() - t) / 5 / W * 1e3
    P = E.policies(T, r); Sim(bank, sc, **P["B6"]).run(); t = time.perf_counter()
    for _ in range(200): Sim(bank, sc, **P["B6"]).run()
    out["b6"][name] = (time.perf_counter() - t) / 200 / W * 1e6
    print(name, f"learned {out['drl'][name]:.2f} ms/week, B6 {out['b6'][name]:.1f} us/week", flush=True)
tr = {}
for f in sorted(glob.glob(f"{V15}/drl/drl_*.pt")):
    p = f.split("drl_")[1].rsplit("_s", 1)[0]; tr.setdefault(p, []).append(torch.load(f, weights_only=False)["seconds"])
res = dict(train_min={p: float(np.mean(v) / 60) for p, v in tr.items()}, train_core_hours=float(sum(map(sum, tr.values())) / 3600),
           b6_us=", ".join(f"{k.split('_')[0]} {v:.0f} us" for k, v in out["b6"].items()), drl_ms=", ".join(f"{k.split('_')[0]} {v:.2f} ms" for k, v in out["drl"].items()), raw=out)
json.dump(res, open(f"{V15}/results/timing.json", "w"), indent=1); print(res["b6_us"], "|", res["drl_ms"])
