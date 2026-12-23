"""Random company networks for pretraining (Temizoz et al. 2024: train a generally capable agent over sampled
problem instances). Every network is a valid app Company: suppliers -> (plants/warehouses) -> retail, lead times,
Gamma + annual-season demand history, holding cost 1 and backlog cost 2-9. B2 and the B5/B6 rule are then fitted
with the app's own engine (quick settings), exactly as Prepare does for a real company."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ... import engine as G
from ...company import Company

ROLES = ("supplier", "plant", "warehouse", "retail")


def random_company(rng, idx=0, n_min=2, n_max=12):
    while True:
        L = int(rng.integers(2, 5))                                   # echelons 2..4
        n_total = int(rng.integers(max(n_min, L), n_max + 1))
        per = np.ones(L, int)
        for _ in range(n_total - L):
            per[rng.integers(0, L)] += 1
        if per[-1] > 5 or per[0] > 4:
            continue
        break
    nodes, ech = [], []
    for l in range(L):
        for j in range(per[l]):
            role = "supplier" if l == 0 else "retail" if l == L - 1 else ("plant" if l == 1 else "warehouse")
            k = len(nodes)
            nodes.append({"node_id": f"N{k}", "name": f"{role}-{k}", "role": role, "city": f"C{k}",
                          "region": f"R{k % 5}", "country": f"K{k % 3}", "lat": 0.0, "lon": 0.0,
                          "on_hand_units": 0.0, "supply_lead_weeks": int(rng.integers(1, 6))})
            ech.append(l)
    ech = np.array(ech)
    links = []
    for k in range(len(nodes)):
        if ech[k] == 0:
            continue
        ups = np.where(ech == ech[k] - 1)[0]
        m = 1 if len(ups) == 1 or rng.random() < 0.55 else 2
        for s in rng.choice(ups, size=min(m, len(ups)), replace=False):
            links.append({"from_id": nodes[s]["node_id"], "to_id": nodes[k]["node_id"],
                          "lead_time_weeks": int(rng.integers(1, 6)), "route_via": ""})
    have_cust = {l["from_id"] for l in links}
    for k in range(len(nodes)):                       # every non-retail node must serve someone
        if ech[k] < L - 1 and nodes[k]["node_id"] not in have_cust:
            downs = np.where(ech == ech[k] + 1)[0]
            c = int(rng.choice(downs))
            links.append({"from_id": nodes[k]["node_id"], "to_id": nodes[c]["node_id"],
                          "lead_time_weeks": int(rng.integers(1, 6)), "route_via": ""})
    nd, lk = pd.DataFrame(nodes), pd.DataFrame(links).drop_duplicates(["from_id", "to_id"]).reset_index(drop=True)
    demand = {}
    weeks = 104
    t = np.arange(weeks)
    for k in np.where(ech == L - 1)[0]:
        mean = float(np.exp(rng.uniform(np.log(15), np.log(600))))
        cv = float(rng.uniform(0.1, 0.6)); amp = float(rng.uniform(0, 0.4)); ph = float(rng.uniform(0, 2 * np.pi))
        base = mean * (1 + amp * np.sin(2 * np.pi * t / 52 + ph))
        sh = 1 / cv ** 2
        demand[int(k)] = rng.gamma(sh, np.maximum(base, 1e-6) / sh)
    comp = Company(name=f"gen{idx}", currency="units", holding_cost=1.0,
                   backlog_cost=float(rng.uniform(2, 9)), nodes=nd, links=lk, demand=demand)
    return comp


def prepare(comp, quick=True, log=lambda *_: None):
    """Network + B2 + B5/B6 rule, as Prepare in the app (quick: fewer seeds and sweeps)."""
    netw = G.build_network(comp)
    # starting stock: about two weeks of throughput (generated companies have no stock column of their own)
    netw.inv0 = [float(2 * x) for x in netw.throughput]
    if quick:
        G.tune_b2(netw, seeds=range(3), weeks=200, sweeps=1, grid=(0.7, 0.9, 1.1, 1.4), log=log)
        G.choose_rule(netw, seeds=range(41000, 41004), weeks=240, log=log)
    else:
        G.tune_b2(netw, log=log)
        G.choose_rule(netw, log=log)
    return netw


def make_pool(n, seed=0, quick=True):
    rng = np.random.default_rng(seed)
    return [prepare(random_company(rng, i), quick) for i in range(n)]
