"""Phase 2 data for TRIAD-GPT (agent1 -> agent2): live news, and extra practice where agent1 was weak on DEV.
  python -m triad_app.agent.gen_phase2 --split train --records 90 --out DIR
news   : questions about the live news, running a story, and "yes" to the offer that follows. Stories are made up from
         templates and each company's own places, so no real headline is learned as a fact.
focus  : the generator of phase 1 with more two-step messages, scenario requests and "cope" questions, and with 6 to 40
         scenarios behind each check (phase 1 always had 8 in training, so that number was learned by heart)."""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np

from . import answers as AN, gen_agent as GG, session as SS, tools as A
from .phrases4 import NEWS, RUN_NEWS

COUNTS = (6, 10, 12, 16, 20, 24, 32, 40)
FOCUS = {"cope": 4, "cope_p": 1.5, "runcope": 5, "runcope_ev": 3, "runcmp": 4, "two": 3, "run": 4, "run_pl": 2.5, "run_ev": 1.5, "runany": 1.5, "none": 4, "smaller": 1.5, "bigger": 1, "need_recovery": 1.2,
         "need_cost": .6, "need_fill": .6, "yes_offer": 2, "clarify": 1, "opinion": 4, "value": 1.5, "value_p": 1, "sure": 1.2, "why": .8, "recap": .6, "end": .8}
OUT = ("Reuters", "Splash247", "gCaptain", "The Loadstar", "Hellenic Shipping News", "FreightWaves", "GDELT", "BBC News", "Al Jazeera", "Maritime Executive")
T = {   # event -> headline templates; the last two of each list are kept for dev
 "flood": ["Flooding closes roads around {p}", "Heavy rain floods warehouses in {p}", "{p} declares emergency as river bursts its banks", "Floodwater halts trucks near {p}", "Severe floods hit {p}, {k} dead", "Flash floods cut rail link to {p}", "{p}: water still rising after {k} days of rain", "Factories shut in {p} as floods spread"],
 "port_congestion": ["Dockworkers strike halts terminals at {p}", "Ships queue for {k} days at {p}", "{p} congestion worsens as volumes surge", "Container backlog builds up at {p}", "Terminal closure slows cargo at {p}", "{p}: {c} ships a day in the last week, against {d} before", "Crane failure stops loading in {p}", "Waiting times jump at {p}"],
 "attack": ["Two vessels struck by projectiles near {p}", "Tanker attacked off {p}", "Drone attack damages container ship at {p}", "{k} ships hit near {p} this week", "Missile lands close to merchant ship in {p}", "Carriers avoid {p} after new attack", "Bulk carrier on fire after strike near {p}", "Armed boats fire on cargo ship at {p}"],
 "earthquake": ["Magnitude {m} earthquake shakes {p}", "Strong quake damages buildings in {p}", "Earthquake stops factories in {p}", "{p} counts damage after {m} quake", "Aftershocks continue in {p}", "Quake near {p} cuts power to plants", "Deadly earthquake strikes {p}", "Tremor of {m} closes airport in {p}"],
 "cyclone": ["Cyclone makes landfall near {p}", "{p} port shut as typhoon approaches", "Storm tears roofs off warehouses in {p}", "Hurricane winds batter {p}", "Cyclone kills {k} in {p}", "Typhoon knocks out power across {p}", "Storm surge swamps docks at {p}", "{p} cleans up after category {k} storm"],
 "conflict": ["Fighting spreads to {p}", "Explosions reported in {p}", "Shelling hits industrial area of {p}", "Troops enter {p}", "{k} killed in clashes in {p}", "Air strikes near {p} halt freight", "Missile strike hits depot in {p}", "Fighting closes the main road to {p}"],
 "demand_surge": ["Shoppers rush to stock up in {p}", "Panic buying empties shelves in {p}", "Orders jump {c}% in {p} before the holidays", "{p} retailers report record demand", "Heatwave sends sales soaring in {p}", "Demand doubles in {p} within {k} weeks", "Buyers in {p} queue for hours", "Sales surge in {p}"]}
WATCH = ["Threat of new attacks near {p}, says security firm", "{p} on alert as storm forms offshore", "Unions at {p} announce strike vote", "Analysts warn of trouble at {p}", "{p} could face delays next month", "Talks over {p} dispute continue"]
YES = ["Yes", "yes please", "ok run it", "Sure", "Go ahead", "yes, do that", "ok", "Do it", "yep", "Please do", "Yes run it", "alright, go on"]
WHICH = {"1": ["first", "top"], "2": ["second"], "3": ["third"]}


def company(split, idx):
    from .. import scenario as SC, worldmodel as WM
    from ..ask import gen_ask as GA
    from ..drl.universal import generator as GEN
    rng = np.random.default_rng(GG.SEED[split] * 1_000_000 + idx)
    netw = GEN.prepare(GA.named_company(rng, split, idx), quick=True)
    wm = WM.fit(netw, seeds=range(8), weeks=260, epochs=6, log=lambda *_: None)
    return netw, wm, SC.CompanyKG(netw), rng


def make_news(split, idx, n_q):
    from .. import scenario as SC
    netw, wm, kg, rng = company(split, idx); pick = lambda a: a[int(rng.integers(len(a)))]
    ents = [nm for n, nm in kg.entities().items() if not n.startswith("node:")]; good = [(e, p) for e in SC.EVENT_TYPES for p in ents if kg.resolve(e, p, .5)]
    sp = lambda lst: [t for i, t in enumerate(lst) if (i % 7 == 3) == (split != "train")]          # every seventh wording is for dev only
    recs = {}

    def play(e, p, s=.6):
        if (e, p, s) not in recs: recs[(e, p, s)] = SC.run(netw, wm, kg, e, p, severity=s)
        return recs[(e, p, s)]

    def story(ongoing):
        e, p = pick(good); t = T[e][:6] if split == "train" else T[e][6:]
        hour = f"2026-{int(rng.integers(1, 13)):02d}-{int(rng.integers(1, 28)):02d}T{int(rng.integers(0, 24)):02d}:{int(rng.integers(0, 60)):02d}:00+00:00"
        title = (pick(t) if ongoing else pick(WATCH[:4] if split == "train" else WATCH[4:])).format(p=p, k=int(rng.integers(2, 60)), c=int(rng.integers(3, 60)), d=int(rng.integers(40, 95)), m=round(float(rng.uniform(5, 7.9)), 1))
        return {"title": title, "source": "IMF PortWatch" if "ships a day" in title else pick(OUT), "time": hour, "event_type": e, "entity": p, "status": "ongoing" if ongoing else "watch",
                "how": "a long-running drop" if e == "port_congestion" and rng.random() < .3 else "headline"}

    def env_for(st, rec, got):
        return dict(netw=netw, kg=kg, lab=None, rec=rec, names=list(netw.names), news=lambda: got, run=lambda e, p, s: play(e, p, s), run_story=lambda x: play(x["event_type"], x["entity"]))
    out, seen, tries = [], set(), 0
    while len(out) < n_q and tries < n_q * 5:
        tries += 1
        st, rec = SS.new_state(), play(*pick(good)) if rng.random() < .5 else None
        act = [story(True) for _ in range(int(rng.choice([0, 1, 1, 2, 3, 5])))]; got = {"items": act + [story(False) for _ in range(int(rng.choice([0, 0, 1, 2])))], "recent": int(rng.integers(12, 900)), "days": 3, "on": rng.random() > .06,
              "newest": f"2026-{int(rng.integers(1, 13)):02d}-{int(rng.integers(1, 28)):02d}T{int(rng.integers(0, 24)):02d}:{int(rng.integers(0, 60)):02d}:00+00:00"}
        kind = str(rng.choice(["news", "run_news", "news_yes", "news_no", "made_up"], p=[.44, .34, .1, .04, .08]))
        if kind != "news" and (kind != "run_news" or rng.random() < .7):      # the news was shown just before
            R0, _, _ = A.execute([("news", {})], st, env_for(st, rec, got)); st["last"], st["last_rows"] = R0.calls, R0.parts
        if kind == "news":
            text, calls = pick(sp(NEWS)), [("news", {})]
            if rng.random() < .2: st["last"] = [pick([("next_step", {}), ("recommend", {"priority": "balanced"}), ("greet", {}), ("cope", {"policy": "current"})])]
        elif kind == "run_news":
            t = pick(sp(RUN_NEWS)); k = str(pick([1, 1, 2, 2, 3, 3, 4, 5])) if "{n}" in t else "2" if "second" in t else "1"
            if "{n}" not in t and rng.random() < .15 and "first" in t: k = pick(["2", "3"]); t = t.replace("first", WHICH[k][0])
            text, calls = t.format(n=k), [("run_news", {"item": k})]
        elif kind in ("news_yes", "news_no"):
            text, calls = (pick(YES), [("apply", {})]) if kind == "news_yes" else (pick(["No", "no thanks", "Not now", "leave it", "No, not needed"]), [("reject", {})])
        else:
            text, calls = pick(["Run a made-up disruption instead", "ok, a made up one then", "Run any disruption", "Try a random event instead", "Not the news, just any disruption", "Give me a made-up scenario"]), [("run_scenario", {"event": "any", "place": "any", "severity": "0.6"})]
        text = GG.noise(text, rng, split); ctx = SS.context(netw, kg, rec, st, text)
        if not A.valid(ctx, calls): continue
        user, plan = SS.prompt(ctx, rec, st, text), A.fmt(calls)
        env = env_for(st, rec, got); st2 = dict(st)
        if kind == "news_yes" and st["offer"] and len(st["offer"]) > 1: st2["offer"] = st["offer"][:1]      # the policy check needs the lab; it is practised in `focus`
        R, _, _ = A.execute(calls, st2, env); row = {"user": user, "text": text, "plan": plan, "results": R.block(), "answer": AN.reply(R.calls, R.parts), "intent": kind, "tool": calls[0][0], "family": 0, "split": split, "rec": idx}
        if (user, plan, row["results"]) in seen: continue
        seen.add((user, plan, row["results"]))
        if split != "train": row["ctx"] = {k: ctx[k] for k in ("sites", "policies", "entities", "events", "numbers", "last", "has_run")}; row["pending"] = False; row["offer"] = bool(st["offer"])
        out.append(row)
    return out


def make_focus(split, idx, n_q):
    GG.W.clear(); GG.W.update(FOCUS); GG.SEEDS["train"] = int(np.random.default_rng(77_000 + idx).choice(COUNTS))
    return GG.make(split, idx, n_q)


def _job(a):
    import torch
    torch.set_num_threads(1)
    f, split, idx, n = a
    try:
        return f, (make_news if f == "news" else make_focus)(split, idx, n)
    except Exception as e:  # noqa: BLE001
        print(f, idx, "skipped:", type(e).__name__, e, flush=True); return f, []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=["train", "dev"], required=True); ap.add_argument("--records", type=int, default=90); ap.add_argument("--news_q", type=int, default=20)
    ap.add_argument("--focus_q", type=int, default=30); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    base = 5000 if a.split == "train" else 500                       # companies that phase 1 did not use
    jobs = [("news", a.split, base + i, a.news_q) for i in range(a.records)] + ([("focus", a.split, base + 1000 + i, a.focus_q) for i in range(a.records)] if a.split == "train" else [])
    fh = {k: open(os.path.join(a.out, f"{k}_{a.split}.jsonl"), "w", encoding="utf-8", newline="\n") for k in {j[0] for j in jobs}}; n = 0
    with mp.get_context("spawn").Pool(os.cpu_count()) as p:
        for i, (f, rows) in enumerate(p.imap_unordered(_job, jobs)):
            for r in rows: fh[f].write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
            fh[f].flush()
            if (i + 1) % 10 == 0: print(f"{i + 1}/{len(jobs)} companies, {n} examples", flush=True)


if __name__ == "__main__":
    main()
