"""Tool calls of the agent: the eight `ask` tools plus policy adjustment, scenarios, project knowledge, app control
and chat. A plan is one or two calls, "a(...); b(...)". Every argument comes from a closed list (`slots`), so the
planner cannot name a site, event or setting that does not exist. Code runs the plan and prints numbered RESULTS."""
from __future__ import annotations

from ..ask import tools as T
from . import talk as TK
from .kb import KB
from .policy_lab import GOALS, verdict

PRIORITY = ("cost", "recovery", "res_loss", "fill_rate", "balanced")
STRENGTH = ("small", "medium", "large")
LIMITS = ("0", "1", "2", "5", "10", "none")
OPT = ("cost", "recovery", "res_loss", "fill_rate")
SEV = ("0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0")
PAGES = {"company": "Company", "prepare": "Prepare", "signal": "Signal", "world": "World model", "decide": "Decisions",
         "outcome": "Outcomes", "report": "Report"}
VIEWS = {"flow": "Flow floor", "map": "Flat map", "globe": "Globe"}
EVENTS = ("flood", "port_congestion", "attack", "earthquake", "cyclone", "conflict", "demand_surge")
NEED_RUN = {"lookup_node", "compare", "best_policy", "explain_alarm", "cause_path", "rule", "what_if", "highlight", "run_summary", "worst_site"}
ANY = "any"
NEWS = ("news", "run_news")                             # answered by the CPU planner; TRIAD-GPT has not been trained on them yet
MNAME = {"cost": "cost", "rec_elig": "recovery time", "res_loss": "resilience loss", "fill_rate": "fill rate"}
UNIT = {"cost": "%", "rec_elig": " weeks", "res_loss": "%", "fill_rate": " points"}


def slots(ctx):
    """tool -> list of (argument, allowed values). ctx: sites, policies, entities, events, numbers (typed by the user)."""
    pol, num = list(ctx["policies"]), [str(x) for x in ctx.get("numbers", [])]
    sites = list(ctx["sites"])
    frac = [n for n in num if 0 < float(n) <= 1]
    sev = list(dict.fromkeys(list(SEV) + frac))
    grid = {p: [str(v) for v in g] for p, g in T.WHATIF_GRID.items()}
    for p, (lo, hi) in T.PARAMS.items():
        grid[p] = list(dict.fromkeys(grid[p] + [n for n in num if lo <= float(n) <= hi and (p in ("severity", "confidence") or float(n).is_integer())]))
    lim = list(dict.fromkeys(list(LIMITS) + [n for n in num if 0 <= float(n) <= 50]))
    return {
        "lookup_node": [("node", sites), ("policy", pol)],
        "compare": [("metric", list(T.METRICS)), ("a", pol), ("b", pol)],
        "best_policy": [("metric", list(T.METRICS))],
        "explain_alarm": [], "cause_path": [], "rule": [],
        "what_if": [("param", list(T.PARAMS)), ("value", grid)],
        "recommend": [("priority", list(PRIORITY))],
        "adjust": [("goal", list(GOALS)), ("strength", list(STRENGTH) + [n for n in dict.fromkeys(num) if 1 <= float(n) <= 60]), ("site", ["all"] + sites)],
        "optimise": [("metric", list(OPT)), ("max_cost", lim)],
        "weigh": [("a", [p for p in pol if p != "DRL"]), ("b", [p for p in pol if p != "DRL"])],
        "set_size": [("setting", ["warning", "catch_up"]), ("value", [n for n in dict.fromkeys(num) if float(n).is_integer() and 0 <= float(n) <= 30] or ["0"])],
        "apply": [], "reject": [], "reset": [],
        "run_scenario": [("event", list(ctx["events"]) + [ANY]), ("place", list(ctx["entities"]) + [ANY]), ("severity", sev)],
        "explain": [("topic", list(KB))],
        "open_page": [("page", list(PAGES))], "show_view": [("view", list(VIEWS))], "highlight": [("node", sites)],
        "cope": [("policy", pol + ["current"])], "value": [("metric", list(T.METRICS)), ("policy", pol + ["current"])],
        "next_step": [], "why": [], "sure": [], "simplify": [], "recap": [], "run_summary": [], "worst_site": [], "clarify": [], "sorry": [],
        "news": [], "run_news": [("item", ["1", "2", "3", "4", "5"])],
        "greet": [], "ack": [], "help": [], "end_chat": [], "none": [],
    }


def fmt(calls):
    return "; ".join(f"{n}(" + ", ".join(f"{k}={v}" for k, v in kw.items()) + ")" for n, kw in calls)


def parse(plan):
    return T.parse_plan(plan)


def valid(ctx, calls):
    sl = slots(ctx)
    for n, kw in calls:
        if n not in sl or [k for k, _ in sl[n]] != list(kw):
            return False
        for k, opts in sl[n]:
            if isinstance(opts, dict):
                opts = opts.get(kw["param"], [])
            if str(kw[k]) not in [str(o) for o in opts]:
                return False
        if n in ("compare", "weigh") and kw["a"] == kw["b"]:
            return False
    return 1 <= len(calls) <= 2


# ------------------------------------------------------------------ results
def _num(x, k):
    return f"{abs(x):.2f}".rstrip("0").rstrip(".") if k in ("rec_elig", "fill_rate") else f"{abs(x):.1f}"


def _word(k, v):
    if k == "rec_elig":
        return "sooner" if v < 0 else "later"
    return "lower" if v < 0 else "higher"


def diff_rows(R, d, ref="B6"):
    for k in ("cost", "rec_elig", "res_loss", "fill_rate"):
        n = _num(d[k]["d"], k)
        txt = "no change" if float(n) == 0 else f"{n}{UNIT[k]} {_word(k, d[k]['d'])}" + ("" if d[k]["clear"] else ", not certain")
        R.add(f"{MNAME[k]} against {ref}", txt)


def table(d):
    """The same differences with their intervals, for the card in the chat."""
    return [{"metric": MNAME[k], "unit": UNIT[k].strip(), "d": round(d[k]["d"], 2), "lo": round(d[k]["lo"], 2), "hi": round(d[k]["hi"], 2),
             "clear": d[k]["clear"], "good": (d[k]["clear"] * (1 if k == "fill_rate" else -1))} for k in ("cost", "rec_elig", "res_loss", "fill_rate")]


def _candidate(R, st, lab, pol, asked, lim=None):
    ref = "your policy" if st.get("policy") else "B6"          # a new idea is judged against the policy in use
    d = lab.against(pol, st.get("policy") or "B6")
    g, l, adv = verdict(d)
    R.add("change tested", "; ".join(pol["new"]))
    diff_rows(R, d, ref)
    if lim is not None and d["cost"]["d"] > lim + .05:
        R.add("cost limit", "exceeded on the fresh scenarios")
    if adv.startswith("promising"):
        R.add("cost could rise by up to", f"{d['cost']['hi']:.1f}%")
    if g and l and "cost" in l and d["rec_elig"]["clear"] < 0:
        R.add("extra cost for each week of recovery saved", f"{d['cost']['d'] / -d['rec_elig']['d']:.1f}%")
    R.add("gains", ", ".join(MNAME[k] for k in g) or "none that are certain")
    R.add("losses", ", ".join(MNAME[k] for k in l) or "none that are certain")
    R.add("advice", adv)
    st["pending"] = {"policy": pol, "asked": asked, "advice": adv}
    return {"kind": "proposal", "ref": ref, "changes": pol["new"], "table": table(d), "advice": adv, "n": len(lab.seeds), "gains": g, "losses": l}


def execute(calls, st, env):
    """Run a plan. st: the chat state (changed in place). env: rec, lab, netw, rerun(param, value), run(event, place,
    severity) -> record. Returns (Results, cards, actions)."""
    R, cards, acts = T.Results(), [], []
    R.parts = []                                    # the rows of each call, for the reply templates
    offer, st["offer"] = st.get("offer"), None
    env["had_offer"] = bool(offer)
    if calls == [("apply", {})] and offer and not st.get("pending"):      # "yes" to an offer of next_step
        calls = offer
    R.calls = calls
    two = [c for c in calls if c[0] == "adjust"]
    if len(two) == 2:                               # "less here, more there" is judged as one change
        p = env["lab"].change(st.get("policy") or env["lab"].base(), **two[0][1])
        n1 = p["new"]; p = env["lab"].change(p, **two[1][1]); p["new"] = n1 + p["new"]
        cards.append(_candidate(R, st, env["lab"], p, fmt(calls)))
        R.parts = [[], R.rows]
        return R, cards, acts
    for name, kw in calls:
        n0 = len(R.rows)
        go = _run_one(name, kw, R, st, env, cards, acts)
        R.parts.append(R.rows[n0:])
        if not go:
            break
    return R, cards, acts


def _run_one(name, kw, R, st, env, cards, acts):
    rec, lab = env.get("rec"), env.get("lab")
    if name in NEED_RUN and rec is None:
        R.add("missing", "no scenario has been run yet"); return False
    if name in ("lookup_node", "compare", "best_policy", "explain_alarm", "cause_path", "rule"):
        getattr(T, name)(rec, R, **kw)
    elif name == "what_if":
        T.what_if(rec, R, kw["param"], kw["value"], env["rerun"])
    elif name == "recommend":
        cards.append(_recommend(R, st, lab, kw["priority"]))
    elif name == "weigh":
        look = lambda p: st["policy"] if p == "MY" else p
        d = lab.against(look(kw["a"]), look(kw["b"]))
        diff_rows(R, d, "your policy" if kw["b"] == "MY" else kw["b"])
        good = {"cost": -1, "rec_elig": -1, "res_loss": -1, "fill_rate": 1}
        for t, sg in (("gains", 1), ("losses", -1)):
            R.add(f"{t} of {kw['a']}", ", ".join(MNAME[k] for k in good if d[k]["clear"] == sg * good[k]) or "none that are certain")
        cards.append({"kind": "weigh", "policy": kw["a"], "ref": kw["b"], "table": table(d), "n": len(lab.seeds)})
    elif name == "adjust":
        cur = st.get("policy") or lab.base()
        cards.append(_candidate(R, st, lab, lab.change(cur, **kw), fmt([(name, kw)])))
    elif name == "set_size":
        cards.append(_candidate(R, st, lab, lab.set_size(st.get("policy") or lab.base(), kw["setting"], int(float(kw["value"]))), fmt([(name, kw)])))
    elif name == "optimise":
        cur = st.get("policy") or lab.base()
        lim = None if kw["max_cost"] == "none" else float(kw["max_cost"])
        p = lab.optimise(cur, kw["metric"], lim)
        R.add("goal", f"best {T.METRICS[kw['metric']]}, cost " + ("without a limit" if lim is None else f"at most {lim:g}% above the policy in use"))
        if p is None:
            R.add("advice", "keep the current policy, no tested setting is better"); st["pending"] = None
        else:
            cards.append(_candidate(R, st, lab, p, fmt([(name, kw)]), lim))
    elif name == "apply":
        if not st.get("pending"):
            R.add("applied", "nothing, no change is waiting")
        else:
            st["policy"], st["against"] = st["pending"]["policy"], st["pending"]["advice"]
            st["pending"] = None
            R.add("applied", "; ".join(st["policy"]["changes"]) or "the same settings as B6"); R.add("name in the app", "Your policy")
            acts.append({"do": "policy_applied"})
    elif name == "reject":
        R.add("dropped", "; ".join(st["pending"]["policy"]["new"]) if st.get("pending") else "the offer" if env.get("had_offer") else "nothing was waiting")
        R.add("policy in use", "your policy" if st.get("policy") else "B6"); st["pending"] = None
    elif name == "reset":
        R.add("removed", "; ".join(st["policy"]["changes"]) if st.get("policy") else "nothing, you had no changes")
        R.add("policy in use", "B6"); st["policy"] = st["pending"] = None; acts.append({"do": "policy_applied"})
    elif name == "run_scenario":
        ev, pl = kw["event"], kw["place"]
        if ANY in (ev, pl):
            hit = _choose(env, st, ev, pl)
            if not hit:
                R.add("missing", "no lane or site of this network depends on a place where an event of that kind is possible" if ev != ANY else "no event of that kind reaches this place"); st["offer"] = [("run_scenario", {"event": ANY, "place": ANY, "severity": "0.6"})]; return False
            ev, pl = hit
            R.add("chosen for you", {(True, True): "the event and the place", (True, False): "the event", (False, True): "the place"}[(kw["event"] == ANY, kw["place"] == ANY)])
        kw = dict(kw, event=ev, place=pl)
        try:
            rec = env["rec"] = env["run"](kw["event"], kw["place"], float(kw["severity"]))
        except ValueError:
            R.add("missing", f"the knowledge graph links no lane or site to a {kw['event'].replace('_', ' ')} at {kw['place']}"); return False
        sc = rec["scenario"]
        R.add("event", f"{kw['event'].replace('_', ' ')} at {sc['entity']}, severity {round(sc['severity'], 2)}")
        R.add("weeks it lasts", sc["duration"]); R.add("lanes or sites hit", len(sc["effects"]))
        for p in ("B2", "B6") + (("MY",) if "MY" in rec["policies"] else ()):
            R.add(f"{p}: peak retail backlog", T.r1(rec["policies"][p]["metrics"]["peak_backlog"]))
        acts.append({"do": "record"})
    elif name == "cope":
        c = TK.cope(R, st, env, kw["policy"], table)
        if c: cards.append(c)
    elif name == "value":
        return TK.value(R, st, env, **kw)
    elif name in ("next_step", "recap", "sure", "clarify"):
        getattr(TK, name)(R, st, env)
    elif name == "sorry":
        TK.clarify(R, st, env)
    elif name in ("why", "simplify"):
        getattr(TK, name)(R, st)
    elif name == "run_summary":
        TK.run_summary(R, rec)
    elif name == "news":
        TK.news(R, st, env)
    elif name == "run_news":
        return TK.run_news(R, st, env, int(kw["item"]), acts)
    elif name == "worst_site":
        TK.worst_site(R, st, rec)
    elif name == "explain":
        R.add(KB[kw["topic"]][0], KB[kw["topic"]][1])
    elif name == "open_page":
        R.add("page opened", PAGES[kw["page"]]); acts.append({"do": "page", "page": kw["page"]})
    elif name == "show_view":
        R.add("view opened", VIEWS[kw["view"]]); acts.append({"do": "view", "view": kw["view"]})
    elif name == "highlight":
        R.add("site shown", kw["node"]); acts.append({"do": "highlight", "node": env["names"].index(kw["node"])})
    elif name == "end_chat":
        if st.get("pending"):
            R.add("change not applied", "; ".join(st["pending"]["policy"]["new"]))
        st["ended"] = True; acts.append({"do": "end"})
    return True


def _choose(env, st, ev, pl):
    """An event for "any": the one that hits most of the network and was not shown before in this chat."""
    kg, used, rec = env["kg"], st.setdefault("used", []), env.get("rec")
    seen = {tuple(x) for x in used} | ({(rec["scenario"]["event_type"], rec["scenario"]["entity"])} if rec else set())
    ents = [nm for n, nm in kg.entities().items() if not n.startswith("node:")] if pl == ANY else [pl]
    c = []
    for i, e in enumerate(EVENTS if ev == ANY else [ev]):
        for p in ents:
            n = len(kg.resolve(e, p, .6) or [])
            if n:
                c.append(((e, p) in seen, e in {x[0] for x in seen}, -n, i, p, e))
    if not c:
        return None
    *_, p, e = min(c)
    used.append([e, p])
    return e, p


def _recommend(R, st, lab, pr):
    pols = {"B2": "B2", "B5": "B5", "B6": "B6"}
    if st.get("policy"):
        pols["MY"] = st["policy"]
    M = {p: lab.score(x).mean(0) for p, x in pols.items()}
    lim = M["B2"][0] * 1.005
    if pr == "balanced":                            # the paper's rule: soonest recovery among policies near B2's cost
        ok = [p for p in M if M[p][0] <= lim] or list(M)
        best = min(ok, key=lambda p: M[p][1])
    else:
        i = {"cost": 0, "recovery": 1, "res_loss": 2, "fill_rate": 3}[pr]
        best = (max if pr == "fill_rate" else min)(M, key=lambda p: M[p][i])
    R.add("priority", "balance of cost and recovery" if pr == "balanced" else T.METRICS[pr])
    R.add("suggested policy", best)
    if best == "B6":
        d = lab.against("B6", "B2"); ref = "B2"
    else:
        d = lab.against(pols[best], "B6"); ref = "B6"
    diff_rows(R, d, ref)
    good = {"cost": -1, "rec_elig": -1, "res_loss": -1, "fill_rate": 1}
    loss = [MNAME[k] for k in good if d[k]["clear"] == -good[k]]
    R.add("price of this choice", (", ".join(loss) + " is worse") if len(loss) == 1 else (", ".join(loss) + " are worse") if loss else "none that is certain")
    return {"kind": "recommend", "policy": best, "ref": ref, "table": table(d), "n": len(lab.seeds)}
