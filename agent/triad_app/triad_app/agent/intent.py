"""A small intent model for the planner that runs without TRIAD-GPT: logistic regression on words, word pairs and letter
groups, trained by train_intent.py on the training split only (wordings 0-3 and the extra ones). It needs numpy alone.
Names are replaced by placeholders first, so it works for any company; the arguments are then read from the message."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

FILE = Path(__file__).with_name("intent_model.npz")


def delex(text, sites, ents):
    from .nlu import THANKS, norm
    t = " " + norm(text) + " "
    t = re.sub(rf"^ (ok(ay)?|great|good|{THANKS})\b[ ,.]*(but |and |now )?(?=\w+ \w+ \w+)", " ", t)
    names = sorted({x.lower() for x in list(sites) + list(ents)} | {s.lower().rsplit(" ", 1)[0] for s in sites if " " in s} | {s.lower().split()[0] for s in sites}, key=len, reverse=True)
    for n in names:
        if len(n) > 2:
            t = re.sub(rf"(?<!\w){re.escape(norm(n))}(?!\w)", " locx ", t)
    t = re.sub(r"\b(my|our|your) (own |new )?policy\b", " polx mypol ", t)
    t = re.sub(r"\b(b[256]|drl)\b", r" polx \1 ", t)
    t = re.sub(r"\b\d+(\.\d+)?\b ?%?", " numx ", t)
    return re.sub(r"\s+", " ", t).strip()


def feats(t, pending, last):                      # pending: "0" nothing waits, "1" a change, "2" an offer; then "r" if a run exists
    w = re.findall(r"[a-z0-9_]+", t)
    pending, run = pending[0], pending[1:]
    out = {f"P{pending}", f"L{last}", f"R{run}"}
    s = ["^"] + w + ["$"]
    out |= {f"P{pending}:{x}" for x in w[:3]} | ({f"short:{t}", f"L{last}:short"} if len(w) < 4 else set())
    out |= {"w:" + x for x in w} | {f"b:{a} {b}" for a, b in zip(s, s[1:])} | {f"t:{a} {b} {c}" for a, b, c in zip(s, s[1:], s[2:])}
    for x in w:
        y = f"<{x}>"
        out |= {"c:" + y[i:i + n] for n in (3, 4, 5) for i in range(len(y) - n + 1)}
    return out


@lru_cache(1)
def _model():
    if not FILE.exists():
        return None
    d = np.load(FILE)
    return {k: i for i, k in enumerate(str(d["vocab"]).split("\n"))}, str(d["labels"]).split("\n"), d["W"].astype(np.float32), d["b"].astype(np.float32)


def classify(text, sites, ents, pending, last):
    """-> (label, probability), or (None, 0) if the model file is missing"""
    m = _model()
    if not m:
        return None, 0.0
    vocab, labels, W, b = m
    ix = [vocab[f] for f in feats(delex(text, sites, ents), pending, last) if f in vocab]
    z = W[:, ix].sum(1) / max(1, len(ix)) ** .5 + b
    p = np.exp(z - z.max()); p /= p.sum()
    i = int(p.argmax())
    return labels[i], float(p[i])


def label(plan, intent, last):
    """The class of a training example: the plan without the arguments that are read from the message."""
    if intent in ("smaller", "bigger", "num_follow", "site_follow", "harder", "milder", "mine_b6"):
        return intent
    if intent == "follow":
        return "follow_metric:" + plan[0][1]["metric"] if plan[0][0] == "compare" else "follow_site"
    n, k = plan[0]
    if len(plan) == 2 and plan[1][0] == "cope":
        return "runcope"
    if len(plan) == 2 and plan[0][0] == "adjust":
        return "two"
    if len(plan) == 2:
        return "runcmp:" + plan[1][1]["metric"]
    arg = {"explain": "topic", "adjust": "goal", "optimise": "metric", "recommend": "priority", "compare": "metric", "best_policy": "metric", "what_if": "param", "open_page": "page", "show_view": "view", "set_size": "setting", "value": "metric"}.get(n)
    return f"{n}:{k[arg]}" if arg else n


def fill(lab, text, ctx, st):
    """Label -> calls, reading sites, policies, numbers and sizes from the message. None if something needed is absent."""
    from . import nlu, tools as A
    from ..ask import tools as T
    n, _, arg = lab.partition(":")
    t, sites, pols, last = nlu.norm(text), list(ctx["sites"]), list(ctx["policies"]), ctx.get("last") or []
    ps, site = nlu.policies_in(t, pols), nlu.find_site(t, sites)
    nums = [float(x) for x in re.findall(r"(?<![a-z\d])\d+(?:\.\d+)?", t)]
    lk = dict(last[-1][1]) if last else {}
    if n in ("smaller", "bigger"):
        adj = next((k for m, k in reversed(last) if m == "adjust"), None)
        step = {"smaller": {"large": "medium"}, "bigger": {"small": "medium"}}[n]
        return adj and [("adjust", dict(adj, strength=step.get(adj["strength"], "small" if n == "smaller" else "large")))]
    if n in ("num_follow", "site_follow"):
        adj = next((k for m, k in reversed(last) if m == "adjust"), None)
        by = next((x for x in nums if 1 <= x <= 60), None)
        if not adj or "stock" not in adj["goal"] or (by is None if n == "num_follow" else site is None):
            return None
        return [("adjust", dict(adj, strength=f"{by:g}") if n == "num_follow" else dict(adj, site=site))]
    if n in ("harder", "milder"):
        return [("what_if", {"param": "severity", "value": "0.9" if n == "harder" else "0.3"})]
    if n == "mine_b6":
        return [("weigh", {"a": "MY", "b": "B6"})] if "MY" in pols else [("weigh", {"a": "B6", "b": "B2"})]
    if n == "follow_metric":
        return [("compare", dict(lk, metric=arg))] if last and last[-1][0] == "compare" else [("best_policy", {"metric": arg})] if last and last[-1][0] == "best_policy" else None
    if n == "follow_site":
        return [("lookup_node", {"node": site, "policy": lk.get("policy", "B6")})] if site else None
    if n == "adjust":
        arg = _direction(arg, t)
        by = next((x for x in nums if 1 <= x <= 60), None) if "stock" in arg else None
        if by is not None:
            u, d = bool(re.search(rf"\b({MOREW})\b", t)), bool(re.search(rf"\b({LESSW})\b", t))
            arg = "more_stock" if u and not d else "less_stock" if d and not u else arg
            return [("adjust", {"goal": arg, "strength": f"{by:g}", "site": site or "all"})]
        return [("adjust", {"goal": arg, "strength": size(t), "site": site if site and "stock" in arg else "all"})]
    if n == "optimise":
        return [("optimise", {"metric": arg, "max_cost": max_cost(text, t, dict(ctx, numbers=nums))})]
    if n in ("weigh", "compare"):
        two = [p for p in ps if n == "compare" or p != "DRL"]
        if not two:
            return None
        if len(two) == 1:
            two.append("B6" if two[0] != "B6" else "B2")
        a, b = two[:2]
        if n == "weigh" and re.search(r"(suggest|recommend|use|have|switch from|move from) (\w+ )?(b\d|my policy) (and not|not|to|instead)|from (b\d|my policy) to|to .* from (b\d|my policy)", t) and not re.search(r"\bto (b\d|my policy) from\b", t):
            a, b = b, a
        return [(n, dict({"metric": arg} if n == "compare" else {}, a=a, b=b))]
    named = next((p for p in ps if p != "MY"), None)            # "my policy", "this policy" and no name all mean the current one
    if n == "cope":
        return [("cope", {"policy": named or "current"})]
    if n == "value":
        return [("value", {"metric": arg, "policy": named or "current"})]
    if n == "set_size":
        v = next((x for x in nums if x == int(x) and 0 <= x <= 30), None)
        return None if v is None else [("set_size", {"setting": arg, "value": f"{int(v)}"})]
    if n == "two":
        at = sorted({s: min(i for i in (t.find(s.lower()), t.find(s.lower().split()[0])) if i >= 0) for s in sites if s.lower() in t or s.lower().split()[0] in t}.items(), key=lambda x: x[1])
        if len(at) < 2:
            return None
        a, b = at[0][0], at[1][0]
        head = t[:at[1][1]]
        if re.search(r"\b(more|raise|increase|up|too little|not enough|add|build)\b", head) and not re.search(r"\b(less|fewer|cut|reduce|lower|trim|down|too much|from|shift|move|take)\b", head):
            a, b = b, a
        return [("adjust", {"goal": "less_stock", "strength": "medium", "site": a}), ("adjust", {"goal": "more_stock", "strength": "medium", "site": b})]
    if n in ("run_scenario", "runcmp", "runcope"):
        ev, pl = nlu.pick("event", t), nlu.find_place(t, ctx["entities"])
        pl = pl or next((e for e in ctx["entities"] if e.lower() == str(ctx.get("city", {}).get(site, "")).lower()), None)
        if n == "runcmp" and not (ev and pl):
            return None
        ev, pl = ev or "any", pl or "any"
        s = next((x for x in nums if 0 < x <= 1), 0.9 if re.search(r"severe|huge|massive|major|terrible", t) else 0.3 if re.search(r"mild|minor|light", t) else 0.6)
        out = [("run_scenario", {"event": ev, "place": pl, "severity": f"{s:g}" if s != 1 else "1.0"})]
        if n == "runcope":
            out.append(("cope", {"policy": "current"}))
        if n == "runcmp":
            if len(ps) < 2:
                return None
            out.append(("compare", {"metric": arg, "a": ps[0], "b": ps[1]}))
        return out
    if n == "what_if":
        lo, hi = T.PARAMS[arg]
        v = next((x for x in nums if lo <= x <= hi), None)
        return None if v is None else [("what_if", {"param": arg, "value": f"{int(v)}" if arg in ("lead_weeks", "duration") else f"{v:g}"})]
    if n == "lookup_node":
        return [(n, {"node": site, "policy": ps[0] if ps else "MY" if "MY" in pols else "B6"})] if site else None
    if n == "highlight":
        return [(n, {"node": site})] if site else None
    if n == "run_news":
        o = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "fifth": 5, "latest": 1, "top": 1}
        k = next((o[w] for w in t.split() if w in o), None) or next((int(x) for x in nums if 1 <= x <= 5), 1)
        said = {w for w in t.split() if len(w) > 4} - {"story", "simulate", "number", "policy", "headline", "scenario"}
        for i, x in enumerate(st.get("news") or []):            # "the hormuz story"
            if said & set(re.findall(r"[a-z]{5,}", f"{x['title']} {x['entity']}".lower())):
                k = i + 1
                break
        out = [("run_news", {"item": str(k)})]
        return out + [("cope", {"policy": "current"})]
    if n in ("apply", "reject") and not st.get("pending") and not st.get("offer"):
        return [("ack", {})] if n == "apply" else None
    key = {"explain": "topic", "recommend": "priority", "best_policy": "metric", "open_page": "page", "show_view": "view"}.get(n)
    return [(n, {key: arg} if key else {})]


UP = r"under ?-?stock\w*|under ?-?react\w*|not enough|insufficient|too (little|few|small|low|thin|lean|weak|soft|timid|passive|slow|mild|cautious)|run(ning)? (out|dry|low)|nearly empty"
DOWN = r"over ?-?stock\w*|over ?-?react\w*|over ?-?full|overshoot\w*|excess\w*|too (much|many|big|high|large|strong|aggressive|jumpy|harsh|nervous|full|thick)|so much"
MOREW = r"more|raise|increase|bump|plus|higher|add|extra|boost|grow|up|lift|on top"
LESSW = r"less|fewer|reduce|decrease|cut|minus|lower|slash|shrink|drop|down|trim|off|shave|reduction"
PAIR = {"less_stock": "more_stock", "weaker_warning": "stronger_warning", "weaker_catch_up": "stronger_catch_up"}


def _direction(goal, t):
    """Never read a plain "too little" as a wish for less: such words decide the direction, the model only the subject."""
    up, down = bool(re.search(rf"\b({UP})\b", t)), bool(re.search(rf"\b({DOWN})\b", t))
    if up == down:
        return goal
    return next((b if up else a for a, b in PAIR.items() if goal in (a, b)), goal)


def size(t):
    s = re.sub(r"\b(too|so|as|how) (much|many|far|big|strong(ly)?|large)\b", " ", t)
    s = re.sub(r"\bhalf (of )?(the|my|our) time\b|\b(do not|don'?t|dont|not) (\w+ ){0,4}much\b", " ", s)
    if re.search(r"\b(slight(ly)?|a little|little bit|a bit|small|tiny|marginal(ly)?|somewhat)\b", s):
        return "small"
    return "large" if re.search(r"\b(a lot|much|far|way|big|huge|large|drastic(ally)?|strongly|significant(ly)?|heavily|double|half|halve)\b", s) else "medium"


def max_cost(text, t, ctx):
    from . import tools as A
    nums = ctx["numbers"]
    m = next((f"{n:g}" for n in nums if n <= 50), None) if re.search(r"%|percent|more than|at most|within|up to|cost", text.lower()) else None
    if m is None:
        m = "0" if re.search(r"without (spending|costing|extra|raising|more|any)|same cost|no extra", t) else "none" if re.search(r"whatever|any cost|at all costs|no matter|don'?t care (about|what)", t) else "2"
    return m if m in dict(A.slots(dict(ctx, last=[]))["optimise"])["max_cost"] else "2"
