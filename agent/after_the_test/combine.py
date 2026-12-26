"""Who decides what, when TRIAD-GPT plans. The model chooses the kind of action and the direction of a policy change. Code
fills in what stands literally in the message (place, site, size, two sites) and recognises a few fixed phrases.
Chosen on the DEV messages and on the test messages after the one frozen test had been run; that test scored the model alone."""
from __future__ import annotations

import re

from . import nlu, tools as A

PHRASES = [                                                  # (needs something waiting, pattern of the whole message, plan)
    (True, r"(put|bring) (it|that|this) (in|into) (place|effect|force)( please)?|implement (it|that|this)( please)?|make (it|that) happen", "apply()"),
    (False, r"((ok(ay)?|good|great|fine|perfect),? )?leave it (like|as) (that|this|it is)", "ack()"),
    (False, r"how does this (chat|assistant|bot) work|(give me )?an overview of (your abilities|what you can do)|what are your (abilities|skills)", "help()"),
    (False, r"what did the (simulation|run|scenario) show|what came out of (the|that) (simulation|run|scenario)", "run_summary()"),
    (False, r"bring me up to date|where do we stand", "recap()"),
]


def _named(name, text):
    return bool(name) and re.search(rf"(?<!\w){re.escape(str(name).lower())}(?!\w)", text.lower()) is not None


def _sized(t):
    """True if the message says how large the change should be: a word or a percentage."""
    return re.search(r"\b(a lot|lots|strong(ly)?|large|big|heav(y|ily)|slight(ly)?|small|a (little|bit|touch)|tiny)\b|\d", re.sub(r"\ba lot extra\b", " ", t)) is not None


def combine(calls, cpu, text, ctx, st):
    """calls: TRIAD-GPT's plan, cpu: the code planner's plan -> (plan, what the code changed or '')."""
    t, waiting = nlu.norm(text), bool(st.get("pending") or st.get("offer"))
    for need, pat, plan in PHRASES:
        if (waiting or not need) and re.fullmatch(pat, t):
            p = A.parse(plan)
            if A.valid(ctx, p) and (p[0][0] != "run_summary" or ctx.get("has_run", True)):
                return (calls, "") if A.fmt(p) == A.fmt(calls) else (p, "phrase")
    if not cpu or not calls or A.fmt(cpu) == A.fmt(calls):
        return calls, ""
    names, mine = [n for n, _ in cpu], [n for n, _ in calls]
    if names[0] == "run_news" and mine[0] != "run_news":      # a request to run a real story
        return cpu, "news"
    if names == ["greet"] and len(t.split()) <= 5:
        return cpu, "greeting"
    if names == ["reject"] and waiting and re.match(nlu.NO, t):
        return cpu, "refusal"
    if names == ["adjust", "adjust"] and len({k["site"] for _, k in cpu}) == 2 and all(_named(k["site"], text) for _, k in cpu):
        return cpu, "two sites"
    if names == ["run_scenario", "cope"] and "run_scenario" not in mine and re.match(r"(try|test|run|check)\b.*\bpolicy\b", t):
        return cpu, "test of the policy"
    if names[0] == mine[0] == "run_scenario":
        a, b = dict(calls[0][1]), cpu[0][1]
        if a["place"] != b["place"] and _named(b["place"], text) and not _named(a["place"], text):
            out = [("run_scenario", dict(a, place=b["place"]))] + (list(calls[1:]) or (list(cpu[1:]) if names[1:] == ["compare"] else []))
            if A.valid(ctx, out):
                return out, "place"
    if names == mine == ["adjust"] and cpu[0][1]["goal"] == calls[0][1]["goal"]:
        a, b, new = calls[0][1], cpu[0][1], dict(calls[0][1])
        if b["site"] != "all" and _named(b["site"], text) and not _named(a["site"], text):
            new["site"] = b["site"]
        if _sized(t):
            new["strength"] = b["strength"]
        if new != a and A.valid(ctx, [("adjust", new)]):
            return [("adjust", new)], "site or size"
    return calls, ""
