"""One chat: state, planning (TRIAD-GPT if installed, else the rules), execution, checked reply, ending."""
from __future__ import annotations

import re
import time

from ..ask import tools as T
from ..scenario import EVENT_TYPES, numbers_in
from . import answers, nlu, tools as A
from .combine import combine


KEEP = ("why", "sure", "simplify", "clarify", "sorry", "recap", "greet", "ack", "help", "none", "open_page", "show_view", "highlight")


def new_state():
    return {"policy": None, "pending": None, "ended": False, "last": [], "last_rows": [], "offer": None, "turns": 0}


def context(netw, kg, rec, st, text=""):
    pols = list(rec["policies"]) if rec else ["B2", "B5", "B6"]
    if st.get("policy") and "MY" not in pols:
        pols.append("MY")
    ents = [nm for n, nm in kg.entities().items() if not n.startswith("node:")]
    return {"sites": list(netw.names), "policies": pols, "entities": list(dict.fromkeys(ents)), "events": list(EVENT_TYPES),
            "city": {n: c for n, c in zip(netw.names, netw.company.nodes["city"])},
            "numbers": [f"{x:g}" for x in dict.fromkeys(numbers_in(text)) if x >= 0], "last": st["last"], "has_run": bool(rec)}


def prompt(ctx, rec, st, text):
    """What TRIAD-GPT sees. Kept short: the model reads 1,024 tokens at most."""
    import json
    ev = "none yet"
    if rec:
        sc = rec["scenario"]; ev = f"{sc['event_type'].replace('_', ' ')} at {sc['entity']}, onset week {sc['onset']}"
    pend, off = st.get("pending"), st.get("offer")
    return (f"SITES: {json.dumps(ctx['sites'], ensure_ascii=False)}\nPLACES: {json.dumps(ctx['entities'], ensure_ascii=False)}\n"
            f"POLICIES: {json.dumps(ctx['policies'])}\nEVENT: {ev}\n"
            f"WAITING: {'a tested change, ' + pend['asked'] if pend else 'an offer, ' + A.fmt(off) if off else 'nothing'}\nLAST: {A.fmt(st['last']) if st['last'] else 'nothing'}\n"
            f"USER: {text}")


def turn(text, st, env, model=None):
    """Answer one message. env as in tools.execute, plus netw and kg. model: agent.llm.Model or None."""
    t0, text = time.time(), (text or "").strip()[:600]
    if st["ended"]:
        return {"reply": "This chat has ended. Start a new one to continue.", "ended": True, "steps": [], "cards": [], "actions": [], "plan": "", "by": "code", "writer": "code", "pending": False, "offer": False, "has_policy": bool(st["policy"]), "seconds": 0.0}
    ctx = context(env["netw"], env["kg"], env.get("rec"), st, text)
    by, plan_ids = "CPU planner", None
    if nlu.ends_chat(text, bool(st["pending"] or st.get("offer"))):              # certain cases never depend on the model
        calls = [("end_chat", {})]
    else:
        calls = None
        cpu = nlu.plan(text, ctx, st) if model else []
        if cpu and cpu[0][0] in A.NEWS and not getattr(model, "news", False):     # agent1 was not trained on the news
            calls = cpu
        elif model:
            try:
                user = prompt(ctx, env.get("rec"), st, text)
                calls, plan_ids = model.plan(user, ctx); by = "TRIAD-GPT"
                calls, why = combine(calls, cpu, text, ctx, st)   # code fills in what stands literally in the message
                if why:
                    by, plan_ids = "TRIAD-GPT and code", model.tok.encode(f"PLAN: {A.fmt(calls)}\nRESULTS:")
                elif any(n in ("end_chat", "apply", "reset") for n, _ in calls) and calls != cpu:   # closing the chat or changing the policy needs both planners
                    calls, by, plan_ids = cpu, "CPU planner", None
            except Exception as e:  # noqa: BLE001
                calls, by = None, f"CPU planner (TRIAD-GPT: {type(e).__name__})"
        if not calls or not A.valid(ctx, calls):
            calls, plan_ids = nlu.plan(text, ctx, st), None
            if not A.valid(ctx, calls):
                calls = [("none", {})]
    R, cards, acts = A.execute(calls, st, env)
    reply, writer = answers.reply(R.calls, R.parts), "code"
    if model and plan_ids is not None and R.rows:
        try:
            out = model.write(user, plan_ids, R.block())
            if out and answers_ok(out, R, reply):
                reply, writer = out, "TRIAD-GPT"
        except Exception:  # noqa: BLE001
            pass
    if R.calls[-1][0] not in KEEP:                            # "why?" after "why?" still means the result before it
        st["last"], st["last_rows"] = R.calls, R.parts
    st["turns"] += 1
    return {"reply": reply, "plan": A.fmt(calls), "steps": [{"n": i, "text": t, "value": v} for i, t, v in R.rows], "cards": cards, "actions": acts,
            "ended": st["ended"], "pending": bool(st["pending"]), "offer": bool(st.get("offer")), "has_policy": bool(st["policy"]), "by": by, "writer": writer, "seconds": round(time.time() - t0, 2)}


def answers_ok(text, R, gold):
    """A model reply is shown only if it uses no number outside RESULTS and leaves out none that the checked reply has,
    and if it gives the same advice."""
    ok = {round(x, 2) for _, t, v in R.rows for x in numbers_in(f"{t} {v}")}
    have, need = [round(x, 2) for x in numbers_in(text)], {round(x, 2) for x in numbers_in(gold)}
    neg = lambda s: ("would not do this" in s, "keep the current policy" in s, "I would apply it" in s)
    words = lambda s: (s.count("lower"), s.count("higher"), s.count("sooner"), s.count("later"))
    w = lambda s: set(re.findall(r"[a-z]{4,}", s.lower()))
    said, gw, src = w(text), w(gold), w(gold) | w(R.block() if hasattr(R, "block") else " ".join(f"{t} {v}" for _, t, v in R.rows))
    if not gw or len(said & gw) < .6 * len(gw) or len(said & src) < .8 * len(said):      # it must say what the checked reply says
        return False
    return all(x in ok for x in have) and need <= set(have) and neg(text) == neg(gold) and words(text) == words(gold)
