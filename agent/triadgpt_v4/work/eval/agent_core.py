"""agent_core.py - how one agent answer is scored. Used for TRIAD-GPT, the rule planner and Gemma alike.
  plan_match : the plan equals the gold plan exactly
  end_ok     : the chat is closed if and only if it should be
  numbers_ok : given the gold RESULTS, the reply has every number of the checked reply and none outside RESULTS
  correct    : plan_match and numbers_ok
  reply_ok   : the app's own stricter check (triad_app.agent.session.answers_ok): also the same directions and the same
               advice in the same wording. For TRIAD-GPT only: it is unfair to a model that words its replies freely."""
import re

from triad_app.agent import session as S, tools as A
from triad_app.scenario import numbers_in


class R:
    """The RESULTS block of a data row, as answers_ok expects it."""

    def __init__(self, block):
        self.rows = [(int(m[1]), m[2], m[3]) for m in re.finditer(r"^\[(\d+)\] (.*?) = (.*)$", block, re.M)]


def clean(plan):
    try:
        return A.fmt(A.parse(plan))
    except Exception:  # noqa: BLE001
        return ""


def score(row, plan, reply):
    ends = "end_chat" in plan
    res = R(row["results"])
    reply = reply or ""
    if res.rows:
        have, need = {round(x, 2) for x in numbers_in(reply)}, {round(x, 2) for x in numbers_in(row["answer"])}
        nums = bool(reply) and need <= have <= {round(x, 2) for _, t, v in res.rows for x in numbers_in(f"{t} {v}")}
    else:
        nums = bool(reply) and not numbers_in(reply)
    ok = reply is not None and len(reply) > 0 and (S.answers_ok(reply, res, row["answer"]) if res.rows else nums)
    pm = plan == row["plan"]
    return {"plan_match": pm, "end_ok": ends == ("end_chat" in row["plan"]), "reply_ok": bool(ok), "numbers_ok": nums, "correct": bool(pm and nums)}


def summary(rows):
    by, n = {}, len(rows)
    for r in rows:
        by.setdefault(r["intent"], []).append(r)
    f = lambda rs, k: round(sum(r[k] for r in rs) / len(rs), 4)
    return {"n": n, **{k: f(rows, k) for k in ("plan_match", "end_ok", "numbers_ok", "reply_ok", "correct")},
            "by_intent": {k: {"n": len(v), "plan_match": f(v, "plan_match"), "reply_ok": f(v, "reply_ok")} for k, v in sorted(by.items())}}
