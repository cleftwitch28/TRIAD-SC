"""Replies written by code from the RESULTS. They are the training targets of TRIAD-GPT and the app's safety net."""
import re

from ..ask import gen_ask as GA
from . import talk as TK

INTENT = {"explain_alarm": "alarm", "compare": "compare", "best_policy": "best", "lookup_node": "node", "cause_path": "cause", "rule": "rule", "what_if": "whatif"}
HELLO = "Hello. I can suggest an ordering policy, test your own ideas about it and show what they gain and cost. What matters most to you: cost, fast recovery or a balance?"
HELP = ("You can tell me what you think of the policy, for example that it holds too much stock, and I will test it. You can also ask for the best "
        "policy for a goal, run a disruption, ask about a site or a result, or ask how TRIAD-SC works. Say thank you when you are done.")
ACK = "Good, then the policy stays as it is. Tell me if you want to test a change, run a disruption or look at a site."
NONE = "That is outside what I know. I can help with your ordering policy, with disruptions and with how TRIAD-SC works. If you are unsure where to go on, ask me for the next step."
PNAME = {"MY": "your policy"}


class _Sub:                                          # the rows of one call, renumbered from 1, as gen_ask.answer expects
    def __init__(self, rows):
        self.rows = [(i + 1, t, v) for i, (_, t, v) in enumerate(rows)]


def _and(x):
    a = x.split(", ")
    return x if len(a) < 2 or x.startswith("none") else ", ".join(a[:-1]) + " and " + a[-1]


def _cap(s):
    return s[0].upper() + s[1:]


def _diffs(v, ref):
    out = []
    for name, verb in (("cost", "is"), ("recovery time", "comes"), ("resilience loss", "is")):
        x = v[f"{name} against {ref}"]
        n = "recovery" if name == "recovery time" else name
        if x == "no change":
            out.append(f"{n} is the same")
        else:
            out.append(f"{n} {verb} {x.replace(', not certain', '')}" + (" (not certain)" if x.endswith("not certain") else ""))
    return f"Against {ref}, {out[0]}, {out[1]}, and {out[2]}."


def one(name, kw, rows):
    v = {t: x for _, t, x in rows}
    if "missing" in v:
        return "There is no run to look at yet. Say \"run a test disruption\" and I will pick one for you." if v["missing"].startswith("no scenario") else "There is nothing to look back at yet. Ask me for a recommendation or for the next step." if v["missing"].startswith("no result") else f"That cannot happen here: {v['missing']}. Shall I pick another disruption?" if "of that kind" in v["missing"] or "depends on a place" in v["missing"] else f"I could not run that: {v['missing']}."
    say = {"cope": TK.say_cope, "next_step": TK.say_next, "recap": TK.say_recap, "sure": TK.say_sure, "simplify": TK.say_simply, "run_summary": TK.say_summary, "value": TK.say_value, "clarify": TK.say_clarify}
    if name in say:
        return say[name](v)
    if name == "news":
        return TK.say_news(rows)
    if name == "run_news":
        return TK.say_run_news(v)
    if name == "why":
        return TK.say_why(rows)
    if name == "sorry":
        return TK.say_clarify(v, sorry=True)
    if name == "worst_site":
        return f"With {v['policy']}, {v['hardest hit site']} is hit hardest. Its backlog peaks at {v['its peak backlog']} units in week {v['in week']}. Next is {v['second']} with {v['its peak backlog ']} units."
    if name in INTENT:
        k = dict(kw)
        return re.sub(r"\bMY\b", "your policy", re.sub(r"\b1 weeks\b", "1 week", GA.answer(INTENT[name], _Sub(rows), k)))
    if name == "recommend":
        ref = "B2" if v["suggested policy"] == "B6" else "B6"
        who = PNAME.get(v["suggested policy"], v["suggested policy"])
        price = v["price of this choice"]
        s = f"For the {v['priority'].replace('mean ', '')}, I suggest {who}. " if not v["priority"].startswith("balance") else f"For a balance of cost and recovery, I suggest {who}. "
        return s + _diffs(v, ref) + (" I see no certain drawback." if price.startswith("none") else f" The price is that {price}.") + " Do you agree, or would you change something?"
    if name in ("adjust", "optimise", "set_size"):
        adv = v["advice"]
        if "change tested" not in v:
            return "I looked for a better setting and found none within that limit. I would keep the current policy."
        s = f"I tested this: {v['change tested']}. " + _diffs(v, "your policy" if "cost against your policy" in v else "B6")
        if "cost limit" in v:
            s += " On these fresh scenarios the cost is above your limit."
        if adv == "apply it":
            s += f" The gain on {_and(v['gains'])} is certain and no loss is, so I would apply it. Shall I?"
        elif adv.startswith("promising"):
            s += f" The gain on {_and(v['gains'])} is certain, but cost could rise by up to {v['cost could rise by up to']}. Shall I apply it?"
        elif adv.startswith("it depends"):
            s += f" So you gain on {_and(v['gains'])}, and lose on {_and(v['losses'])}."
            if "extra cost for each week of recovery saved" in v:
                s += f" Each week of recovery saved costs about {v['extra cost for each week of recovery saved']} more."
            s += " This depends on your priority. Shall I apply it?"
        elif adv.startswith("do not"):
            if name == "optimise":
                s = "The best setting I found did not hold up on fresh scenarios. " + s
            s += f" I would not do this: it is worse on {_and(v['losses'])}, and no gain is certain. I can still apply it if you want."
        else:
            s += " I see no clear gain, so I would keep the current policy."
        return s
    if name == "weigh":
        a, b = kw["a"], kw["b"]
        g, l = _and(v[f"gains of {a}"]), _and(v[f"losses of {a}"])
        s = _diffs(v, {"MY": "your policy"}.get(b, b)).replace("Against", f"I compared {PNAME.get(a, a)} with {PNAME.get(b, b)} on fresh scenarios. Against", 1)
        g0, l0 = g.startswith("none"), l.startswith("none")
        return s + (" I see no certain difference between them." if g0 and l0 else f" {_cap(PNAME.get(a, a))} gains on {g} and I see no certain loss." if l0
                    else f" {_cap(PNAME.get(a, a))} loses on {l}, and no gain is certain, so I would stay with {PNAME.get(b, b)}." if g0 else f" {_cap(PNAME.get(a, a))} gains on {g}, and loses on {l}, so it depends on your priority.")
    if name == "apply":
        return "There is no change waiting. Tell me what you would like to change." if v["applied"].startswith("nothing") else f"Done. Your policy now has: {v['applied']}. It appears as Your policy in the app. Say undo to go back to B6."
    if name == "reject":
        return "All right, I will not do that. Tell me what you would like instead." if v["dropped"] == "the offer" else "There was no change waiting." if v["dropped"].startswith("nothing") else f"All right, I dropped that change. You are still using {v['policy in use']}. What would you like to try instead?"
    if name == "reset":
        return "You had no changes, so B6 is in use." if v["removed"].startswith("nothing") else "Your changes are removed and B6 is in use again."
    if name == "run_scenario":
        n = str(v["lanes or sites hit"])
        s = (f"I picked {v['chosen for you']} for you. " if "chosen for you" in v else "") + f"I ran {'an' if v['event'][0] in 'aeiou' else 'a'} {v['event']}. It lasts {v['weeks it lasts']} weeks and hits {n} {'lane or site' if n == '1' else 'lanes or sites'}. Peak retail backlog is {v['B2: peak retail backlog']} with B2 and {v['B6: peak retail backlog']} with B6"
        return s + (f", and {v['MY: peak retail backlog']} with your policy." if "MY: peak retail backlog" in v else ".")
    if name == "explain":
        return rows[0][2]
    if name == "open_page":
        return f"I opened the {v['page opened']} page."
    if name == "show_view":
        return f"I switched to the {v['view opened']} view."
    if name == "highlight":
        return f"{v['site shown']} is highlighted, with every lane that serves it."
    if name == "end_chat":
        return "You are welcome. " + (f"Note that this change was not applied: {v['change not applied']}. " if "change not applied" in v else "") + "I am closing this chat now. Goodbye."
    return {"greet": HELLO, "help": HELP, "ack": ACK}.get(name, NONE)


def reply(calls, per_call_rows):
    if len(per_call_rows) == 2 and not per_call_rows[0]:
        calls, per_call_rows = calls[1:], per_call_rows[1:]                        # two adjustments judged as one
    if len(per_call_rows) == 2 and calls[1][0] == "cope":                         # the second reply gives the backlog
        a = one(calls[0][0], calls[0][1], per_call_rows[0])
        return a.split(" Peak retail backlog is")[0] + " " + one(calls[1][0], calls[1][1], per_call_rows[1])
    return " ".join(one(n, kw, rows) for (n, kw), rows in zip(calls, per_call_rows))  # a stopped plan has fewer parts
