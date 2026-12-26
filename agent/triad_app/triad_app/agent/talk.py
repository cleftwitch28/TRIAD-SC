"""The conversational tools: what next, can it cope, why, are you sure, say it simply, where are we, and asking back when
a message is unclear. All facts come from the last results, the current run and the policy lab."""
from __future__ import annotations

from ..ask import tools as T

GOALWHY = {
 "more_stock": "More stock is a buffer. When supply stops, goods are still on hand, so the shortage is smaller and ends sooner. The price is holding cost in every week, also when nothing happens.",
 "less_stock": "Less stock saves holding cost in every week. But the buffer is thinner, so the shortage is deeper and lasts longer when supply stops.",
 "stronger_warning": "A bigger warning order brings goods in before the disruption arrives. It helps when the warning is right, and leaves extra stock to pay for when it is false.",
 "weaker_warning": "A smaller warning order avoids extra stock after a false warning. But fewer goods are on hand when a true warning is followed by a disruption.",
 "stronger_catch_up": "A bigger catch up order refills the chain faster once customers are waiting. If it is too big, the extra goods arrive after the shortage is over and sit in stock.",
 "weaker_catch_up": "A smaller catch up order avoids a wave of goods after the shortage. But the backlog is worked off more slowly.",
}
POLWHY = {
 "B2": "B2 only refills to a fixed target. It does not use warnings, and goods stuck on the way still count as ordered, so it reacts late.",
 "B5": "B5 orders ahead when a warning comes, but does nothing extra once customers are waiting.",
 "B6": "B6 reacts twice. It orders ahead when a warning comes, and it orders extra when backlog builds up. B2 does neither.",
 "DRL": "The DRL correction adds small learned changes to the orders of B6.",
 "MY": "Your policy works like B6, with the settings that you changed.",
}
SIMPLE = {
 "triad_sc": "One part notices trouble, one part decides how much to order, and one part talks to you.",
 "world_model": "It learns what normal weeks look like. When a week looks strange, it raises its hand.",
 "alarm": "If the chain behaves much more strangely than usual, the alarm goes off.",
 "b2": "Every site keeps a fixed amount of stock and refills to that amount.",
 "b5": "It is B2 that also orders early when trouble is announced.",
 "b6": "It orders early when trouble is announced, and orders extra when customers are waiting.",
 "drl": "A learned helper nudges the B6 orders a little up or down. It is used only if it proves better.",
 "constraint": "The learned helper may save money, but it may not make recovery slower.",
 "guard": "The learned helper must beat B6 in a fair test first. If it does not, B6 stays.",
 "universal": "One learned helper is trained once and tried on new companies without new training.",
 "results": "In the tests, B6 got chains back to normal sooner than B2 without a higher average cost.",
 "drl_results": "The learned helper saved a little more money on most test chains.",
 "detection": "The detector is right most of the time, also for a kind of trouble it had never seen.",
 "resilience_loss": "It says how big and how long the shortage was. Small is good.",
 "recovery_time": "It says how many weeks pass until customers are served normally again.",
 "fill_rate": "It says how much of what customers want is delivered on time.",
 "cost": "You pay for goods that wait in stock and for customers who wait for goods.",
 "warnings": "It is a message that trouble may come. Sometimes it is wrong.",
 "disruptions": "A supplier stops, customers suddenly buy more, or transport gets slower.",
 "data": "The demand and trade figures come from public sources. The disruptions are simulated.",
 "networks": "It was tried on a simple chain, a small grid and one larger real example.",
 "knowledge_graph": "It is a map of who supplies whom and which places they depend on.",
 "triadgpt": "It is a small language model made for this project.",
 "override": "You may change an order. The system asks for a second look if your change seems risky.",
 "limitations": "It was tested in simulation, not yet in a real company.",
 "my_policy": "You can turn three knobs: how much stock, how strongly to react to warnings, and how hard to catch up.",
}
TESTED = ("adjust", "optimise", "set_size", "weigh", "recommend")


def rows_of(st):
    return {t: v for part in (st.get("last_rows") or []) for _, t, v in part}


def diffs(v):
    return {k.split(" against ")[0]: str(x) for k, x in v.items() if " against " in k}


def goals_in(text):
    out = []
    for key, up, down in (("stock targets", "more_stock", "less_stock"), ("warning order size", "stronger_warning", "weaker_warning"), ("catch-up order size", "stronger_catch_up", "weaker_catch_up")):
        for c in text.split("; "):
            if c.startswith(key):
                if " from " in c:
                    a, b = c.split(" from ")[1].split(" to ")
                    out.append(up if float(b) > float(a) else down)
                else:
                    out.append(up if " up " in c else down)
                break
    return out


def current(st):
    """The policy that "this policy" means: a waiting change, else your policy, else B6 -> (name, custom policy or None)."""
    if st.get("pending"):
        return "the tested change", st["pending"]["policy"]
    return ("your policy", st["policy"]) if st.get("policy") else ("B6", None)


def weeks(x):
    x = float(x)
    return "never left its normal range" if x <= 0 else "not within 52 weeks" if x >= 52 else f"{x:.1f}".removesuffix(".0")


def cope(R, st, env, policy, table):
    lab, rec = env["lab"], env.get("rec")
    name, cus = current(st) if policy == "current" else ("your policy", st["policy"]) if policy == "MY" else (policy, None)
    key = "MY" if cus else name
    R.add("policy", name)
    if rec:
        r = env["again"](cus) if cus and (cus is not st.get("policy") or "MY" not in rec["policies"]) else rec
        sc = rec["scenario"]
        R.add("event", f"{sc['event_type'].replace('_', ' ')} at {sc['entity']}")
        for p, t in dict(((key, name), ("B2", "B2"))).items():
            if p in r["policies"]:
                R.add(f"weeks until backlog is normal, {t}", weeks(r["policies"][p]["metrics"]["rec_elig"]))
                R.add(f"peak backlog, {t}", T.r1(r["policies"][p]["metrics"]["peak_backlog"]))
    if key == "DRL":
        return None
    m, b = lab.score(cus or name).mean(0), lab.score("B2").mean(0)
    R.add("other scenarios tested", len(lab.seeds))
    R.add(f"average weeks to recover, {name}", f"{m[1]:.1f}"); R.add(f"share served on time, {name}", f"{m[3] * 100:.1f}%")
    if key == "B2":
        return None
    R.add("average weeks to recover, B2", f"{b[1]:.1f}"); R.add("share served on time, B2", f"{b[3] * 100:.1f}%")
    d = lab.against(cus or name, "B2")
    return {"kind": "weigh", "policy": name if key == "MY" else key, "ref": "B2", "table": table(d), "n": len(lab.seeds)}


def say_cope(v):
    p = v["policy"]
    s, ok = "", True
    if "event" in v:
        w, w2 = v[f"weeks until backlog is normal, {p}"], v.get("weeks until backlog is normal, B2") if p != "B2" else None
        ok = w != "not within 52 weeks"
        art = "an" if v["event"][0] in "aeiou" else "a"
        s = (f"Yes. In this run with {art} {v['event']}, backlog never leaves its normal range with {p}." if w.startswith("never") else
             f"Not fully. In this run with {art} {v['event']}, backlog is not back to normal within 52 weeks with {p}." if not ok else
             ("Yes." if not w2 or w2.startswith("not") or (w2[0].isdigit() and float(w) < float(w2)) else "Partly." if w2 == w else "Not well.")
             + f" In this run with {art} {v['event']}, {p} brings backlog back to normal after {w} {'week' if w == '1' else 'weeks'}.")
        if w2:
            same = w2 == w
            s += (" B2 does the same." if same and w.startswith("never") else " B2 does not manage it either." if same and not ok else " B2 needs the same time." if same else
                  " With B2 it never leaves the normal range." if w2.startswith("never") else " B2 does not manage it within 52 weeks." if w2.startswith("not") else f" B2 needs {w2} weeks.")
            s += f" The peak backlog is {v[f'peak backlog, {p}']} against {v['peak backlog, B2']} with B2."
        else:
            s += f" The peak backlog is {v[f'peak backlog, {p}']}."
    if "other scenarios tested" in v:
        s += (" " if s else "") + f"On {v['other scenarios tested']} other scenarios, {p} recovers in {v[f'average weeks to recover, {p}']} weeks on average and serves {v[f'share served on time, {p}']} on time"
        s += f", against {v['average weeks to recover, B2']} weeks and {v['share served on time, B2']} with B2." if p != "B2" else "."
    return s + " It limits the shortage, it does not prevent it." if "never leaves its" not in s else s


def next_step(R, st, env):
    rec = env.get("rec")
    st["offer"] = None
    if st.get("pending"):
        R.add("done", "a change was tested: " + "; ".join(st["pending"]["policy"]["new"])); R.add("next step", "decide about the tested change"); R.add("advice on it", st["pending"].get("advice") or "it depends on your priority")
        return
    if not rec:
        R.add("done", "the company is prepared and " + ("your policy" if st.get("policy") else "B6") + " is in use")
        R.add("next step", "run a disruption"); R.add("why", "it shows how the policy reacts when supply is hit")
        st["offer"] = [("run_scenario", {"event": "any", "place": "any", "severity": "0.6"}), ("cope", {"policy": "current"})]
    elif not st.get("policy"):
        sc = rec["scenario"]
        R.add("done", f"you ran a disruption: {sc['event_type'].replace('_', ' ')} at {sc['entity']}")
        R.add("next step", "look for a setting that recovers sooner for at most 2% more cost"); R.add("why", "B6 is still on its standard settings")
        st["offer"] = [("optimise", {"metric": "recovery", "max_cost": "2"})]
    else:
        R.add("done", "your policy is in use: " + ("; ".join(st["policy"]["changes"]) or "the same settings as B6"))
        R.add("next step", "test your policy on another disruption"); R.add("why", "one run is not enough to trust a setting")
        st["offer"] = [("run_scenario", {"event": "any", "place": "any", "severity": "0.6"}), ("cope", {"policy": "current"})]


def say_next(v):
    if "advice on it" in v:
        return f"You have a change waiting: {v['done'].split(': ', 1)[1]}. The next step is to decide about it. My advice: {v['advice on it']}. Say apply it, or no to drop it."
    return f"So far, {v['done']}. As the next step, I suggest to {v['next step']}, because {v['why']}. Shall I do that?"


def recap(R, st, env):
    rec = env.get("rec")
    r = (st.get("policy") or env["lab"].base())["rule"]
    R.add("policy in use", "your policy" if st.get("policy") else "B6")
    R.add("changes against B6", ("; ".join(st["policy"]["changes"]) or "none") if st.get("policy") else "none")
    R.add("warning order size", r["a_w"]); R.add("catch-up order size", r["a_c"])
    R.add("change waiting", "; ".join(st["pending"]["policy"]["new"]) if st.get("pending") else "none")
    R.add("current run", f"{rec['scenario']['event_type'].replace('_', ' ')} at {rec['scenario']['entity']}, severity {round(rec['scenario']['severity'], 2)}" if rec else "none")


def say_recap(v):
    s = f"You are using {v['policy in use']}" + (f" with these changes against B6: {v['changes against B6']}." if v["changes against B6"] != "none" else ", with no changes to it." if v["policy in use"] == "B6" else ".")
    s += f" The warning order size is {v['warning order size']} and the catch-up order size is {v['catch-up order size']}."
    s += f" A tested change is waiting for your answer: {v['change waiting']}." if v["change waiting"] != "none" else ""
    return s + (f" The current run is: {v['current run']}." if v["current run"] != "none" else " No disruption has been run yet.")


def why(R, st):
    last, v = st.get("last") or [], rows_of(st)
    n, kw = last[-1] if last else ("none", {})
    if n in ("adjust", "optimise", "set_size") and "change tested" in v:
        gs = goals_in(v["change tested"])[:2]
        R.add("about", "the tested change")
        for g in gs:
            R.add("reason", GOALWHY[g])
        R.add("gains", v["gains"]); R.add("losses", v["losses"])
    elif n == "recommend":
        R.add("about", "the suggested policy"); R.add("reason", POLWHY.get(v.get("suggested policy"), POLWHY["B6"]))
    elif n in ("weigh", "compare"):
        R.add("about", "the comparison")
        for p in (kw["a"], kw["b"]):
            R.add("reason", POLWHY[p])
    elif n in ("run_scenario", "cope", "run_summary", "best_policy", "value", "worst_site", "lookup_node", "what_if"):
        R.add("about", "the run"); R.add("reason", "Goods on the lanes that are hit arrive late or not at all, so stock runs out and customers have to wait."); R.add("reason", POLWHY["B6"])
    elif n == "explain_alarm":
        R.add("about", "the alarm"); R.add("reason", "The world model has learned normal weeks. The disruption changed deliveries and stock in a way it could not rebuild, so the error rose above the threshold.")
    elif n == "next_step":
        R.add("about", "the next step"); R.add("reason", "Each test tells you something that the last one did not. " + (v["why"][0].upper() + v["why"][1:] + "." if "why" in v else "A tested change should be accepted or dropped before the next one."))
    else:
        R.add("missing", "no result to explain yet")


def say_why(rows):
    v = {t: x for _, t, x in rows}
    s = " ".join(x for _, t, x in rows if t == "reason")
    if "gains" in v:
        g, l = v["gains"], v["losses"]
        a = lambda x: " and ".join(x.rsplit(", ", 1)) if "," in x else x
        s += (f" In the test this gives a gain on {a(g)}" if not g.startswith("none") else " In the test no gain is certain") + (f" and a loss on {a(l)}." if not l.startswith("none") else " and no certain loss.")
    return s


def sure(R, st, env):
    last, v = st.get("last") or [], rows_of(st)
    n = last[-1][0] if last else "none"
    d = diffs(v)
    if d:
        yes = [k for k, x in d.items() if "not certain" not in x and x != "no change"]; no = [k for k, x in d.items() if "not certain" in x or x == "no change"]
        R.add("scenarios behind it", len(env["lab"].seeds)); R.add("certain differences", ", ".join(yes) or "none"); R.add("not certain", ", ".join(no) or "none")
    elif n in ("run_scenario", "compare", "best_policy", "lookup_node", "explain_alarm", "cause_path", "what_if", "run_summary", "worst_site", "value"):
        R.add("based on", "one simulated run"); R.add("scenarios for a safer answer", len(env["lab"].seeds))
    elif n == "cope":
        R.add("based on", "simulations"); R.add("scenarios behind it", len(env["lab"].seeds))
    elif n == "explain":
        R.add("based on", "the paper of this project")
    else:
        R.add("missing", "no result to check yet")


def say_sure(v):
    a = lambda x: " and ".join(x.rsplit(", ", 1)) if "," in x else x
    if "certain differences" in v:
        s = f"It rests on {v['scenarios behind it']} fresh scenarios. "
        s += f"I am sure about the direction of {a(v['certain differences'])}." if v["certain differences"] != "none" else "None of the differences is certain."
        s += f" I am not sure about {a(v['not certain'])}, the difference could be chance." if v["not certain"] != "none" and v["certain differences"] != "none" else ""
        return s + " All of this is simulation, so treat it as guidance for your decision."
    if v["based on"] == "one simulated run":
        return f"The numbers are exact for this one simulated run, but one run can be lucky. Ask me whether the policy can cope and I will use {v['scenarios for a safer answer']} other scenarios as well."
    if v["based on"] == "simulations":
        return f"Fairly sure. The averages come from {v['scenarios behind it']} simulated scenarios. A real disruption can still differ."
    return "That answer is taken from the paper of this project, not from a calculation in this chat."


def simplify(R, st):
    last, v = st.get("last") or [], rows_of(st)
    n, kw = last[-1] if last else ("none", {})
    d = diffs(v)
    if d:
        def w(k, up, down, same):
            x = d.get(k, "no change")
            if x == "no change": return same
            sure_ = "not certain" not in x
            t = up if ("higher" in x or "later" in x) else down
            return t if sure_ else t.replace("you ", "you probably ", 1).replace("the ", "the ", 1) if t.startswith("you") else "perhaps " + t
        R.add("money", w("cost", "you pay more", "you pay less", "you pay the same"))
        R.add("time", w("recovery time", "you are back to normal later", "you are back to normal sooner", "you are back to normal at the same time"))
        R.add("shortage", w("resilience loss", "the shortage gets bigger", "the shortage gets smaller", "the shortage stays the same"))
        R.add("in short", {"apply it": "good idea", "do not apply it": "not a good idea", "it depends on your priority": "a trade, you decide what matters more"}.get(v.get("advice", ""), "promising, with some risk on cost" if v.get("advice", "").startswith("promising") else "no clear benefit" if "advice" in v else "a trade" if n == "weigh" else "the better choice"))
    elif n == "explain":
        R.add("simply", SIMPLE[kw["topic"]])
    elif n == "explain_alarm" and "first alarm week" in v:
        x = v.get("weeks from onset to alarm")
        R.add("simply", "The system did not notice this event." if x is None else f"The system noticed the trouble {x} weeks after it started." if str(x) != "1" else "The system noticed the trouble 1 week after it started.")
    elif n in ("run_scenario", "run_summary", "cope", "compare", "best_policy", "what_if", "lookup_node", "worst_site", "value", "cause_path"):
        R.add("simply", "Trouble hits a part of the chain, goods arrive late and customers wait. B6 orders extra in time, so the wait is smaller than with the plain policy.")
    elif n == "next_step":
        R.add("simply", f"I suggest to {v['next step']}. Say yes and I will do it." if "why" in v else "You tested a change. Say yes to keep it or no to drop it.")
    elif n == "rule":
        R.add("simply", SIMPLE["b6"])
    else:
        R.add("missing", "no result to explain yet")


def say_simply(v):
    return v["simply"] if "simply" in v else f"In plain words: {v['money']}, {v['time']}, and {v['shortage']}. In short: {v['in short']}."


def run_summary(R, rec):
    sc = rec["scenario"]
    R.add("event", f"{sc['event_type'].replace('_', ' ')} at {sc['entity']}, severity {round(sc['severity'], 2)}"); R.add("weeks it lasts", sc["duration"]); R.add("lanes or sites hit", len(sc["effects"]))
    fa = rec["world"]["first_alarm"]
    R.add("weeks from onset to alarm", fa - sc["onset"] if fa is not None else "no alarm")
    for p in rec["policies"]:
        m = rec["policies"][p]["metrics"]
        R.add(f"{p}: peak backlog", T.r1(m["peak_backlog"])); R.add(f"{p}: weeks to recover", weeks(m["rec_elig"])); R.add(f"{p}: weekly cost", T.r1(m["cost"]))


def say_summary(v):
    n, a = str(v["lanes or sites hit"]), str(v["weeks from onset to alarm"])
    s = f"{'An' if v['event'][0] in 'aeiou' else 'A'} {v['event']}, lasts {v['weeks it lasts']} weeks and hits {n} {'lane or site' if n == '1' else 'lanes or sites'}. "
    s += "The alarm did not fire. " if a == "no alarm" else f"The alarm fired {a} {'week' if a == '1' else 'weeks'} after it started. "
    ps = [k.split(":")[0] for k in v if k.endswith(": peak backlog")]
    say = lambda x: "backlog stays normal" if x.startswith("never") else "no recovery within 52 weeks" if x.startswith("not") else f"recovery in {x} {'week' if x == '1' else 'weeks'}"
    return s + " ".join(f"{'Your policy' if p == 'MY' else p}: peak backlog {v[p + ': peak backlog']}, {say(str(v[p + ': weeks to recover']))}, weekly cost {v[p + ': weekly cost']}." for p in ps)


def worst_site(R, st, rec):
    p = "MY" if st.get("policy") and "MY" in rec["policies"] else "B6"
    on, w0 = rec["scenario"]["onset"], rec["scenario"]["view"][0]
    B, names = rec["policies"][p]["backlog"][on - w0:on - w0 + 52], rec["network"]["names"]
    pk = sorted(((max(w[k] for w in B), k) for k in range(len(names))), reverse=True)
    R.add("policy", "your policy" if p == "MY" else p); R.add("hardest hit site", names[pk[0][1]]); R.add("its peak backlog", T.r1(pk[0][0])); R.add("in week", on + max(range(len(B)), key=lambda t: B[t][pk[0][1]]))
    R.add("second", names[pk[1][1]]); R.add("its peak backlog ", T.r1(pk[1][0]))


def value(R, st, env, metric, policy):
    rec = env.get("rec")
    name, cus = current(st) if policy == "current" else ("your policy", st["policy"]) if policy == "MY" else (policy, None)
    key = "MY" if cus else name
    f = lambda x: weeks(x) if metric == "recovery" else T.r1(x, 3 if metric == "fill_rate" else 1)
    if rec:
        r = env["again"](cus) if cus and (cus is not st.get("policy") or "MY" not in rec["policies"]) else rec
        get = lambda p: r["policies"][p]["metrics"][T.MKEY[metric]]
        src = "this run"
    elif metric == "peak_backlog" or key == "DRL":
        R.add("missing", "no scenario has been run yet"); return False
    else:
        i = {"cost": 0, "recovery": 1, "res_loss": 2, "fill_rate": 3}[metric]
        get = lambda p: env["lab"].score(cus if p == "MY" else p).mean(0)[i]
        src = f"average of {len(env['lab'].seeds)} scenarios"
    R.add("source", src); R.add("measure", T.METRICS[metric]); R.add("policy", name); R.add("value", f(get(key)))
    if key != "B2":
        R.add("the same with B2", f(get("B2")))
    return True


def say_value(v):
    m = v["measure"].replace(" (units)", "")
    say = lambda x: f"{x} {'week' if x == '1' else 'weeks'}" if m == "weeks to recover" and x[0].isdigit() else "none, backlog stays normal" if x.startswith("never") else x
    head = "In this run" if v["source"] == "this run" else f"On the {v['source']}"
    m2 = "recovery time" if m == "weeks to recover" else m
    return f"{head}, the {m2} with {v['policy']} is {say(str(v['value']))}" + (f", against {say(str(v['the same with B2']))} with B2." if "the same with B2" in v else ".")


def clarify(R, st, env):
    R.add("you can mean", "the tested change" if st.get("pending") else "the current run" if env.get("rec") else "the ordering policy")
    R.add("examples", "why, say it simply, a smaller step, apply it" if st.get("pending") else "can the policy handle this, what happened in this run, make it recover faster" if env.get("rec") else "what is the next step, run a test disruption, I think we hold too much stock")


def say_clarify(v, sorry=False):
    ex = v["examples"].split(", ")
    s = ", ".join(f'"{x}"' for x in ex[:-1]) + f' or "{ex[-1]}"'
    return ("Sorry, I did not get what you wanted. " if sorry else "I am not sure what you mean. ") + f"Is it about {v['you can mean']}? You can say, for example, {s}."


# ------------------------------------------------------------------ live news
def when(iso):
    import datetime as dt
    try:
        return dt.datetime.fromisoformat(iso).astimezone().strftime("%d %b, %H:%M")
    except (TypeError, ValueError):
        return "time unknown"


def news(R, st, env):
    """The stories of the last days that reach this company, and an offer to run the first one with an effect."""
    got = env["news"]() if env.get("news") else {"items": [], "recent": 0, "days": 3, "on": False, "newest": None}
    act, watch = [x for x in got["items"] if x["status"] == "ongoing"], [x for x in got["items"] if x["status"] != "ongoing"]
    st["news"] = act[:5]
    R.add("feed", "on" if got["on"] else "off"); R.add("stories checked", got["recent"]); R.add("days looked back", got["days"]); R.add("newest story", when(got["newest"]))
    R.add("stories that reach your network", len(act))
    for i, x in enumerate(act[:3]):
        R.add(f"story {i + 1}", f"{x['title']} ({x['source']}, {when(x['time'])}). Read as {x['event_type'].replace('_', ' ')} at {x['entity']}")
        if "long-running" in x["how"]:
            R.add(f"note {i + 1}", "this drop is not new, so your lead times may already include it")
    for x in watch[:2]:
        R.add("to watch", f"{x['title']} ({x['source']}, {when(x['time'])})")
    st["offer"] = [("run_news", {"item": "1"}), ("cope", {"policy": "current"})] if act else [("run_scenario", {"event": "any", "place": "any", "severity": "0.6"}), ("cope", {"policy": "current"})]


def say_news(rows):
    v = {t: x for _, t, x in rows}
    n = int(v["stories that reach your network"])
    if v["feed"] == "off" and not n:
        return "The live feed is switched off or not available. Turn it on on the Signal page. Shall I run a made-up disruption instead?"
    dot = lambda x: x if x[-1] in ".!?" else x + "."
    w = [dot(x) for _, t, x in rows if t == "to watch"]
    s = f"I checked {v['stories checked']} stories of the last {v['days looked back']} days. The newest is from {v['newest story']}. "
    if n:
        s += f"{'One reaches' if n == 1 else str(n) + ' reach'} your network. "
        for i in range(1, 4):
            if f"story {i}" in v:
                s += f"{i}. {dot(v[f'story {i}'])} " + (f"Note: {v[f'note {i}']}. " if f"note {i}" in v else "")
    else:
        s += "None of them hits your network now. "
    s += ("Worth watching, without an effect yet: " + " ".join(w) + " ") if w else ""
    return s + (f"Shall I run {'it' if n == 1 else 'number 1'} as a scenario?" if n else "Shall I run a made-up disruption instead?")


def run_news(R, st, env, k, acts):
    items = st.get("news")
    if items is None and env.get("news"):
        items = st["news"] = [x for x in env["news"]()["items"] if x["status"] == "ongoing"][:5]
    if not items or k > len(items):
        R.add("missing", "no current story reaches your network" if not items else "there is only 1 story" if len(items) == 1 else f"there are only {len(items)} stories"); return False
    x = items[k - 1]
    rec = env["rec"] = env["run_story"](x)
    sc = rec["scenario"]
    R.add("story", x["title"]); R.add("source", f"{x['source']}, {when(x['time'])}"); R.add("read as", f"{x['event_type'].replace('_', ' ')} at {x['entity']}")
    R.add("severity assumed", round(sc["severity"], 2)); R.add("weeks assumed", sc["duration"]); R.add("lanes or sites hit", len(sc["effects"]))
    acts.append({"do": "record"})
    return True


def say_run_news(v):
    n = str(v["lanes or sites hit"])
    return (f"I ran this story: {v['story']} ({v['source']}). I read it as {v['read as']}. A headline gives no size, so I assumed severity {v['severity assumed']} and {v['weeks assumed']} weeks. "
            f"It hits {n} {'lane or site' if n == '1' else 'lanes or sites'}.")
