"""Training, dev and test data for TRIAD-GPT as the planning agent. Every example is computed by the app's own code:
a generated company, a simulated run, a user message, the gold plan, the numbered RESULTS and the checked reply.

Kept apart three ways, as for the ask data: places (three disjoint city pools), wording (families 0-3 train, 4 dev,
5 test) and networks / seeds. Prompts also carry the chat state (a waiting change, the previous plan).

    python -m triad_app.agent.gen_agent --split train --records 400 --out data/agent     (dev 30, test 40)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from ..ask import gen_ask as GA, tools as T
from . import answers as AN, session as SS, tools as A
from .kb import KB
from .phrases2 import EVSYN, TALK
from .phrases import EXTRA, EXTRA_ASK, EXTRA_OPIN, KBQ
from .policy_lab import Lab

SEED = {"train": 11, "dev": 12, "test": 13}
FAM = GA.FAMILY
SEEDS = {"train": 8, "dev": 16, "test": 32}           # scenarios behind each tested change

Q = {
 "end": [["Thank you", "Thanks", "thank you!", "Thank you so much", "thanks a lot"], ["Thanks for your help", "Great, thank you", "ok thank you", "Thank you very much, bye"],
         ["thx", "Perfect, thanks", "That is all, thank you", "Goodbye"], ["Thanks, that's everything", "thank u", "Okay thanks, bye", "I'm done, thank you"],
         ["Many thanks for the support", "Cool, thanks!", "thank you, see you"], ["Wonderful, thank you so much for the help", "thanks, bye bye", "Alright, thank you"]],
 "greet": [["Hi", "Hello"], ["Hey there", "Good morning"], ["hello!", "Hi bot"], ["Good afternoon", "hey"], ["Good evening", "Hello assistant"], ["Namaste", "hi there"]],
 "help": [["What can you do?", "Help"], ["How can I use you?", "What can I ask you?"], ["How do you help?", "What are you able to do?"], ["Show me what you can do", "I need help"],
          ["What are my options here?", "What kind of things can you do?"], ["Give me an overview of your abilities", "How does this chat work?"]],
 "ack": [["I agree", "Sounds good"], ["That makes sense", "Good choice"], ["Fine by me", "I am happy with that"], ["Yes, B6 is fine", "I like this policy"], ["No objections from me", "Works for me"], ["That seems right to me", "Good, leave it like that"]],
 "recommend": [["Which policy do you suggest?", "What policy should we use if we care about {pr}?"], ["Recommend a policy for {pr}", "What matters to us is {pr}. What do you advise?"],
               ["Give me your advice, {pr} is our priority", "Which policy is right for us if {pr} comes first?"], ["We focus on {pr}. Which policy should we choose?", "What would you do in my place, with {pr} in mind?"],
               ["Suggest the policy that serves {pr} best", "If {pr} is the goal, what should we run?"], ["We want to put {pr} first. Your recommendation?", "Pick a policy for a company that cares about {pr}"]],
 "opt": [["Make it {goalw}", "Can you make the policy {goalw}{lim}?"], ["Find a setting that is {goalw}{lim}", "I want it {goalw}{lim}"], ["Is there a way to be {goalw}{lim}?", "It should be {goalw}{lim}"],
         ["Tune the policy to be {goalw}{lim}", "Look for something {goalw}{lim}"], ["Could we get {goalw}{lim}?", "Search for a better setting, it must be {goalw}{lim}"], ["Our management wants it {goalw}{lim}", "See if you can get it {goalw}{lim}"]],
 "weigh": [["What are the pros and cons of {a} over {b}?", "Why not just use {a} instead of {b}?"], ["I prefer {a} to {b}", "I would rather run {a} than {b}"], ["What do we gain and lose with {a} instead of {b}?", "Is {a} worth it against {b}?"],
           ["Weigh {a} against {b} for me", "Convince me: {a} or {b}?"], ["In my opinion {a} is better than {b}", "What are the trade offs between {a} and {b}?"], ["My colleague trusts {a} more than {b}. Is he right?", "Would {a} serve us better than {b}?"]],
 "apply": [["Yes", "Yes, apply it"], ["Go ahead", "Do it"], ["ok apply that", "Sure, use it"], ["Let's do it", "Yes please, make the change"], ["Go for it", "Accept the change"], ["Yes, I want that one", "Put it in place"]],
 "reject": [["No", "No, keep the old one"], ["Don't apply it", "No thanks"], ["Leave it as it is", "Cancel that"], ["Forget that change", "Not now"], ["I'd rather not", "Drop the idea"], ["No, that is too risky for us", "Skip this one"]],
 "reset": [["Undo", "Go back to B6"], ["Remove my changes", "Reset the policy"], ["Revert to the original policy", "Undo my changes"], ["Take everything back to B6", "Start over with B6"], ["Restore the default policy", "Scrap my settings"], ["Return to the standard B6", "Throw away what I changed"]],
 "run": [["Simulate a {ev} at {pl}", "Run a {ev} in {pl} with severity {s}"], ["What happens if a {ev} hits {pl}?", "Try a {ev} at {pl}, severity {s}"], ["Play a {ev} in {pl}, severity {s}", "Show me a {ev} at {pl}"],
         ["Start a scenario: {ev}, {pl}, severity {s}", "Test our chain against a {ev} at {pl}"], ["Let a {ev} strike {pl} with severity {s}", "Imagine a {ev} at {pl}"], ["Put {pl} through a {ev} of severity {s}", "We heard of a {ev} at {pl}. Run it"]],
 "runcmp": [["Simulate a {ev} at {pl} and compare {a} with {b} on {m}"], ["Run a {ev} in {pl}, severity {s}, then show {m} for {a} and {b}"], ["What happens to {m} under {a} and {b} if a {ev} hits {pl}?"], ["Try a {ev} at {pl} and tell me which has the better {m}, {a} or {b}"],
            ["Let a {ev} strike {pl} and contrast {a} with {b} on {m}"], ["Put {pl} through a {ev} and set {a} against {b} for {m}"]],
 "kb": [["What is {k}?", "Explain {k}"], ["Tell me about {k}", "How does {k} work?"], ["Can you describe {k}?", "I do not understand {k}"], ["What do you mean by {k}?", "Give me a short explanation of {k}"],
        ["What should I know about {k}?", "{k}, what is that?"], ["Help me understand {k}", "In simple words, what is {k}?"]],
 "page": [["Open the {p} page", "Go to {p}"], ["Take me to {p}", "Show me the {p} page"], ["Switch to the {p} page", "I want to see {p}"], ["Open {p}", "{p} page please"], ["Bring up the {p} page", "Navigate to {p}"], ["Jump to the {p} page", "Let me look at the {p} page"]],
 "view": [["Show me the {v}", "Switch to the {v}"], ["Open the {v} view", "Go to the {v}"], ["I want the {v}", "Change the view to {v}"], ["Use the {v}", "Can I see the {v}?"], ["Put it on the {v}", "Display the {v}"], ["Turn on the {v}", "Let me see everything on the {v}"]],
 "high": [["Highlight {n}", "Where is {n}?"], ["Show {n} on the map", "Point to {n}"], ["Mark {n} for me", "Locate {n}"], ["Find {n} in the network", "Which one is {n}?"], ["Put the focus on {n}", "Can you light up {n}?"], ["Zoom in on {n}", "Pick out {n}"]],
 "smaller": [["A smaller step", "only a little then"], ["That is too much, go smaller", "less than that"], ["Try half of that", "a smaller change please"], ["Be more careful with it", "a bit less"], ["Tone it down", "something milder"], ["Not that far", "a gentler version"]],
 "bigger": [["A bigger step", "even more"], ["Go further", "more than that"], ["Try a larger change", "push it further"], ["Stronger please", "make the step bigger"], ["Take it up a notch", "a larger version"], ["Not enough, go beyond that", "a bolder version"]],
 "none": [["Who won the football match?", "Write me a poem"], ["What is the weather in {n}?", "Book me a flight"], ["What is the price of gold?", "Tell me a joke"], ["How do I cook rice?", "What is our CEO's salary?"],
          ["Which hotel is good in {n}?", "Translate this to French"], ["Who is the president?", "Send an email to our supplier"]],
}
OPIN = {   # opinions and requests about the policy: goal -> 6 families; {at} is empty or " at <site>"
 "less_stock": [["I think we hold too much stock{at}", "Reduce the stock targets{at}"], ["B6 keeps too much inventory{at}", "Our money is tied up in stock{at}, cut it"], ["There is excess stock{at}", "Lower the inventory{at}"], ["In my view the buffer is too big{at}", "Trim the safety stock{at}"],
                ["The warehouse is overfull{at}, order less", "We are overstocked{at}"], ["Honestly the stock level looks exaggerated{at}", "Run leaner{at}"]],
 "more_stock": [["I think we need more stock{at}", "Raise the stock targets{at}"], ["The safety stock is too small{at}", "Keep more inventory{at}"], ["We do not hold enough stock{at}", "Increase the buffer{at}"], ["I would feel safer with higher stock{at}", "Hold more goods{at}"],
                ["We are understocked{at}", "Build a thicker cushion{at}"], ["The shelves look thin{at}, order more", "Add reserve stock{at}"]],
 "stronger_warning": [["React more strongly to warnings", "Order more when a warning comes"], ["I trust the warnings, use them more", "Raise the warning orders"], ["The warning step is too weak", "Take warnings more seriously"], ["Prepare harder when a warning arrives", "Bigger warning orders please"],
                      ["When news of trouble comes, we should buy more", "Give the warnings more weight"], ["We should stock up as soon as a warning is out", "Early alerts deserve a larger order"]],
 "weaker_warning": [["I do not trust the warnings", "Order less when a warning comes"], ["Too many false warnings, react less", "Lower the warning orders"], ["The warning step is too strong", "Take warnings less seriously"], ["We overreact to warnings", "Smaller warning orders please"],
                    ["News is often wrong, do not buy so much on it", "Give the warnings less weight"], ["Most alerts turn out to be nothing, stay calmer", "Early alerts deserve a smaller order"]],
 "stronger_catch_up": [["Catch up faster after a shortage", "Increase the catch up orders"], ["The catch up step is too weak", "Order more when we fall behind"], ["B6 is too passive once backlog builds", "Bigger catch up orders please"], ["Work off the backlog harder", "Strengthen the catch up rule"],
                       ["After a disruption we should replenish more aggressively", "The policy is too timid when we owe goods"], ["Once customers are waiting, order a lot extra", "Push the recovery orders up"]],
 "weaker_catch_up": [["B6 overreacts when there is backlog", "Reduce the catch up orders"], ["The catch up step is too aggressive", "Order less when we fall behind"], ["B6 panics too easily", "Smaller catch up orders please"], ["We overshoot after a shortage", "Weaken the catch up rule"],
                     ["After a disruption we order far too much extra", "The policy is too jumpy when we owe goods"], ["The extra orders after a shortage flood our sites", "Pull the recovery orders down"]],
}
STR_W = {"small": [" a little", " slightly", " by a small amount"], "medium": ["", "", ""], "large": [" a lot", " strongly", " by a large amount"]}
PRW = {"cost": "cost", "recovery": "fast recovery", "res_loss": "small shortages", "fill_rate": "fill rate", "balanced": "a balance of cost and recovery"}
OPTW = {"cost": "cheaper", "recovery": "faster to recover", "res_loss": "less exposed to shortages", "fill_rate": "better at serving customers on time"}
W = {"opinion": 7, "opt": 1.6, "weigh": 1.6, "recommend": 1.6, "apply": 1.4, "reject": 1.4, "reset": .7, "smaller": .8, "bigger": .8, "run": 1.6, "runcmp": 1.1, "kb": 3.2, "page": .7, "view": .6,
     "high": .7, "end": 1.6, "greet": .4, "help": .4, "ack": .7, "none": 1.6, "ask": 5.5, "follow": 1.0,
     # conversation: 0 = drawn by TALK below
     "next_step": 1.6, "cope": 2.4, "cope_p": .8, "runany": 1.4, "runcope": 2.0, "run_ev": .9, "runcope_ev": .9, "run_pl": .8, "why": 1.8, "sure": 1.3, "simplify": 1.8, "recap": 1.4, "run_summary": 1.4,
     "worst_site": .8, "value": 1.2, "value_p": .7, "num_up": .8, "num_down": .8, "set_w": .5, "set_c": .5, "two": .6, "clarify": .8, "sorry": .7, "yes_offer": .9, "no_offer": .5,
     "num_follow": .5, "site_follow": .5, "harder": .7, "milder": .4, "mine_b6": 1.1, "need_cost": .7, "need_recovery": .6, "need_fill": .6}
BEFORE = ("why", "sure", "simplify")                       # these ask about the result before, so one is produced first


def pname(p):
    return "my policy" if p == "MY" else p


def noise(t, rng, split):
    if split == "train":                                  # people type quickly
        if rng.random() < .3: t = t.lower()
        if rng.random() < .25: t = t.rstrip("?.!") or t
        if rng.random() < .06 and len(t) > 12:              # one swapped pair of letters, as in a typing slip
            i = int(rng.integers(1, len(t) - 2))
            if t[i].isalpha() and t[i + 1].isalpha() and not any(c.isupper() for c in t): t = t[:i] + t[i + 1] + t[i] + t[i + 2:]
        if rng.random() < .08: t = "please " + t[0].lower() + t[1:]
    return t


def make(split, idx, n_q):
    from .. import scenario as SC, worldmodel as WM
    from ..drl.universal import generator as GEN
    rng = np.random.default_rng(SEED[split] * 1_000_000 + idx)
    netw = GEN.prepare(GA.named_company(rng, split, idx), quick=True)
    wm = WM.fit(netw, seeds=range(8), weeks=260, epochs=6, log=lambda *_: None)
    kg, base = SC.CompanyKG(netw), 48000 if split == "test" else 49000
    lab = Lab(netw, seeds=range(base, base + SEEDS[split]), search=range(47000, 47003), weeks=300 if split == "test" else 260)
    names = list(netw.names); ents = [nm for n, nm in kg.entities().items() if not n.startswith("node:")]
    good = [(e, p) for e in SC.EVENT_TYPES for p in ents if kg.resolve(e, p, .6)]
    pick = lambda a: a[int(rng.integers(len(a)))]
    ev, pl = pick(good)
    mine = lab.change(lab.base(), pick(list(OPIN)), pick(["small", "medium"]))
    keyed = dict(severity=round(float(rng.uniform(.3, .9)), 1), lead_weeks=int(rng.integers(1, 6)), confidence=round(float(rng.uniform(.5, .95)), 2))
    recs = {}

    def play(ev, pl, custom, **k):
        key = (ev, pl, custom and (tuple(custom["S"]), repr(custom["rule"])), tuple(sorted(k.items())))
        if key not in recs:
            recs[key] = SC.run(netw, wm, kg, ev, pl, custom=custom, **k)
        return recs[key]
    def mkenv(st, box):
        """What the server gives to a chat turn. box["rec"] is the run on screen."""
        class Env(dict):
            def __setitem__(self, k, v):
                super().__setitem__(k, v)
                if k == "rec": box["rec"] = v
        env = Env(netw=netw, kg=kg, lab=lab, rec=box["rec"], names=names)

        def redo(custom, **new):
            sc = env["rec"]["scenario"]
            q = {k: sc[k] for k in ("severity", "lead_weeks", "duration", "confidence")}
            return play(sc["event_type"], sc["entity"], custom, **dict(q, **new))
        env.update(run=lambda e, q, s: play(e, q, st["policy"], severity=s), again=lambda c: redo(c),
                   rerun=lambda p, v: redo(st["policy"], **{p: float(v) if p in ("severity", "confidence") else int(float(v))}))
        return env
    out, seen = [], set()
    names_w = list(W); pw = np.array([W[k] for k in names_w]); pw /= pw.sum()
    tries = 0
    while len(out) < n_q and tries < n_q * 4:
        tries += 1
        kind = names_w[int(rng.choice(len(names_w), p=pw))]
        fam = int(rng.choice(FAM[split]))
        st = SS.new_state()
        if rng.random() < .35 or kind in ("reset", "mine_b6"): st["policy"] = mine
        rec = play(ev, pl, st["policy"], **keyed) if rng.random() < .75 or kind in ("ask", "follow", "high", "run_summary", "worst_site", "harder", "milder") else None
        ctx0 = SS.context(netw, kg, rec, st); pols = [p for p in ctx0["policies"]]
        site, calls, kw, text = pick(names), None, {}, None
        cur = st["policy"] or lab.base()
        adj = lambda: {"goal": pick(list(OPIN)), "strength": pick(["small", "medium", "large"]), "site": "all"}
        # what came before: sometimes a tested change is waiting, sometimes another plan was the last one
        if kind in ("apply", "reject", "smaller", "bigger", "num_follow", "site_follow") or rng.random() < .15:
            a = adj()
            if kind == "smaller" and a["strength"] == "small": a["strength"] = "medium"
            if kind == "bigger" and a["strength"] == "large": a["strength"] = "medium"
            if kind in ("num_follow", "site_follow"): a["goal"] = pick(["less_stock", "more_stock"])
            if "stock" in a["goal"] and rng.random() < .4 and kind != "site_follow": a["site"] = site
            p = lab.change(cur, **a)
            st["last"] = [("adjust", a)]
            st["pending"] = {"policy": p, "asked": A.fmt(st["last"]), "advice": ""}
        elif kind in BEFORE or kind in ("yes_offer", "no_offer") or (kind in TALK and rng.random() < .3):
            b = [("adjust", adj()), ("adjust", adj()), ("recommend", {"priority": pick(list(PRW))}), ("cope", {"policy": "current"}), ("next_step", {}), ("explain", {"topic": pick(list(KB))}),
                 ("run_scenario", dict(zip(("event", "place"), pick(good)), severity="0.6")), ("weigh", {"a": "B2", "b": "B6"}), ("optimise", {"metric": pick(["cost", "recovery"]), "max_cost": "2"})] + \
                ([("explain_alarm", {}), ("compare", {"metric": pick(list(T.METRICS)), "a": "B2", "b": "B6"}), ("run_summary", {}), ("worst_site", {}), ("best_policy", {"metric": "recovery"})] if rec else [])
            b = ("next_step", {}) if kind in ("yes_offer", "no_offer") else pick(b)
            box = {"rec": rec}
            R0, _, _ = A.execute([b], st, mkenv(st, box))
            rec, st["last"], st["last_rows"] = box["rec"], R0.calls, R0.parts
            if kind in ("yes_offer", "no_offer") and not st["offer"]: continue
            pols = [p for p in SS.context(netw, kg, rec, st)["policies"]]
        elif rng.random() < .35 and rec:
            st["last"] = pick([[("recommend", {"priority": "balanced"})], [("best_policy", {"metric": "cost"})], [("explain_alarm", {})], [("explain", {"topic": pick(list(KB))})], [("lookup_node", {"node": pick(names), "policy": "B6"})]])
        more = split == "train" and rng.random() < .65            # two thirds of the training messages use the extra wordings
        tm = lambda k: pick(EXTRA[k]) if more and k in EXTRA else pick(Q[k][fam])
        if kind in TALK:
            fits = TALK[kind][{"train": 0, "dev": 1, "test": 2}[split]]
            t, e, a, m, s1 = pick(fits), pick(SC.EVENT_TYPES), pick(["B2", "B5", "B6"]), pick(list(T.METRICS)), pick(names)
            s2, nn = pick([x for x in names if x != s1]), str(int(rng.integers(1, 41)) if kind.startswith("num") else int(rng.integers(0, 21)))
            q = pick([p for _, p in good]); where = pick(["all", "all", site])
            evw = pick(EVSYN[e]) if split == "train" and rng.random() < .35 else e.replace("_", " ")
            if evw[0] in "aeiou": t = t.replace("a {ev}", "an {ev}").replace("A {ev}", "An {ev}")
            text = t.format(ev=evw, pl=q, a=a, m=GA.METRIC_WORD[m], n=nn, at="" if where == "all" else f" at {where}", s1=s1, s2=s2)
            text = text[0].upper() + text[1:] if t.startswith("{") else text
            if kind == "site_follow": s1 = site; text = t.format(s1=site)
            lastadj = dict(st["last"][0][1]) if st["last"] and st["last"][0][0] == "adjust" else {}
            go = ("cope", {"policy": "current"}); anyrun = ("run_scenario", {"event": "any", "place": "any", "severity": "0.6"})
            calls = {"cope": [go], "cope_p": [("cope", {"policy": a})], "runany": [anyrun], "runcope": [anyrun, go], "run_ev": [("run_scenario", dict(anyrun[1], event=e))],
                     "runcope_ev": [("run_scenario", dict(anyrun[1], event=e)), go], "run_pl": [("run_scenario", dict(anyrun[1], place=q))], "value": [("value", {"metric": m, "policy": "current"})],
                     "value_p": [("value", {"metric": m, "policy": a})], "num_up": [("adjust", {"goal": "more_stock", "strength": nn, "site": where})], "num_down": [("adjust", {"goal": "less_stock", "strength": nn, "site": where})],
                     "set_w": [("set_size", {"setting": "warning", "value": nn})], "set_c": [("set_size", {"setting": "catch_up", "value": nn})],
                     "two": [("adjust", {"goal": "less_stock", "strength": "medium", "site": s1}), ("adjust", {"goal": "more_stock", "strength": "medium", "site": s2})],
                     "num_follow": [("adjust", dict(lastadj, strength=nn))], "site_follow": [("adjust", dict(lastadj, site=site))],
                     "harder": [("what_if", {"param": "severity", "value": "0.9"})], "milder": [("what_if", {"param": "severity", "value": "0.3"})], "mine_b6": [("weigh", {"a": "MY", "b": "B6"})],
                     "need_cost": [("optimise", {"metric": "cost", "max_cost": "2"})], "need_recovery": [("optimise", {"metric": "recovery", "max_cost": "2"})], "need_fill": [("optimise", {"metric": "fill_rate", "max_cost": "2"})],
                     "yes_offer": [("apply", {})], "no_offer": [("reject", {})]}.get(kind, [(kind, {})])
        elif kind == "opinion":
            a = adj(); g = a["goal"]
            if "stock" in g and rng.random() < .5: a["site"] = pick(names)
            text = pick(EXTRA_OPIN[g] if more else OPIN[g][fam]).format(at="" if a["site"] == "all" else f" at {a['site']}")
            sw = STR_W[a["strength"]][int(rng.integers(3))]
            if sw: text = f"{text},{sw}" if rng.random() < .5 else f"{text}{sw}"
            if rng.random() < .15: text = pick(["Thank you, but ", "Thanks. ", "Ok thanks, now "]) + text[0].lower() + text[1:]     # thanks that does not end the chat
            calls = [("adjust", a)]
        elif kind == "opt":
            m, l = pick(list(OPTW)), pick(["0", "1", "2", "5", "10", "none", "2"])
            lw = {"0": " without spending more", "none": " whatever it costs"}.get(l, pick([f" for at most {l}% more cost", f", costs may rise {l}% at most"]))
            text = tm("opt").format(goalw=OPTW[m], lim=lw)
            calls = [("optimise", {"metric": m, "max_cost": l if lw.strip() and lw in text else "2"})]
        elif kind == "weigh":
            a, b = rng.choice([p for p in pols if p != "DRL"], 2, replace=False)
            text = tm("weigh").format(a=pname(a), b=pname(b)); calls = [("weigh", {"a": str(a), "b": str(b)})]
        elif kind == "recommend":
            p = pick(list(PRW)); t = tm("recommend"); text = t.format(pr=PRW[p]); calls = [("recommend", {"priority": p if "{pr}" in t else "balanced"})]
        elif kind in ("apply", "reject", "reset", "greet", "help", "ack", "end"):
            text = tm(kind); calls = [({"end": "end_chat"}.get(kind, kind), {})]
            if kind == "ack": st["pending"] = None
        elif kind in ("smaller", "bigger"):
            a = st["last"][0][1]; step = {"smaller": {"large": "medium", "medium": "small"}, "bigger": {"small": "medium", "medium": "large"}}[kind]
            text = tm(kind); calls = [("adjust", dict(a, strength=step[a["strength"]]))]
        elif kind in ("run", "runcmp"):
            e, q = pick(good); t = tm(kind); s = pick(A.SEV); m = pick(list(T.METRICS)); a, b = rng.choice(["B2", "B5", "B6"] + (["MY"] if st["policy"] else []), 2, replace=False)
            if e[0] in "aeiou": t = t.replace("a {ev}", "an {ev}").replace("A {ev}", "An {ev}")
            text = t.format(ev=e.replace("_", " "), pl=q, s=s, a=pname(a), b=pname(b), m=GA.METRIC_WORD[m])
            calls = [("run_scenario", {"event": e, "place": q, "severity": s if "{s}" in t else "0.6"})]
            if kind == "runcmp": calls.append(("compare", {"metric": m, "a": str(a), "b": str(b)}))
        elif kind == "kb":
            k = pick(list(KB)); q = KBQ[k]
            text = tm("kb").format(k=KB[k][0]) if rng.random() < .35 else {"train": pick(q[:6]), "dev": q[6], "test": q[7]}[split]
            text = text[0].upper() + text[1:]; calls = [("explain", {"topic": k})]
        elif kind == "page":
            p = pick(list(A.PAGES)); text = tm("page").format(p=A.PAGES[p].lower()); calls = [("open_page", {"page": p})]
        elif kind == "view":
            v = pick(list(A.VIEWS)); text = tm("view").format(v=A.VIEWS[v].lower()); calls = [("show_view", {"view": v})]
        elif kind == "high":
            text = tm("high").format(n=site); calls = [("highlight", {"node": site})]
        elif kind == "none":
            text = tm("none").format(n=site.split(" ")[0]); calls = [("none", {})]
        elif kind == "follow":                              # short follow-ups that need the previous plan
            a, b = rng.choice(pols, 2, replace=False); m0, m1 = rng.choice(list(T.METRICS), 2, replace=False)
            st["pending"] = None; mw = GA.METRIC_WORD[str(m1)]
            if rng.random() < .5:
                st["last"] = [("compare", {"metric": str(m0), "a": str(a), "b": str(b)})]; calls = [("compare", {"metric": str(m1), "a": str(a), "b": str(b)})]
                text = [f"And on {mw}?", f"What about {mw}?", f"Same for {mw}", f"Now {mw}", f"How about {mw}?", f"{mw} as well?"][fam]
            else:
                n2 = pick([n for n in names if n != site]); st["last"] = [("lookup_node", {"node": site, "policy": str(a)})]; calls = [("lookup_node", {"node": n2, "policy": str(a)})]
                text = [f"And {n2}?", f"What about {n2}?", f"Same for {n2}", f"Now {n2}", f"How about {n2}?", f"{n2} as well?"][fam]
        else:                                               # questions about the run, worded as in the ask data
            it = pick(["alarm", "compare", "best", "node", "cause", "rule", "whatif"]); a, b = rng.choice(pols, 2, replace=False); m = pick(list(T.METRICS)); v = ""
            if it == "whatif":
                p = GA.WHATIF_PARAM[fam]; v = str(pick(T.WHATIF_GRID[p]))
                calls = [("what_if", {"param": p, "value": v})]
            else:
                calls = [{"alarm": ("explain_alarm", {}), "compare": ("compare", {"metric": m, "a": str(a), "b": str(b)}), "best": ("best_policy", {"metric": m}),
                          "node": ("lookup_node", {"node": site, "policy": str(a)}), "cause": ("cause_path", {}), "rule": ("rule", {})}[it]]
            ek = f"whatif_{p}" if it == "whatif" else it
            if it == "whatif" and more:
                p = pick(list(T.WHATIF_GRID)); v = str(pick(T.WHATIF_GRID[p])); calls = [("what_if", {"param": p, "value": v})]; ek = f"whatif_{p}"
            text = pick(EXTRA_ASK[ek] if more and ek in EXTRA_ASK else GA.Q[it][fam]).format(node=site, a=pname(a), b=pname(b), metric=GA.METRIC_WORD[m], v=v)
        text = noise(text, rng, split)
        ctx = SS.context(netw, kg, rec, st, text)
        if not A.valid(ctx, calls):
            continue
        plan, user = A.fmt(calls), SS.prompt(ctx, rec, st, text)
        if (user, plan) in seen:
            continue
        seen.add((user, plan))
        st2 = dict(st, pending=st["pending"] and dict(st["pending"]))
        R, _, _ = A.execute(calls, st2, mkenv(st2, {"rec": rec}))
        row = {"user": user, "text": text, "plan": plan, "results": R.block(), "answer": AN.reply(R.calls, R.parts), "intent": kind, "tool": calls[0][0],
               "family": fam, "split": split, "rec": idx}
        if split != "train":
            row["ctx"] = {k: ctx[k] for k in ("sites", "policies", "entities", "events", "numbers", "last", "has_run")}; row["pending"] = bool(st["pending"]); row["offer"] = bool(st["offer"])
        out.append(row)
    return out


def _job(a):
    try:
        import torch
        torch.set_num_threads(1)
        return make(*a)
    except Exception as e:  # noqa: BLE001
        print("record", a[1], "skipped:", type(e).__name__, e, flush=True)
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(SEED), required=True)
    ap.add_argument("--records", type=int, default=400)
    ap.add_argument("--questions", type=int, default=40)
    ap.add_argument("--out", default="data/agent")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    f, n = Path(a.out) / f"agent_{a.split}.jsonl", 0
    with mp.get_context("spawn").Pool(a.workers) as p, open(f, "w", encoding="utf-8", newline="\n") as fh:
        for i, rows in enumerate(p.imap(_job, [(a.split, i, a.questions) for i in range(a.records)])):
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
            fh.flush()
            if (i + 1) % 20 == 0 or i + 1 == a.records:
                print(f"{a.split}: {i + 1}/{a.records} companies, {n} examples", flush=True)


if __name__ == "__main__":
    main()
