"""Rule-based planner: turns a message into a plan in the grammar of tools.py. It runs the bot until TRIAD-GPT's agent
checkpoint is installed, and stays as the fallback. `ends_chat` is also used in front of the model, so that a plain
"thank you" always closes the chat and "thank you, now try ..." never does."""
from __future__ import annotations

import re

from ..ask import tools as T
from . import tools as A

THANKS = r"(thank\s*(you|u|yu)|thanks|thankyou|thx|tysm|ty|cheers|much appreciated|appreciate it)"
BYE = r"(good\s*bye|bye( bye)?|see (you|ya)|that('?s| is| will be) (all|it|everything)|i'?m done|we'?re done|end (the )?(chat|conversation)|close (the )?chat)"
FILL = r"(so|very|much|many|a lot|a ton|again|for (your|the|all( the| your)?) ?(help|time|support|assistance|answers?|info(rmation)?)?|really|ok(ay)?|great|perfect|awesome|good|nice|cool|alright|all right|right|well|then|now|bot|triad(-?gpt)?|assistant|sir|madam|buddy|bro|man|dear|that|this|it|was|is|helpful|useful|clear|clearer|explaining|explanation|answering|showing|telling|me|very helpful|interesting|enough|got|done|close|can|have a (good|nice|great) (day|one|evening|night)|for|you|your|my friend|and|no|nothing else|all|i|have|need|what|know)"


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s'%.\-]", " ", t.lower().replace("’", "'"))).strip(" .")


def ends_chat(text, pending=False):
    t = norm(text)
    if not re.search(rf"\b({THANKS}|{BYE})\b", t):
        return False
    if pending and re.match(rf"^(no,? ?{THANKS}|{THANKS} but no)\b", t):      # "no thanks" answers the open proposal
        return False
    if "?" in text:
        return False
    rest = re.sub(rf"\b{THANKS}\b|\b{BYE}\b", " ", t)
    rest = re.sub(rf"\b{FILL}\b", " ", rest)
    return not re.search(r"\w", rest)


SYN = {
    "metric": [("fill_rate", r"fill rate|service level|on time|in stock"), ("res_loss", r"resilience|depth of (the )?shortage|how deep"),
               ("recovery", r"recover|recovery|bounce back|back to normal|time to normal|faster|quicker|speed|sooner"),
               ("peak_backlog", r"peak|backlog|shortage|owed|short of"), ("cost", r"cost|cheap|expens|money|spend|budget|saving|price")],
    "event": [("earthquake", r"earth ?quake|quake|tremor"), ("flood", r"flood"), ("cyclone", r"cyclone|hurricane|typhoon|storm"),
              ("attack", r"attack|missile|piracy|drone"), ("conflict", r"conflict|\bwar\b|fighting"),
              ("demand_surge", r"demand (surge|spike|jump|rise)|surge in demand|panic buying|stockpil"), ("port_congestion", r"congest|port strike|dock strike|strike (at|in)|port closure")],
    "topic": [("universal", r"universal|unseen networks|pretrained once"), ("guard", r"\bguard\b"), ("constraint", r"constraint|lagrang|lambda|multiplier"),
              ("drl_results", r"(drl|happo|learned|reinforcement).*(result|perform|gain|improve|achiev|better)|(result|gain).*(drl|happo|learned)"),
              ("drl", r"\bdrl\b|happo|reinforcement|learned (policy|correction)|residual"), ("override", r"override|\bgate\b"),
              ("triadgpt", r"triad ?-?gpt|language model|\bllm\b|who are you|what are you|are you (an? )?(ai|bot|chatgpt|claude|gemini)"), ("detection", r"\bauc\b|how (good|accurate) is the (detect|alarm|world)|detection quality"),
              ("alarm", r"\btau\b|threshold|how (does|do) (the )?alarm|what is (the|an) alarm|false alarm"), ("world_model", r"world model|\bvae\b|autoencoder|anomal"),
              ("resilience_loss", r"resilience loss"), ("recovery_time", r"recovery time"), ("fill_rate", r"fill rate"),
              ("limitations", r"limitation|weakness|drawback of (the )?(system|triad|paper)|what can'?t"), ("results", r"main result|paper.*(result|find|show)|key (result|finding)|how well does (b6|triad)"),
              ("knowledge_graph", r"knowledge graph|\bkg\b"), ("disruptions", r"(type|kind)s? of disruption|disruption types|transport delay"),
              ("data", r"data ?set|which data|what data|m5|favorita|willems|portwatch"), ("networks", r"which networks|six pipelines|pipelines|serial chain"),
              ("my_policy", r"my (own )?policy|custom policy|your policy"), ("warnings", r"what (is|are) (a |the )?warnings?|how do(es)? (the )?warnings? work"),
              ("b2", r"\bb2\b|base ?-?stock"), ("b5", r"\bb5\b"), ("b6", r"\bb6\b|catch ?-?up"), ("cost", r"weekly cost|what is (the )?cost"), ("triad_sc", r"triad ?-?sc|this (project|system|app|framework)|the framework")],
}


def pick(kind, t):
    return next((k for k, p in SYN[kind] if re.search(p, t)), None)


def find_site(t, sites):
    best = None
    for s in sites:
        for key in (s.lower(), s.lower().split()[0]):
            m = re.search(rf"\b{re.escape(key)}\b", t)
            if m and (best is None or len(key) > best[1]):
                best = (s, len(key))
    return best and best[0]


def find_place(t, ents):
    hit = [e for e in ents if re.search(rf"\b{re.escape(e.lower())}\b", t)]
    if hit:
        return max(hit, key=len)
    alias = {"red sea": "bab el-mandeb strait", "suez": "suez canal", "bab el mandeb": "bab el-mandeb strait", "bab el-mandeb": "bab el-mandeb strait", "hormuz": "strait of hormuz", "malacca": "strait of malacca", "panama": "panama canal"}
    for a, full in alias.items():
        if a in t:
            return next((e for e in ents if e.lower() == full), None)
    return None


def policies_in(t, pols):
    out = []
    for m in re.finditer(r"\bb[256]\b|\bdrl\b|\b(my|our|your) (own |new )?policy\b", t):
        p = "MY" if "policy" in m.group(0) else m.group(0).upper()
        if p in pols and p not in out:
            out.append(p)
    return out


YES = r"^(yes|yeah|yep|yup|sure|ok(ay)?|go ahead|do it|apply( it| that| this| the change)?|please do|sounds good|agreed?|i agree|let'?s do (it|that)|use (it|that|this)|accept( it)?|go for it|make it so|confirm(ed)?)\b"
NO = r"^(no|nope|nah|don'?t( apply| do)?|do not|reject( it)?|cancel( it| that)?|leave it|forget (it|that)|skip( it)?|not now|keep (b6|the current|it as it is|the old))\b"


def plan(text, ctx, st):
    """The plan without TRIAD-GPT: the trained intent model (intent.py) when it is sure, else the keyword rules."""
    from . import intent
    pend, last = bool(st.get("pending") or st.get("offer")), ctx.get("last") or []
    if ends_chat(text, pend):
        return [("end_chat", {})]
    lab, p = intent.classify(text, ctx["sites"], ctx["entities"], ("1" if st.get("pending") else "2" if st.get("offer") else "0") + ("r" if ctx.get("has_run") else ""), last[-1][0] if last else "nothing")
    if lab in ("end_chat", "none"):                          # the chat closes only through ends_chat
        lab, p = lab, 0.0 if lab == "end_chat" else p
    t = norm(text)
    if re.search(r"\b(news|headlines?)\b", t):                 # a wish about the policy, or a question about the method, not about today
        if re.search(r"\b(trust|believe|rely on)\b", t) and not t.startswith(("can", "is", "are")):
            g = "weaker_warning" if re.search(r"\b(not|don'?t|dont|never|less|hardly)\b", t) else "stronger_warning"
            return [("adjust", {"goal": g, "strength": intent.size(t), "site": "all"})]
        if re.search(r"^(how|where|why) (do|does|is|are) (you |we |the )?(use|news|the news)\b", t) and not re.search(r"fresh|recent|old|today", t):
            return [("explain", {"topic": "warnings"})]
        if re.search(r"^(ok |okay |now |please |can you )?(run|test|simulate|try|play)\b", t):
            lab, p = "run_news", 1.0
    if len(set(policies_in(t, ["B2", "B5", "B6"]))) == 3 and ctx.get("has_run"):      # all policies side by side
        return [("run_summary", {})]
    if pend and re.match(NO, t) and len(t.split()) < 9 and not re.search(r"\bbut\b|\d|\bonly\b", t):
        return [("reject", {})]
    if pend and t in ("fine", "alright", "all right", "good", "great", "perfect", "okay then", "ok then", "fine then"):
        return [("apply", {})]
    calls = intent.fill(lab, text, ctx, st) if lab and lab != "end_chat" else None
    if calls and not A.valid(ctx, calls):
        calls = None
    if calls and p >= SURE:
        return calls
    old = rules_plan(text, ctx, st)
    if old != [("none", {})]:
        return old
    if calls and p >= MAYBE:
        return calls
    return [("none", {})] if lab == "none" else [("clarify", {})]      # ask back instead of refusing


SURE, MAYBE = .5, .3


def rules_plan(text, ctx, st):
    """-> list of calls. ctx as in tools.slots, plus 'last' (the previous plan) and 'names'."""
    t = norm(text)
    pols, sites, last = list(ctx["policies"]), list(ctx["sites"]), (ctx.get("last") or [])
    nums = [float(x) for x in re.findall(r"(?<![a-z\d])\d+(?:\.\d+)?", t)]
    pend = bool(st.get("pending") or st.get("offer"))
    if ends_chat(text, pend):
        return [("end_chat", {})]
    t = re.sub(rf"^(ok(ay)?|great|good|{THANKS})\b[ ,.]*(but |and |now )?", "", t) or t
    if re.match(r"^(hi|hello|hey|good (morning|afternoon|evening)|namaste|greetings)\b", t) and len(t.split()) <= 5:
        return [("greet", {})]
    if re.search(r"^(help|what can you do|how (do|can) (i|you) (use|help)|what (can|should) i ask)", t):
        return [("help", {})]
    ts = re.sub(r"\b(too|so|as) (much|many|far|big|strong(ly)?)\b", " ", t)
    strength = "large" if re.search(r"\b(a lot|much|far|way|big|huge|drastic|strong(ly)?|significant|double|half)\b", ts) else "small" if re.search(r"\b(slight|little|bit|small|tiny|marginal|somewhat)", t) else "medium"
    site, metric, ps = find_site(t, sites), pick("metric", t), policies_in(t, pols)

    if re.search(r"\b(undo|reset|start over|go back to b6|back to b6|remove my changes|original policy|revert)\b", t):
        return [("reset", {})]
    if pend and re.match(YES, t) and not re.search(r"\b(but|only|instead)\b", t):
        return [("apply", {})]
    # follow-ups on a tested change: "smaller", "even more", "only at Antwerp"
    lastadj = next((kw for n, kw in reversed(last) if n == "adjust"), None)
    goal = _goal(t)
    if lastadj and not goal:
        if re.search(r"\b(smaller|less|softer|gentler|half of that|not so much|smaller step|a little|a bit|slightly)\b", t):
            return [("adjust", dict(lastadj, strength={"large": "medium"}.get(lastadj["strength"], "small")))]
        if re.search(r"\b(bigger|more|stronger|further|even more|larger|go further)\b", t) and not metric:
            return [("adjust", dict(lastadj, strength={"small": "medium"}.get(lastadj["strength"], "large")))]
        if site and re.search(r"\bonly|just|instead|what about\b", t) and "stock" in lastadj["goal"]:
            return [("adjust", dict(lastadj, site=site))]
    if pend and re.match(NO, t) and not goal:
        return [("reject", {})]
    if re.match(r"^(apply|use) (it|that|this|the change)", t):
        return [("apply", {})]

    ev, place = pick("event", t), find_place(t, ctx["entities"])
    if ev and (place or site) and not re.search(r"\b(why|how did|what happened|explain)\b", t):
        place = place or next((e for e in ctx["entities"] if e.lower() == str(ctx.get("city", {}).get(site, "")).lower()), None)
        sev = next((n for n in nums if 0 < n <= 1), None)
        if sev is None:
            sev = 0.9 if re.search(r"severe|huge|massive|major|terrible|strong", t) else 0.3 if re.search(r"mild|small|minor|light", t) else 0.6
        if place:
            out = [("run_scenario", {"event": ev, "place": place, "severity": f"{sev:g}" if sev != 1 else "1.0"})]
            if len(ps) == 2:
                out.append(("compare", {"metric": metric or "peak_backlog", "a": ps[0], "b": ps[1]}))
            elif re.search(r"best|which policy|recommend|suggest", t):
                out.append(("best_policy", {"metric": metric or "recovery"}))
            return out

    if re.search(r"\bwhat if|suppose|imagine|rerun|had been|instead\b", t) and nums:
        n = nums[0]
        p = "confidence" if "confiden" in t else "lead_weeks" if re.search(r"warning|notice|earlier|lead", t) else "severity" if ("sever" in t or n <= 1) else "duration"
        lo, hi = T.PARAMS[p]
        if lo <= n <= hi:
            return [("what_if", {"param": p, "value": f"{int(n)}" if p in ("lead_weeks", "duration") else f"{n:g}"})]

    if goal:
        return [("adjust", {"goal": goal, "strength": strength, "site": site if site and "stock" in goal else "all"})]
    if re.search(r"\b(optimi[sz]e|find (me )?(a |the )?(better|best|cheaper|faster)|improve|make (it|the policy|b6|this) (cheaper|faster|better|recover|quicker)|reduce (the )?(cost|recovery|backlog|shortage)|cut (the )?(cost|recovery|backlog|shortage)|lower (the )?(cost|recovery|backlog)|recover (faster|sooner|quicker)|cheaper|raise (the )?fill|less backlog|fewer shortages|too (expensive|slow|costly)|costs? too much|takes? too long)\b", t):
        m = "cost" if re.search(r"cheap|expens|costs? too|too costly|(reduce|cut|lower) (the )?cost", t) else "fill_rate" if "fill" in t else "res_loss" if re.search(r"backlog|shortage|resilience", t) else "recovery" if re.search(r"recover|fast|slow|quick|long", t) else "cost" if metric == "cost" and not re.search(r"without|no more than|at most|within", t) else "recovery"
        lim = next((f"{n:g}" for n in nums if n <= 50), None) if re.search(r"%|percent|more than|at most|within|up to", text.lower()) else None
        if lim is None:
            lim = "0" if re.search(r"without (spending|costing|extra|raising|more|any)|same cost|no extra", t) else "none" if re.search(r"whatever|any cost|at all costs|no matter|don'?t care (about|what)", t) else "2"
        if lim not in dict(A.slots(dict(ctx, numbers=nums))["optimise"])["max_cost"]:
            lim = "2"
        return [("optimise", {"metric": m, "max_cost": lim})]

    if re.search(r"\b(open|go to|take me to|show me the|navigate to)\b", t) or re.search(r"\bswitch to\b", t):
        for v, pat in (("flow", r"flow"), ("map", r"\bmap\b"), ("globe", r"globe")):
            if re.search(pat, t):
                return [("show_view", {"view": v})]
        for p, pat in (("prepare", r"prepar"), ("signal", r"signal|news"), ("world", r"world model"), ("decide", r"decision"), ("outcome", r"outcome|chart|curve"), ("report", r"report"), ("company", r"company")):
            if re.search(pat, t):
                return [("open_page", {"page": p})]
    if site and re.search(r"\b(highlight|where is|point to|locate|find)\b", t):
        return [("highlight", {"node": site})]

    if re.search(r"\b(recommend|suggest|which policy|what policy|best policy|should (we|i) (use|choose|pick|go with)|advise|your advice|what do you think)\b", t) and len(ps) < 2:
        if re.search(r"\b(in this run|this run|this scenario|just now|here)\b", t):
            return [("best_policy", {"metric": metric or "recovery"})]
        pr = "balanced" if re.search(r"balanc|both|overall|trade", t) or metric is None else "res_loss" if metric == "peak_backlog" else metric
        return [("recommend", {"priority": pr})]
    prefer = re.search(r"\b(prefer|rather|why not|why don'?t we|instead of|trade ?-?offs?|pros and cons|advantages?|benefits?|drawbacks?|worth it|better off|switch to|weigh|like)\b", t)
    two = [p for p in ps if p != "DRL"]
    if two and (prefer or (len(two) == 2 and not ctx.get("has_run"))):
        a, b = (two + [("B6" if two[0] != "B6" else "B2")])[:2]
        return [("weigh", {"a": a, "b": b})]
    if len(ps) == 2:
        return [("compare", {"metric": metric or "peak_backlog", "a": ps[0], "b": ps[1]})]
    if len(ps) == 1 and "MY" in ps and len(pols) > 3 and metric:
        return [("compare", {"metric": metric, "a": "MY", "b": "B6"})]
    # definitions come before run questions: "what is ...", "how does ... work"
    define = re.search(r"^(what|who|how|why|explain|tell me|describe|define|which|is|are|does|do|can|did)\b", t) and re.search(r"\b(what (is|are|does|do)|how (does|do|is|are|was|were|good|accurate|well)|who are|explain|tell me about|describe|define|mean|which|why (is|do|does|use)|(is|are|does|did) (the |b[256])?)\b", t)
    topic = pick("topic", t)
    here = re.search(r"\b(here|this run|our|this week|did|fire|fired|happened|went off)\b", t)
    rel = re.search(r"stock|backlog|happen|how|short|hit|about|doing|status|number|inventory|under|site|affected|run out|summar|report|bad", t)
    if site and (rel or len(t.split()) <= 4) and not re.search(r"weather|salary|population|hotel|restaurant|tourist|news in", t) and not (define and topic and topic not in ("cost",)):
        return [("lookup_node", {"node": site, "policy": ps[0] if ps else ("MY" if "MY" in pols else "B6")})]
    if re.search(r"\b(alarm|detect)", t) and (here or re.search(r"\bwhy|when\b", t)) and not re.search(r"\btau\b|threshold", t):
        return [("explain_alarm", {})]
    if re.search(r"\b(reach|affect|hit|path|spread|disrupted|impact)\b", t) and re.search(r"event|disruption|network|lane|site|we|us|our", t) and not re.search(r"types?|kinds?", t):
        return [("cause_path", {})]
    if re.search(r"\b(rule|settings?|parameters?|a_w|a_c)\b", t) and not (topic in ("guard",)):
        return [("rule", {})]
    if define and topic:
        return [("explain", {"topic": topic})]
    if metric and re.search(r"\b(best|win|top|rank|better|which)\b", t):
        return [("best_policy", {"metric": metric})]
    # short follow-ups: "and on cost?", "what about B5?"
    if last and len(t.split()) <= 6:
        n, kw = last[-1]
        if n == "compare" and metric:
            return [("compare", dict(kw, metric=metric))]
        if n == "best_policy" and metric:
            return [("best_policy", {"metric": metric})]
        if n == "recommend" and metric:
            return [("recommend", {"priority": "res_loss" if metric == "peak_backlog" else metric})]
        if n == "lookup_node" and ps:
            return [("lookup_node", dict(kw, policy=ps[0]))]
    if topic and (define or len(t.split()) <= 4):
        return [("explain", {"topic": topic})]
    if metric and re.search(r"\b(matters?|care|priority|important|prefer|focus)\b", t):
        return [("recommend", {"priority": "res_loss" if metric == "peak_backlog" else metric})]
    if re.search(r"\b(i )?agree|makes sense|sounds (good|fine|right)|good (choice|idea)|(that|it)'?s? (is )?(fine|good|ok)|happy with|i like (it|this|that)|keep (it|b6)\b", t):
        return [("ack", {})]
    if re.search(r"\bbalance", t):
        return [("recommend", {"priority": "balanced"})]
    return [("none", {})]


def _goal(t):
    """The policy change an opinion or a request implies, or None."""
    much = r"(too much|too many|excess|so much|overstock|over stocked|too high|too big|too large|too aggressive|too strong)"
    little = r"(too little|too few|not enough|understock|under stocked|too low|too small|too weak|too cautious|insufficient)"
    up = r"(raise|increase|more|higher|bigger|larger|stronger|boost|add|build up|hold more|keep more|double)"
    down = r"(reduce|cut|lower|less|smaller|decrease|weaker|trim|shrink|hold less|keep less|drop|halve|slash|fewer)"
    for noun, a, b in ((r"catch ?-?up|catching up", "stronger_catch_up", "weaker_catch_up"),
                       (r"warnings?", "stronger_warning", "weaker_warning"),
                       (r"stocks?|inventory|buffers?|safety stock|s level|stock target|goods|tied up", "more_stock", "less_stock")):
        if not re.search(rf"\b({noun})\b", t):
            continue
        if re.search(rf"\b(out of stock|in stock|stock level at|run out)\b", t) and not re.search(rf"\b({up}|{down}|{much}|{little})\b", t):
            continue
        if re.search(rf"\b{much}\b", t) or re.search(r"react(s|ing)? too (strongly|much)", t):
            return b
        if re.search(rf"\b{little}\b", t):
            return a
        if re.search(rf"\b{down}\b", t):
            return b
        if re.search(rf"\b{up}\b", t):
            return a
        if noun.startswith("warn") and re.search(r"\b(ignore|useless|don'?t trust|unreliable|trust .* less)\b", t):
            return b
        if noun.startswith("warn") and re.search(r"\b(trust|rely on|take .* seriously|act on)\b", t):
            return a
    if re.search(r"over ?-?react|too (aggressive|jumpy|nervous)", t):
        return "weaker_catch_up"
    if re.search(r"under ?-?react|not aggressive enough|too (passive|timid)|react (more|harder)", t):
        return "stronger_catch_up"
    return None
