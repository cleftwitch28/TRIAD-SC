"""eval_agent_ollama.py - Gemma 4 31B (Ollama, temperature 0) on the same agent test, with the same tools, ONCE.
Gemma sees the tool grammar, one worked example per kind of message from DEV, and the same USER block as TRIAD-GPT. It
writes the plan; then it writes the reply from the gold RESULTS, as TRIAD-GPT does in eval_agent.py. All plans come first,
then all replies, so that Ollama keeps the long prompt in memory. A run that stops continues from the last saved message.
Dry run on DEV (any time):  python eval_agent_ollama.py --split dev --n 20"""
import argparse
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_agent import FREEZE, WORK, sha  # noqa: E402  (also sets the import paths)
import agent_core as C  # noqa: E402
from triad_app.agent import tools as A  # noqa: E402

TOOLS = f"""You are the planner of a supply chain assistant. Reply with the plan only: one call, or two joined by "; ".
SITES, PLACES and POLICIES must be copied exactly from the lists in the message. MY is the user's own policy.
adjust(goal, strength, site): the user has an opinion about the policy or asks to change it. goal is one of {', '.join(k for k in ('less_stock', 'more_stock', 'stronger_warning', 'weaker_warning', 'stronger_catch_up', 'weaker_catch_up'))}; strength small, medium, large (medium if not said) or the percentage or size that the user typed; site is a site or all. After "smaller" or "more", repeat the LAST adjust with the next strength.
optimise(metric, max_cost): find a better setting. metric is cost, recovery, res_loss or fill_rate; max_cost is the allowed extra cost in %, none for no limit, 2 if not said.
weigh(a, b): overall gains and losses of policy a over b. compare(metric, a, b): one metric in the current run (cost, peak_backlog, recovery, fill_rate, res_loss). best_policy(metric): best in the current run.
recommend(priority): which policy to use. priority is cost, recovery, res_loss, fill_rate or balanced (balanced if not said).
set_size(setting, value): the user names an exact order size; setting is warning or catch_up. Two stock changes at two sites are two adjust calls, the one with less stock first.
apply(), reject(): the answer to what is WAITING, a change or an offer. reset(): undo all changes.
run_scenario(event, place, severity): event is earthquake, flood, cyclone, attack, conflict, port_congestion or demand_surge; severity 0.1 to 1.0, 0.6 if not said. event or place is any if the user does not name it. A test of "this policy" on a disruption is run_scenario(...); cope(policy=current).
lookup_node(node, policy), explain_alarm(), cause_path(), rule(): facts of the current run. what_if(param, value): rerun with another severity, lead_weeks, duration or confidence.
explain(topic): a question about the project itself. topic is one of {', '.join(A.KB)}.
cope(policy): can a policy handle or overcome the disruption, does it recover; policy is a policy name or current (this policy, the final policy, my policy). value(metric, policy): one number.
run_summary(): what happened in the current run, all policies. worst_site(): the site hit hardest. next_step(): what to do now. recap(): which policy and settings are in use.
why(): the reason for the LAST result. sure(): how certain it is. simplify(): say it more simply. clarify(): the message is too vague to act on. sorry(): the user complains about the answer.
open_page(page): {', '.join(A.PAGES)}. show_view(view): {', '.join(A.VIEWS)}. highlight(node).
greet(), ack() (the user agrees or comments), help(), none() (outside this app), end_chat() (a thank you or goodbye with no further request)."""
WRITE = """You are the assistant. Reply to the user's message from the numbered RESULTS in one to five sentences. Say what is gained and what is lost, and give the advice in RESULTS. Use only numbers shown in RESULTS, written as shown. Reply with the answer only."""


CTX, OUT = 24576, 900                                        # window and longest answer, in tokens


def ask(llm, system, user):
    """One call at temperature 0. Stops if the prompt does not fit, because Ollama would cut it without a word."""
    body = {"model": llm.model, "stream": False, "think": False, "keep_alive": "60m", "options": {"temperature": 0.0, "num_predict": OUT, "num_ctx": CTX},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    for k in range(3):
        try:
            q = urllib.request.Request(llm.url + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            d = json.loads(urllib.request.urlopen(q, timeout=3600).read()); break
        except Exception as e:  # noqa: BLE001
            if k == 2:
                sys.exit(f"STOP: Ollama did not answer ({type(e).__name__}). Start the same command again, it continues where it stopped.")
            llm._ensure_server(); time.sleep(10)
    if d.get("prompt_eval_count", 0) + OUT >= CTX:
        sys.exit(f"STOP: the prompt has {d['prompt_eval_count']} tokens and does not fit in {CTX}")
    return (d.get("message") or {}).get("content") or ""


def short(user):
    """The message without the lists of names: the RESULTS already hold every name that a reply needs."""
    return "\n".join(x for x in user.split("\n") if not x.startswith(("SITES:", "PLACES:", "POLICIES:")))


def stage(name, path, data, call):
    """Run call on every message, one saved line each; lines saved by an earlier, stopped run are kept."""
    done = [json.loads(x) for x in open(path, encoding="utf-8") if x.endswith("\n")] if os.path.exists(path) else []
    if any(d["text"] != r["text"] for d, r in zip(done, data)):
        sys.exit(f"STOP: {path} belongs to other messages")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in done)
    t0, n0 = time.time(), len(done)
    for i in range(n0, len(data)):
        t1 = time.time(); raw = call(data[i])
        done.append({"text": data[i]["text"], "raw": raw, "seconds": round(time.time() - t1, 2)})
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(done[-1], ensure_ascii=False) + "\n")
        if (i + 1) % 10 == 0 or i + 1 == len(data) or i == n0:
            e = (time.time() - t0) / (i + 1 - n0); print(f"{name} {i + 1}/{len(data)}, {e:.0f} s each, {e * (len(data) - i - 1) / 3600:.1f} h left in this part", flush=True)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--n", type=int); ap.add_argument("--model", default="gemma4:31b")
    a = ap.parse_args()
    dev_f = os.path.join(WORK, "sft", "data", "agent", "agent_dev.jsonl")
    f = dev_f if a.split == "dev" else os.path.join(WORK, "test_agent", "agent_test.jsonl")
    stem = os.path.join(WORK, "logs", f"agent_{a.split}_{a.model.replace(':', '_')}"); os.makedirs(os.path.dirname(stem), exist_ok=True)
    if a.split == "test":
        frozen = open(FREEZE, encoding="utf-8").read() if os.path.exists(FREEZE) else sys.exit("STOP: run freeze_agent.py first")
        if any(sha(p) not in frozen for p in (f, __file__, dev_f)):
            sys.exit("STOP: a file is not as frozen")
        if os.path.exists(stem + ".json"):
            sys.exit("STOP: the test is run once")
    sys.path.insert(0, os.environ.get("TRIAD_SC_DIR") or os.path.abspath(os.path.join(WORK, "..", "..", "triad_sc")))
    import triad.llm as L
    llm = L.OllamaLLM(model=a.model)
    if not llm._ping():
        sys.exit("STOP: Ollama is not answering on " + llm.url)
    ex = {}
    for x in open(dev_f, encoding="utf-8"):
        r = json.loads(x); ex.setdefault(r["intent"], r)
    plan_sys = TOOLS + "\n\nExamples:\n\n" + "\n\n".join(f"{r['user']}\nPLAN: {r['plan']}" for r in ex.values())
    write_sys = WRITE + "\n\nExamples:\n\n" + "\n\n".join(f"{short(r['user'])}\nPLAN: {r['plan']}\nRESULTS:\n{r['results']}\nANSWER: {r['answer']}" for r in ex.values() if r["results"])
    data = [json.loads(x) for x in open(f, encoding="utf-8")]
    if a.split == "dev":
        data = [r for r in data if r not in ex.values()]
    data = data[:a.n]
    P = stage("plan", stem + "_raw_plan.jsonl", data, lambda r: ask(llm, plan_sys, r["user"] + "\nPLAN:"))
    W = stage("reply", stem + "_raw_reply.jsonl", data, lambda r: ask(llm, write_sys, f"{short(r['user'])}\nPLAN: {r['plan']}\nRESULTS:\n{r['results']}\nANSWER:").strip() if r["results"] else r["answer"])
    rows = []
    with open(stem + "_preds.jsonl", "w", encoding="utf-8") as out:
        for i, (r, p, w) in enumerate(zip(data, P, W)):
            plan, ctx = C.clean(p["raw"].replace("PLAN:", "")), dict(r["ctx"], city={})
            if plan and not A.valid(ctx, A.parse(plan)):
                plan = ""
            q = {"id": i, "rec": r["rec"], "intent": r["intent"], "text": r["text"], "gold_plan": r["plan"], "raw": p["raw"], "plan": plan, "gold_answer": r["answer"], "answer": w["raw"],
                 **C.score(r, plan, w["raw"]), "seconds": round(p["seconds"] + w["seconds"], 2)}
            rows.append(q); out.write(json.dumps(q, ensure_ascii=False) + "\n")
    s = {"model": llm.name, "split": a.split, **C.summary(rows), "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2]}
    json.dump(s, open(stem + ".json", "w"), indent=1); print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
