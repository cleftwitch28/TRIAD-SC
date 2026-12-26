"""eval_agent.py - TRIAD-GPT (or the CPU planner with --rules) on the agent job. The planner and writer are the app's own
(triad_app/agent/llm.py), so what is scored is what runs in the app.
  python eval_agent.py --ckpt ../ckpt/agent1/triadgpt_agent1_epoch2.pt --split dev
The test split asks for the freeze file and is written once."""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.abspath(os.path.join(HERE, ".."))
_UP = os.path.abspath(os.path.join(WORK, "..", ".."))         # the folder that holds the triad_app package: bundle or laptop
ROOT = next((r for r in (os.environ.get("TRIAD_APP_ROOT", ""), _UP, os.path.join(_UP, "triad_app")) if os.path.exists(os.path.join(r, "triad_app", "agent", "nlu.py"))), _UP)
for p in (ROOT, os.path.join(WORK, "model"), os.path.join(WORK, "tok"), HERE):
    sys.path.insert(0, p)
import agent_core as C  # noqa: E402
from triad_app.agent import nlu, tools as A  # noqa: E402

FREEZE = os.path.join(WORK, "..", "AGENT_freeze.sha256.txt")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--rules", action="store_true")
    ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--n", type=int)
    ap.add_argument("--file", help="another dev file"); ap.add_argument("--tag", default=""); ap.add_argument("--news", action="store_true", help="a checkpoint trained on the news calls")
    a = ap.parse_args()
    f = os.path.join(WORK, "sft", "data", "agent", "agent_dev.jsonl") if a.split == "dev" else os.path.join(WORK, "test_agent", "agent_test.jsonl")
    if a.file and a.split == "dev": f = a.file
    name = "rules" if a.rules else os.path.splitext(os.path.basename(a.ckpt))[0]
    logs = os.path.join(WORK, "logs"); os.makedirs(logs, exist_ok=True)
    stem = os.path.join(logs, f"agent_{a.split}{a.tag}_{name}")
    if a.split == "test":
        frozen = open(FREEZE, encoding="utf-8").read() if os.path.exists(FREEZE) else sys.exit("STOP: run freeze_agent.py first")
        for p in [f, __file__] + ([a.ckpt] if a.ckpt else []):
            if sha(p) not in frozen:
                sys.exit(f"STOP: {p} is not as frozen")
        if os.path.exists(stem + ".json"):
            sys.exit("STOP: the test is run once")
    data = [json.loads(x) for x in open(f, encoding="utf-8")][:a.n]
    m = None
    if not a.rules:
        import torch
        from eval_ask import load_model
        from tokenizer import TriadTokenizer
        from triad_app.agent.llm import Model
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = Model(load_model(a.ckpt, dev), TriadTokenizer(os.path.join(WORK, "tok", "triad_bpe.json")), dev, news=a.news)
    rows, t0 = [], time.time()
    with open(stem + "_preds.jsonl", "w", encoding="utf-8") as out:
        for i, r in enumerate(data):
            t1, ctx = time.time(), dict(r["ctx"], city={})
            ctx["last"] = [(n, k) for n, k in ctx["last"]]
            if m:
                calls, _ = m.plan(r["user"], ctx)
                rep = m.write(r["user"], m.tok.encode(f"PLAN: {r['plan']}\nRESULTS:"), r["results"])
            else:
                calls, rep = nlu.plan(r["text"], ctx, {"pending": r["pending"], "offer": r["offer"]}), r["answer"]
            plan = A.fmt(calls) if A.valid(ctx, calls) else ""
            q = {"id": i, "rec": r["rec"], "intent": r["intent"], "text": r["text"], "gold_plan": r["plan"], "plan": plan, "gold_answer": r["answer"], "answer": rep,
                 **C.score(r, plan, rep), "seconds": round(time.time() - t1, 2)}
            rows.append(q); out.write(json.dumps(q, ensure_ascii=False) + "\n")
            if (i + 1) % 50 == 0:
                s = C.summary(rows); print(f"{i + 1}/{len(data)} plan {s['plan_match']:.3f} reply {s['reply_ok']:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    s = {"model": name, "split": a.split, **C.summary(rows), "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2]}
    json.dump(s, open(stem + ".json", "w"), indent=1); print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
