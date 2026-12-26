"""eval_ask.py - TRIAD-GPT on the ask job: dev (choose the plan score) or the frozen test (once).

  --split dev  : data in ../sft/data/ask/ask_dev.jsonl + ask_dev_records.jsonl; run with --score sum and --score mean,
                 the one with the higher dev plan match is written into ASK_rule.md before the freeze
  --split test : ../test_ask/ask_test.jsonl + ask_test_records.jsonl; checks ASK_freeze.sha256.txt and the LF hashes in
                 ASK_rule.md, refuses to overwrite an earlier test output (one run only)
Writes ../logs/ask_<split>_<name>_<score>.json and _preds.jsonl (preds are paired with eval_ask_ollama.py by id).
Run: python eval_ask.py --ckpt ../ckpt/ask1/triadgpt_ask1_epoch2.pt --split dev --score sum
"""
import argparse
import hashlib
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
V4 = os.path.abspath(os.path.join(ROOT, ".."))
for sub in ("model", "tok"):
    sys.path.insert(0, os.path.join(ROOT, sub))
sys.path.insert(0, HERE)
from tokenizer import TriadTokenizer  # noqa: E402
from gpt import GPT, GPTConfig  # noqa: E402
import ask_core as C  # noqa: E402
import ask_decode as D  # noqa: E402

RULE = os.path.join(V4, "ASK_rule.md")
FREEZE = os.path.join(V4, "ASK_freeze.sha256.txt")


def load_model(path, device):
    """Same loader as eval_v4.py (fp16 on GPU)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = {k: ck["config"][k] for k in ("block_size", "vocab_size", "n_layer", "n_head", "n_embd")}
    m = GPT(GPTConfig(**cfg))
    m.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()})
    m.to(device).eval()
    if device == "cuda":
        m.half()
    return m


def sha(path, lf=False):
    data = open(path, "rb").read()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if lf else data).hexdigest()


def paths(split):
    if split == "dev":
        d = os.path.join(ROOT, "sft", "data", "ask")
        return os.path.join(d, "ask_dev.jsonl"), os.path.join(d, "ask_dev_records.jsonl")
    d = os.path.join(ROOT, "test_ask")
    return os.path.join(d, "ask_test.jsonl"), os.path.join(d, "ask_test_records.jsonl")


def guard_test(files, ckpt):
    if not os.path.exists(FREEZE):
        sys.exit("STOP: ASK_freeze.sha256.txt not found - run freeze_ask.bat first.")
    frozen = open(FREEZE, encoding="utf-8", errors="replace").read().lower()
    rule = open(RULE, encoding="utf-8").read()
    for p in list(files) + [ckpt, os.path.abspath(__file__), os.path.join(HERE, "ask_core.py"),
                            os.path.join(HERE, "ask_decode.py")]:
        if sha(p) not in frozen:
            sys.exit(f"STOP: {p} is not as frozen in ASK_freeze.sha256.txt.")
    for p in files:
        if sha(p, lf=True) not in rule:
            sys.exit(f"STOP: LF hash of {os.path.basename(p)} is not in ASK_rule.md.")


def summarise(rows):
    n = len(rows)
    f = lambda k: sum(float(r[k]) for r in rows) / max(1, n)
    by = {}
    for r in rows:
        by.setdefault(r["intent"], []).append(r)
    return {"n": n, "plan_match": f("plan_match"), "plan_valid": f("plan_valid"), "faithful_first_try": f("faithful"),
            "faithful_after_retry": sum(not r["unsupported_final"] for r in rows) / max(1, n),
            "key_recall": f("key_recall"), "correct": f("correct"),
            "by_intent": {k: {"n": len(v), "plan_match": sum(x["plan_match"] for x in v) / len(v),
                              "correct": sum(x["correct"] for x in v) / len(v)} for k, v in sorted(by.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--score", choices=["sum", "mean"], default="sum")
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    items_p, recs_p = paths(a.split)
    if a.split == "test":
        guard_test([items_p, recs_p], a.ckpt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(a.ckpt, device)
    tok = TriadTokenizer(os.path.join(ROOT, "tok", "triad_bpe.json"))
    items, recs = C.load_test(items_p, recs_p)
    items = items[:a.n] if a.n else items
    logs = os.path.join(ROOT, "logs")
    os.makedirs(logs, exist_ok=True)
    stem = f"ask_{a.split}_{os.path.splitext(os.path.basename(a.ckpt))[0]}_{a.score}"
    out = os.path.join(logs, stem + ".json")
    if a.split == "test" and os.path.exists(out):
        sys.exit(f"STOP: {out} exists - the ask test is run once.")
    pf = open(os.path.join(logs, stem + "_preds.jsonl"), "w", encoding="utf-8")
    rows, t0 = [], time.time()
    for i, it in enumerate(items):
        t1 = time.time()
        cands = recs[it["rec"]]["cands"]
        plan, plan_ids, _ = D.choose_plan(model, tok, it["user"], list(cands), device, score=a.score)
        ans, bad, first_ok, attempts = D.answer(model, tok, it["user"], plan_ids, cands[plan]["results"],
                                                cands[plan]["values"], device)
        sc = C.score_item(it, cands, plan, ans)
        sc["faithful"] = first_ok                       # first-try faithfulness (before the retry)
        r = {"id": i, "rec": it["rec"], "intent": it["intent"], "family": it["family"], "gold_plan": it["plan"],
             "plan": plan, "answer": ans, "gold_answer": it["answer"], "attempts": attempts,
             "unsupported_final": bad, **sc, "seconds": round(time.time() - t1, 2)}
        rows.append(r)
        pf.write(json.dumps(r, ensure_ascii=False) + "\n")
        pf.flush()
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(items)}  plan {sum(x['plan_match'] for x in rows) / len(rows):.3f}  "
                  f"correct {sum(x['correct'] for x in rows) / len(rows):.3f}  ({(time.time() - t0) / 60:.1f} min)",
                  flush=True)
    s = {"checkpoint": a.ckpt, "split": a.split, "score": a.score, **summarise(rows),
         "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2], "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(s, open(out, "w"), indent=1)
    print(json.dumps(s, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
