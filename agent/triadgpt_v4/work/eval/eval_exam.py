"""eval_exam.py - free-form exam messages (pattern on the plan). Plans only. Args: checkpoint, 'news' or '-', exam jsonl."""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); WORK = os.path.join(HERE, ".."); sys.path[:0] = [os.path.join(WORK, "..", ".."), os.path.join(WORK, "model"), os.path.join(WORK, "tok"), HERE]
import torch
from eval_ask import load_model
from tokenizer import TriadTokenizer
from triad_app.agent import tools as A
from triad_app.agent.llm import Model
dev = "cuda" if torch.cuda.is_available() else "cpu"; m = Model(load_model(sys.argv[1], dev), TriadTokenizer(os.path.join(WORK, "tok", "triad_bpe.json")), dev, news=sys.argv[2] == "news")
ok, n = {}, {}
for x in open(sys.argv[3], encoding="utf-8"):
    r = json.loads(x); r["ctx"]["last"] = [(a, b) for a, b in r["ctx"]["last"]]; p = A.fmt(m.plan(r["user"], r["ctx"])[0]); g = bool(re.match(r["pat"], p)); e = r["exam"]; ok[e] = ok.get(e, 0) + g; n[e] = n.get(e, 0) + 1
    if not g: print(f"EXAM{e} miss | {r['text']} | want {r['pat'][:60]} | got {p}")
print("EXAMS", {f"exam{e}": [ok[e], n[e], round(ok[e] / n[e], 3)] for e in n})
