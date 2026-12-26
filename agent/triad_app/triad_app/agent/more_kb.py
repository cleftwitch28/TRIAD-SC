"""Adds the EXTRA_KB questions to agent_train.jsonl: each is asked six times, in the chat situations of rows already there
(no simulation needed, the reply is the knowledge entry). Run once after gen_agent.py: python -m triad_app.agent.more_kb <file>"""
import json
import sys

import numpy as np

from .kb import KB
from .phrases import EXTRA_KB

f, rng = sys.argv[1], np.random.default_rng(77)
rows = [json.loads(x) for x in open(f, encoding="utf-8")]
assert not any(r.get("added") for r in rows), "already added"
base = [r for r in rows if r["intent"] in ("kb", "ask", "none")]
new = []
for k, qs in EXTRA_KB.items():
    for q in qs:
        for i in range(6):
            r, t = base[int(rng.integers(len(base)))], q if i % 2 == 0 else q.lower().rstrip("?")
            new.append(dict(r, user=r["user"][:r["user"].rindex("\nUSER: ")] + "\nUSER: " + t, text=t, plan=f"explain(topic={k})", results=f"[1] {KB[k][0]} = {KB[k][1]}", answer=KB[k][1], intent="kb", tool="explain", added=1))
with open(f, "a", encoding="utf-8", newline="\n") as fh:
    fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
print(len(new), "added")
