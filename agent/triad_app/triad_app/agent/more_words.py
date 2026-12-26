"""Swaps the wordings of phrases3.py into 45 % of the training rows of the same kind. Plan, results and reply stay.
Run once, after more_kb.py: python -m triad_app.agent.more_words <file>"""
import json
import sys

import numpy as np

from .phrases3 import WORDS

if __name__ == "__main__":
    f, rng = sys.argv[1], np.random.default_rng(78)
    rows, n = [json.loads(x) for x in open(f, encoding="utf-8")], 0
    assert not any(r.get("reworded") for r in rows), "already done"
    for r in rows:
        w = WORDS.get(r["intent"])
        if w and rng.random() < .45:
            t = w[int(rng.integers(len(w)))]
            t = t if rng.random() < .5 else t[0].upper() + t[1:]
            r.update(user=r["user"][:r["user"].rindex("\nUSER: ")] + "\nUSER: " + t, text=t, reworded=1); n += 1
    with open(f, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(n, "rows reworded")
