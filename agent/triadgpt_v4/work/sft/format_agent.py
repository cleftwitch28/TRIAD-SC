"""format_agent.py - token arrays for finetune_agent.py: all v4 examples, every second ask example, all agent examples.
Same layout as format_ask.py (RESULTS masked between ms and me). Inputs: data/sft_ask_{train,dev}.npz and
data/agent/agent_{train,dev}.jsonl from triad_app.agent.gen_agent. Writes data/sft_agent_{train,dev}.npz."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tok"))
from tokenizer import TriadTokenizer  # noqa: E402

BLOCK, ASK, AGENT = 1024, 4, 5


def encode(tok, r):
    sp = tok.special
    prompt = [sp["<|system|>"], sp["<|user|>"]] + tok.encode(r["user"]) + [sp["<|assistant|>"]]
    a, b = tok.encode(f"PLAN: {r['plan']}\nRESULTS:"), tok.encode("\n" + r["results"] + "\nANSWER:")
    c = tok.encode(" " + r["answer"]) + [sp["<|end|>"]]
    ms = len(prompt) + len(a)
    return prompt + a + b + c, len(prompt), ms, ms + len(b)


def build(split, tok):
    d = np.load(os.path.join(HERE, "data", f"sft_ask_{split}.npz"))
    d = {k: d[k] for k in d.files}                        # an npz is read again at every access
    out = {k: [] for k in ("tokens", "plen", "task", "ms", "me")}
    off, n_ask = [0], 0

    def add(ids, pl, t, s, e):
        out["tokens"].append(np.asarray(ids, dtype=np.uint16)); off.append(off[-1] + len(ids))
        for k, v in zip(("plen", "task", "ms", "me"), (pl, t, s, e)):
            out[k].append(v)
    for i in range(len(d["plen"])):
        if d["task"][i] == ASK:
            n_ask += 1
            if split == "train" and n_ask % 2:
                continue
        add(d["tokens"][d["offsets"][i]:d["offsets"][i + 1]], int(d["plen"][i]), int(d["task"][i]), int(d["ms"][i]), int(d["me"][i]))
    long = 0
    for line in open(os.path.join(HERE, "data", "agent", f"agent_{split}.jsonl"), encoding="utf-8"):
        ids, pl, s, e = encode(tok, json.loads(line))
        if len(ids) > BLOCK:
            long += 1; continue
        add(ids, pl, AGENT, s, e)
    np.savez_compressed(os.path.join(HERE, "data", f"sft_agent_{split}.npz"), tokens=np.concatenate(out["tokens"]), offsets=np.array(off, dtype=np.int64),
                        plen=np.array(out["plen"], dtype=np.int32), task=np.array(out["task"], dtype=np.int8), ms=np.array(out["ms"], dtype=np.int32), me=np.array(out["me"], dtype=np.int32))
    print(split, "examples per job", np.bincount(out["task"], minlength=6).tolist(), "tokens", off[-1], "dropped as too long", long)


if __name__ == "__main__":
    t = TriadTokenizer(os.path.join(HERE, "..", "tok", "triad_bpe.json"))
    build("train", t)
    build("dev", t)
