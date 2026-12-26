"""format_agent2.py - phase 2 token arrays: news + focus examples, plus a replay of every earlier job.
Reads data/sft_agent_{train,dev}.npz (phase 1) and the jsonl files of triad_app.agent.gen_phase2 / gen_agent."""
import json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "tok")]
from format_agent import AGENT, BLOCK, encode  # noqa: E402
from tokenizer import TriadTokenizer  # noqa: E402
sys.path[:0] = [os.path.join(HERE, "..", "..", ".."), os.path.join(HERE, "..", "eval")]
import agent_core as C  # noqa: E402
NEWS, REPLAY, AGENT_REPLAY = 6, {0: 500, 1: 150, 2: 300, 3: 200, 4: 400}, 2800
COUNTS = (6, 10, 12, 16, 20, 24, 32, 40)


def recount(r, n):
    """Phase 1 always had 8 scenarios behind a check; give the replayed example another count, the same in RESULTS and reply."""
    f = lambda s: re.sub(r"(scenarios tested = )8\b", rf"\g<1>{n}", re.sub(r"\b8( (?:other |fresh )?scenarios)", rf"{n}\1", s))
    q = dict(r, results=f(r["results"]), answer=f(r["answer"]))
    return q if C.score(q, q["plan"], q["answer"])["reply_ok"] else r              # a changed example must still pass the reply check


def main(phase1, agent_jsonl, new):
    tok, rng = TriadTokenizer(os.path.join(HERE, "..", "tok", "triad_bpe.json")), np.random.default_rng(1337)
    lines = lambda p: [json.loads(x) for x in open(p, encoding="utf-8")]
    for split in ("train", "dev"):
        d = np.load(os.path.join(phase1, f"sft_agent_{split}.npz")); d = {k: d[k] for k in d.files}; ex, long = [], 0
        for t in range(6):
            idx = np.flatnonzero(d["task"] == t)
            if split == "train": idx = rng.choice(idx, min(REPLAY.get(t, 0), len(idx)), replace=False)
            ex += [(d["tokens"][d["offsets"][i]:d["offsets"][i + 1]], *(int(d[k][i]) for k in ("plen", "task", "ms", "me"))) for i in idx]
        rows = [(r, NEWS) for r in lines(os.path.join(new, f"news_{split}.jsonl"))]
        if split == "train":
            rows += [(r, AGENT) for r in lines(os.path.join(new, "focus_train.jsonl"))]; old = lines(agent_jsonl)
            rows += [(recount(old[i], int(rng.choice(COUNTS))), AGENT) for i in rng.choice(len(old), AGENT_REPLAY, replace=False)]
        for r, t in rows:
            ids, pl, s, e = encode(tok, r)
            if len(ids) > BLOCK: long += 1; continue
            ex.append((np.asarray(ids, dtype=np.uint16), pl, t, s, e))
        np.savez_compressed(os.path.join(HERE, "data", f"sft_agent2_{split}.npz"), tokens=np.concatenate([x[0] for x in ex]).astype(np.uint16), offsets=np.cumsum([0] + [len(x[0]) for x in ex]).astype(np.int64),
                            plen=np.array([x[1] for x in ex], np.int32), task=np.array([x[2] for x in ex], np.int8), ms=np.array([x[3] for x in ex], np.int32), me=np.array([x[4] for x in ex], np.int32))
        print(split, "examples per job", np.bincount([x[2] for x in ex], minlength=7).tolist(), "tokens", sum(len(x[0]) for x in ex), "too long", long)


if __name__ == "__main__":
    main(*sys.argv[1:4])
