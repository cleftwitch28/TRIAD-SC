"""GPT-2 small and medium on HellaSwag (zero-shot, validation), run on a local GPU with throttling.

Scoring and preprocessing are copied unchanged from gpt2_hellaswag_baseline.ipynb (the Kaggle notebook), which is
itself identical to the TRIAD-GPT run v12_tgpt_hellaswag3. Only the running is different:
  * --sleep      pause after every item (seconds) so the GPU never runs flat out
  * --max-temp   if the GPU passes this temperature (C), pause until it drops to --cool-temp
  * progress is saved every 250 items: stop with Ctrl+C at any time and run the same command again to resume
Output: hellaswag_gpt2.json in --out (default: the folder this script is in).
"""
import argparse, json, re, subprocess, sys, time, urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
ap.add_argument("--sleep", type=float, default=0.05)
ap.add_argument("--max-temp", type=int, default=78)
ap.add_argument("--cool-temp", type=int, default=68)
ap.add_argument("--models", nargs="*", default=["gpt2", "gpt2-medium"])
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
prog_path = out / "hellaswag_gpt2_progress.json"

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "(no GPU found: this will be slow)")


def gpu_temp():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return int(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def cool_down():
    t = gpu_temp()
    if t is None or t < a.max_temp:
        return
    print(f"  GPU at {t} C: pausing until {a.cool_temp} C", flush=True)
    while t is not None and t > a.cool_temp:
        time.sleep(10); t = gpu_temp()
    print(f"  resumed at {t} C", flush=True)


# --- data (cached next to the output so it downloads once)
cache = out / "hellaswag_val.jsonl"
URL = "https://raw.githubusercontent.com/rowanz/hellaswag/master/data/hellaswag_val.jsonl"
PQ = "https://huggingface.co/datasets/Rowan/hellaswag/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet"
if not cache.exists():
    try:
        cache.write_bytes(urllib.request.urlopen(URL, timeout=120).read())
        print("data: GitHub copy")
    except Exception as e:                    # same fallback as the Kaggle notebook
        print("GitHub download failed:", repr(e), "- using the Hugging Face parquet copy")
        import pandas as pd
        rows = pd.read_parquet(PQ).to_dict("records")
        with open(cache, "w", encoding="utf-8") as f:
            for ex in rows:
                f.write(json.dumps({"activity_label": ex["activity_label"], "ctx_a": ex["ctx_a"], "ctx_b": ex["ctx_b"],
                                    "endings": list(ex["endings"]), "label": int(ex["label"])}) + "\n")
ds = [json.loads(l) for l in cache.read_text(encoding="utf-8").splitlines() if l.strip()]
print("items", len(ds))
assert len(ds) == 10042, "expected the 10,042-item HellaSwag validation set"


def pre(t):                                   # lm-eval-harness HellaSwag preprocessing (as in v12_tgpt_hellaswag3)
    t = t.strip().replace(" [title]", ". ")
    t = re.sub(r"\[.*?\]", "", t)
    return t.replace("  ", " ")


prog = json.loads(prog_path.read_text()) if prog_path.exists() else {}
results = {k: v for k, v in prog.items() if isinstance(v, dict) and v.get("done")}

for name in a.models:
    if name in results:
        print(name, "already done:", results[name]); continue
    st = prog.get(name, {"k": 0, "acc": 0, "accn": 0, "seconds": 0.0})
    tok = GPT2TokenizerFast.from_pretrained(name)
    model = GPT2LMHeadModel.from_pretrained(name).to(dev).eval()
    if dev == "cuda": model = model.half()
    nparams = sum(p.numel() for p in model.parameters())

    @torch.no_grad()
    def score(ctx, ends):
        c = tok.encode(ctx); rows, lens = [], []
        for e in ends:
            x = tok.encode(" " + e); rows.append((c + x)[-1024:]); lens.append(len(x))
        L = max(len(r) for r in rows)
        ids = torch.zeros(len(rows), L, dtype=torch.long)
        for i, r in enumerate(rows): ids[i, :len(r)] = torch.tensor(r)
        logits = model(ids.to(dev)).logits
        lp = F.log_softmax(logits.float(), -1)
        o = []
        for i, r in enumerate(rows):
            n = lens[i]; T = len(r)
            tgt = torch.tensor(r[T - n:], device=dev)
            o.append(lp[i, T - n - 1:T - 1].gather(1, tgt[:, None]).sum().item())
        return o

    if st["k"]: print(name, "resuming at item", st["k"])
    t0 = time.time() - st["seconds"]
    for k in range(st["k"], len(ds)):
        ex = ds[k]
        ctx = pre(ex["activity_label"] + ": " + ex["ctx_a"] + " " + ex["ctx_b"].capitalize())
        ends = [pre(e) for e in ex["endings"]]
        s = score(ctx, ends); y = int(ex["label"])
        st["acc"] += int(max(range(4), key=lambda i: s[i]) == y)
        st["accn"] += int(max(range(4), key=lambda i: s[i] / len((" " + ends[i]).encode())) == y)
        if a.sleep: time.sleep(a.sleep)
        if (k + 1) % 250 == 0 or k + 1 == len(ds):
            st.update(k=k + 1, seconds=time.time() - t0); prog[name] = st
            prog_path.write_text(json.dumps(prog, indent=1))
            print(name, k + 1, "/", len(ds), round(st["acc"] / (k + 1), 4), round(st["accn"] / (k + 1), 4),
                  f"{round(st['seconds'] / 60, 1)} min", f"GPU {gpu_temp()} C", flush=True)
            cool_down()
    results[name] = {"params": nparams, "n": len(ds), "acc": st["acc"] / len(ds), "acc_norm": st["accn"] / len(ds),
                     "minutes": round((time.time() - t0) / 60, 1), "done": True}
    prog[name] = results[name]; prog_path.write_text(json.dumps(prog, indent=1))
    print(name, results[name], flush=True)
    del model
    if dev == "cuda": torch.cuda.empty_cache()

for v in results.values(): v.pop("done", None)
results["note"] = ("zero-shot, lm-eval-harness style preprocessing, length normalisation by bytes; identical to "
                   "v12_tgpt_hellaswag3; run locally with throttling (sleep/temperature pauses do not change scores)")
results["device"] = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
(out / "hellaswag_gpt2.json").write_text(json.dumps(results, indent=1))
print(json.dumps(results, indent=1))
print("wrote", out / "hellaswag_gpt2.json")
