"""finetune_agent.py - teach TRIAD-GPT the agent job (message -> plan -> results -> reply) on top of the ask model.

Starts from triadgpt_ask1_epoch2.pt. Same settings as finetune_ask.py (lr 3e-5, accum 16, seed 1337, AdamW8bit, loss on
the PLAN and the reply only, 2 epochs) on the agent examples plus a replay of the v4 jobs and part of the ask data.
Health gates after every epoch: agent dev loss <= 0.60; every older job <= its value before x 1.25 + 0.05; non-finite loss
or gradient norm > 100 stops. A failing epoch's checkpoint is moved to ckpt/agent1/rejected/.
--max_hours: when the time is nearly over, the run saves what it has and ends the last epoch early.
"""
import contextlib

import argparse
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model"))
from gpt import GPT, GPTConfig  # noqa: E402

TASKS = ["parse", "whatif", "narrate", "override", "ask", "agent"]
AGENT_MAX = 0.60
FORGET_RATIO, FORGET_ADD = 1.25, 0.05


def load_split(path, limit=None):
    d = np.load(path)
    off, plen, task, ms, me = d["offsets"], d["plen"], d["task"], d["ms"], d["me"]
    tokens = d["tokens"].astype(np.int64)
    ex = [(tokens[off[i]:off[i + 1]], (int(plen[i]), int(ms[i]), int(me[i])), int(task[i])) for i in range(len(plen))]
    return ex[:limit] if limit else ex


def balanced_dev(dev_all, per_job=60):
    out, cnt = [], {i: 0 for i in range(len(TASKS))}
    for ids, span, t in dev_all:
        if cnt[t] < per_job:
            out.append((ids, span, t))
            cnt[t] += 1
    return out


def example_tensors(ids, span, device):
    plen, ms, me = span
    x = torch.from_numpy(ids[:-1]).unsqueeze(0).to(device)
    y = torch.from_numpy(ids[1:].copy()).unsqueeze(0).to(device)
    y[0, :plen - 1] = -1
    if me > ms:                       # target positions of the RESULTS tokens: code writes them, no loss
        y[0, ms - 1:me - 1] = -1
    return x, y


@torch.no_grad()
def dev_loss(model, dev, device, autocast_ctx):
    model.eval()
    tot, n = np.zeros(len(TASKS)), np.zeros(len(TASKS))
    for ids, span, t in dev:
        x, y = example_tensors(ids, span, device)
        with autocast_ctx():
            logits, _ = model(x)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-1, reduction="sum")
        tot[t] += loss.item()
        n[t] += (y != -1).sum().item()
    model.train()
    per = {TASKS[i]: (tot[i] / n[i] if n[i] else float("nan")) for i in range(len(TASKS))}
    return tot.sum() / n.sum(), per


def limits(before):
    lim = {k: round(v * FORGET_RATIO + FORGET_ADD, 4) for k, v in before.items() if k != "agent"}
    lim["agent"] = AGENT_MAX
    return lim


def health_problems(per, lim):
    return {k: {"value": round(v, 4), "max": lim[k]} for k, v in per.items() if not (v == v) or v > lim[k]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=os.path.join(HERE, "..", "ckpt", "ask1", "triadgpt_ask1_epoch2.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "ckpt", "agent1"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--dev_per_job", type=int, default=60)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto",
                    help="auto: bf16 on GPUs with compute capability 8.0+, fp32 on older GPUs and on CPU")
    ap.add_argument("--max_hours", type=float, default=9.0)
    ap.add_argument("--limit", type=int, default=None, help="first N training examples only (smoke tests)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train = load_split(os.path.join(HERE, "data", "sft_agent_train.npz"), args.limit)
    dev_all = load_split(os.path.join(HERE, "data", "sft_agent_dev.npz"))
    dev = balanced_dev(dev_all, args.dev_per_job)

    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    c = ck["config"]
    cfg = GPTConfig(block_size=c["block_size"], vocab_size=c["vocab_size"], n_layer=c["n_layer"],
                    n_head=c["n_head"], n_embd=c["n_embd"])
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    print(f"loaded {args.init} (epoch {ck.get('epoch')}, step {ck.get('step')})")
    del ck
    model.to(device)
    model.grad_ckpt = device == "cuda"
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
              {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
    if device == "cuda":
        try:
            import bitsandbytes as bnb
            opt = bnb.optim.AdamW8bit(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
            print("optimizer: AdamW8bit")
        except Exception as e:
            print("bitsandbytes not available, AdamW:", e)
            opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    else:
        opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    mode = "off"
    if device == "cuda":
        major, minor = torch.cuda.get_device_capability()
        mode = args.amp if args.amp != "auto" else ("bf16" if major >= 8 else "off")
        print(f"GPU {torch.cuda.get_device_name()} (compute capability {major}.{minor})")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(mode)
    scaler = torch.amp.GradScaler("cuda", enabled=(mode == "fp16"))
    print("mixed precision:", amp_dtype if amp_dtype is not None else "off (fp32)")

    def autocast_ctx():
        if amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=device, dtype=amp_dtype)

    steps_per_epoch = math.ceil(len(train) / args.accum)
    total_steps = steps_per_epoch * args.epochs

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        prog = (s - args.warmup) / max(1, total_steps - args.warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    os.makedirs(args.out, exist_ok=True)
    log_dir = os.path.join(HERE, "..", "logs")
    os.makedirs(log_dir, exist_ok=True)
    logf = open(os.path.join(log_dir, "agent1_train.csv"), "w", newline="")
    log = csv.writer(logf)
    log.writerow(["step", "epoch", "train_loss", "dev_loss"] + [f"dev_{t}" for t in TASKS] + [
                  "lr", "grad_norm", "tokens_per_s"])
    n_ans = sum(len(i) - s[0] - (s[2] - s[1]) for i, s, _ in train)
    print(f"device {device} | train {len(train)} examples ({n_ans:,} answer tokens) | dev {len(dev)} "
          f"({args.dev_per_job}/job) | {steps_per_epoch} steps/epoch x {args.epochs} epochs")
    d0, per0 = dev_loss(model, dev, device, autocast_ctx)
    print(f"before fine-tuning: dev loss {d0:.4f} " + " ".join(f"{k} {v:.3f}" for k, v in per0.items()))
    lim = limits(per0)
    print("health limits:", lim)
    log.writerow([0, 0, "", round(d0, 4)] + [round(per0[t], 4) for t in TASKS] + ["", "", ""])
    step, t_start = 0, time.time()
    health = {"before": {k: round(v, 4) for k, v in per0.items()}, "limits": lim, "epochs": {}}
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train)))
        random.shuffle(order)
        for g in range(0, len(order), args.accum):
            t0 = time.time()
            if t0 - t_start > args.max_hours * 3600:
                print(f"time limit of {args.max_hours} h reached at step {step}: epoch {epoch} ends here", flush=True)
                health["time_limit_at_step"] = step
                break
            batch = [train[i] for i in order[g:g + args.accum]]
            n_tok = sum(len(i) - s[0] - (s[2] - s[1]) for i, s, _ in batch)
            loss_acc, seen = 0.0, 0
            for ids, span, _ in batch:
                x, y = example_tensors(ids, span, device)
                with autocast_ctx():
                    logits, _ = model(x)
                loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                                       ignore_index=-1, reduction="sum") / n_tok
                scaler.scale(loss).backward()
                loss_acc += loss.item()
                seen += len(ids)
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for pg in opt.param_groups:
                pg["lr"] = lr_at(step)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            norm_v = float(norm.item()) if torch.isfinite(norm).all() else float("inf")
            tps = seen / max(1e-6, time.time() - t0)
            dl, per = "", None
            if step % args.eval_every == 0 or step == total_steps:
                dl, per = dev_loss(model, dev, device, autocast_ctx)
                if device == "cuda":
                    torch.cuda.empty_cache()
            if step % 10 == 0 or per is not None:
                eta = (time.time() - t_start) / max(1, step) * (total_steps - step) / 60
                msg = f"step {step}/{total_steps} ep {epoch} | loss {loss_acc:.4f} | lr {lr_at(step - 1):.2e} | {tps:.0f} tok/s | eta {eta:.0f} min"
                if per is not None:
                    msg += f" | DEV {dl:.4f} " + " ".join(f"{k} {v:.3f}" for k, v in per.items())
                print(msg, flush=True)
            log.writerow([step, epoch, round(loss_acc, 4), round(dl, 4) if dl != "" else ""] +
                         ([round(per[t], 4) for t in TASKS] if per else [""] * len(TASKS)) +
                         [f"{lr_at(step - 1):.3e}", round(norm_v, 3), round(tps)])
            logf.flush()
            if not math.isfinite(loss_acc) or not math.isfinite(norm_v):
                print(f"STOP: non-finite loss or gradient norm at step {step}", flush=True)
                health["stop"] = f"non-finite at step {step}"
                json.dump(health, open(os.path.join(log_dir, "agent1_health.json"), "w"), indent=1)
                logf.close()
                sys.exit(3)
            if norm_v > 100:
                print(f"STOP: gradient norm {norm_v:.1f} > 100 at step {step}", flush=True)
                health["stop"] = f"grad norm {norm_v} at step {step}"
                json.dump(health, open(os.path.join(log_dir, "agent1_health.json"), "w"), indent=1)
                logf.close()
                sys.exit(3)
        if "time_limit_at_step" in health and epoch > 1 and g < 0.5 * len(order):
            break                                       # less than half of this epoch: keep the epoch before it
        # ---- end of epoch: save, then health gate on the fresh dev losses
        path = os.path.join(args.out, f"triadgpt_agent1_epoch{epoch}.pt")
        torch.save({"model": model.state_dict(), "config": cfg.__dict__, "epoch": epoch, "step": step}, path)
        print("saved", path, flush=True)
        dl, per = dev_loss(model, dev, device, autocast_ctx)
        bad = health_problems(per, lim)
        health["epochs"][str(epoch)] = {"dev_loss": round(dl, 4), "per": {k: round(v, 4) for k, v in per.items()},
                                        "problems": bad}
        print(f"EPOCH {epoch} HEALTH: " + " ".join(f"{k} {v:.3f}" for k, v in per.items()) +
              (" | FAIL " + json.dumps(bad) if bad else " | OK"), flush=True)
        log.writerow([step, epoch, "", round(dl, 4)] + [round(per[t], 4) for t in TASKS] + ["", "", ""])
        logf.flush()
        if bad:
            rej = os.path.join(args.out, "rejected")
            os.makedirs(rej, exist_ok=True)
            os.replace(path, os.path.join(rej, os.path.basename(path)))
            health["stop"] = f"epoch {epoch} health gate failed: {bad}"
            json.dump(health, open(os.path.join(log_dir, "agent1_health.json"), "w"), indent=1)
            print("STOP: health gate failed; checkpoint moved to rejected/. Do not use it.", flush=True)
            logf.close()
            sys.exit(2)
        if "time_limit_at_step" in health:
            break
    json.dump(health, open(os.path.join(log_dir, "agent1_health.json"), "w"), indent=1)
    logf.close()
    open(os.path.join(log_dir, "DONE_agent1"), "w").write(f"finished {time.ctime()}\n")
    print(f"done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
