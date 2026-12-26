"""fastgen.py - KV-cache inference for TRIAD-GPT (same weights, same maths as model/gpt.py; no training code).

Why: model.generate() and eval_dev.greedy() run the whole sequence through the model for every new token
(O(n^2)). Here each layer keeps its keys/values (the "KV cache"), so a new token costs one small forward pass.
  prefill(ids)                    run the prompt once, keep the cache, return the last position's logits
  extend(cache, ids)              run more tokens (batch B) on top of a cache, return logits for every new token
  greedy(model, ids, stop, n)     temperature-0 generation (the eval/test decoder)
  sample(model, ids, stop, n, t)  seeded temperature sampling (only for llm.py's one narration retry)
  score(model, prefix, conts)     total log-probability of each continuation after a shared prefix
check_fastgen.py proves greedy() == the old full-recompute greedy on a small random model.
"""
import torch
import torch.nn.functional as F


def _attn(blk, x, past, mask):
    """One CausalSelfAttention with a cache. x: (B, T, C); past: (k, v) of shape (B, H, P, hs) or None."""
    a = blk.attn
    B, T, C = x.shape
    q, k, v = a.c_attn(x).split(a.n_embd, dim=2)
    hs = C // a.n_head
    q, k, v = (t.view(B, T, a.n_head, hs).transpose(1, 2) for t in (q, k, v))
    if past is not None:
        k = torch.cat([past[0].expand(B, -1, -1, -1), k], dim=2)
        v = torch.cat([past[1].expand(B, -1, -1, -1), v], dim=2)
    if mask is None:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)          # prefill: plain causal
    else:
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)          # new tokens see the whole prefix
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return a.c_proj(y), (k, v)


@torch.no_grad()
def _run(model, ids, cache):
    """ids: (B, T) new tokens; cache: list of (k, v) per layer (batch 1) or None. Returns logits (B, T, V), cache."""
    tr = model.transformer
    B, T = ids.shape
    P = 0 if cache is None else cache[0][0].shape[2]
    assert P + T <= model.config.block_size, f"sequence {P + T} > block_size {model.config.block_size}"
    pos = torch.arange(P, P + T, device=ids.device)
    x = tr.wte(ids) + tr.wpe(pos)
    mask = None
    if cache is not None:            # query i (absolute P+i) may see keys 0..P+i
        mask = torch.ones(T, P + T, dtype=torch.bool, device=ids.device).tril(diagonal=P)
    new = []
    for li, blk in enumerate(tr.h):
        h, kv = _attn(blk, blk.ln_1(x), None if cache is None else cache[li], mask)
        x = x + h
        x = x + blk.mlp(blk.ln_2(x))
        new.append(kv)
    return model.lm_head(tr.ln_f(x)), new


def prefill(model, ids, device):
    logits, cache = _run(model, torch.tensor([ids], device=device), None)
    return logits[0, -1].float(), cache


def extend(model, cache, ids, device):
    return _run(model, torch.tensor(ids, device=device), cache)


@torch.no_grad()
def greedy(model, ids, stop_ids, max_new, device, stop_text=None, tok=None):
    """Temperature 0. Stops at a token in stop_ids, or (if stop_text and tok) once the decoded text contains stop_text."""
    logits, cache = prefill(model, ids, device)
    out = []
    for _ in range(max_new):
        nxt = int(logits.argmax())
        if nxt in stop_ids:
            break
        out.append(nxt)
        if stop_text and tok is not None and stop_text in tok.decode(out[-4:]):
            break
        if len(ids) + len(out) >= model.config.block_size:
            break
        lg, cache = extend(model, cache, [[nxt]], device)
        logits = lg[0, -1].float()
    return out


@torch.no_grad()
def sample(model, ids, stop_ids, max_new, device, temperature=0.7, top_k=50, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    logits, cache = prefill(model, ids, device)
    out = []
    for _ in range(max_new):
        lg = logits / temperature
        v, i = torch.topk(lg, top_k)
        p = F.softmax(v, -1).cpu()
        nxt = int(i[int(torch.multinomial(p, 1, generator=g))])
        if nxt in stop_ids:
            break
        out.append(nxt)
        if len(ids) + len(out) >= model.config.block_size:
            break
        l2, cache = extend(model, cache, [[nxt]], device)
        logits = l2[0, -1].float()
    return out


@torch.no_grad()
def score(model, cache, first_logits, conts, device, chunk=64):
    """Sum of log-probs of each continuation (list of token lists) after the cached prefix.
    first_logits: the prefix's last-position logits (predicts each continuation's first token)."""
    lp0 = F.log_softmax(first_logits, -1)
    out = []
    for s in range(0, len(conts), chunk):
        part = conts[s:s + chunk]
        L = max(len(c) for c in part)
        ids = torch.zeros(len(part), L, dtype=torch.long, device=device)
        for i, c in enumerate(part):
            ids[i, :len(c)] = torch.tensor(c, device=device)
        lp = None
        if L > 1:
            logits, _ = extend(model, cache, ids[:, :-1].tolist(), device)
            lp = F.log_softmax(logits.float(), -1)
        for i, c in enumerate(part):
            tot = float(lp0[c[0]])
            for j in range(1, len(c)):
                tot += float(lp[i, j - 1, c[j]])
            out.append(tot)
    return out
