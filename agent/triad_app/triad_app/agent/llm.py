"""TRIAD-GPT as the agent's planner and writer. Off unless TRIAD_LLM=triadgpt and TRIAD_AGENT_CKPT are set
(run_app_triadgpt.bat does that when the agent checkpoint is there).

Planning is constrained slot by slot: first the tool name, then each argument, each time choosing the most likely entry
of a closed list, then whether a second call follows. The plan is therefore always a real call with real names.
The reply is written from the numbered RESULTS; session.answers_ok decides whether it may be shown."""
import os
import sys
import threading

from . import tools as A

_LOCK, _M = threading.Lock(), {}
TASK = "<|system|>"


def enabled():
    return os.environ.get("TRIAD_LLM", "").lower() == "triadgpt" and bool(os.environ.get("TRIAD_AGENT_CKPT"))


def status():
    return "TRIAD-GPT" if enabled() and "error" not in _M else "CPU planner"


def get():
    if not enabled() or "error" in _M:
        return None
    with _LOCK:
        if "model" not in _M:
            try:
                work = os.environ["TRIAD_GPT_WORK"]
                for sub in ("model", "tok", "eval"):
                    p = os.path.join(work, sub)
                    if p not in sys.path:
                        sys.path.insert(0, p)
                import torch
                import eval_ask
                from tokenizer import TriadTokenizer
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                _M["model"] = Model(eval_ask.load_model(os.environ["TRIAD_AGENT_CKPT"], dev),
                                    TriadTokenizer(os.path.join(work, "tok", "triad_bpe.json")), dev, news="agent2" in os.path.basename(os.environ["TRIAD_AGENT_CKPT"]))
            except Exception as e:  # noqa: BLE001
                _M["error"] = f"{type(e).__name__}: {e}"
                print("TRIAD-GPT agent not loaded:", _M["error"], flush=True)
                return None
    return _M["model"]


class Model:
    """Used by the app and by the Kaggle dev scoring, so both decode in the same way."""

    def __init__(self, net, tok, device, news=False):
        import fastgen
        self.news = news                          # True for a checkpoint trained on the news calls (agent2)
        self.net, self.tok, self.dev, self.fg, self.lock = net, tok, device, fastgen, threading.Lock()

    def ids(self, user):
        sp = self.tok.special
        return [sp[TASK], sp["<|user|>"]] + self.tok.encode(user) + [sp["<|assistant|>"]]

    def _best(self, prompt, text, options, ends):
        """The option whose text (plus its ending) is most likely after `text`. Every option is encoded together with
        the text before it, so the tokens are those the model saw in training."""
        if len(options) == 1:
            return options[0]
        full = [self.tok.encode(text + o + e) for o, e in zip(options, ends)]
        k = min(len(f) for f in full) - 1
        for f in full[1:]:
            j = 0
            while j < k and f[j] == full[0][j]:
                j += 1
            k = min(k, j)
        first, cache = self.fg.prefill(self.net, prompt + full[0][:k], self.dev)
        lp = self.fg.score(self.net, cache, first, [f[k:] for f in full], self.dev)
        return options[max(range(len(options)), key=lambda i: lp[i])]

    def plan(self, user, ctx):
        with self.lock:
            sl, prompt, text, calls = {k: v for k, v in A.slots(ctx).items() if self.news or k not in A.NEWS}, self.ids(user), "PLAN: ", []
            for step in range(2):
                name = self._best(prompt, text, list(sl), ["(" if sl[n] else "()" for n in sl])
                kw = {}
                text += name + "("
                for i, (arg, opts) in enumerate(sl[name]):
                    opts = [str(o) for o in (opts[kw["param"]] if isinstance(opts, dict) else opts)]
                    if name in ("compare", "weigh") and arg == "b":
                        opts = [o for o in opts if o != kw["a"]]
                    lead = (", " if i else "") + arg + "="
                    end = "," if i + 1 < len(sl[name]) else ")"
                    kw[arg] = self._best(prompt, text + lead, opts, [end] * len(opts))
                    text += lead + kw[arg]
                text += ")"
                calls.append((name, kw))
                if step or self._best(prompt, text, ["\nRESULTS:", ";"], ["", ""]) != ";":     # ";" without the space: "; " alone ends in a token never seen in training
                    break
                text += "; "
            return calls, self.tok.encode("PLAN: " + A.fmt(calls) + "\nRESULTS:")

    def write(self, user, plan_ids, results, max_new=220):
        with self.lock:
            sp = self.tok.special
            ids = self.ids(user) + plan_ids + self.tok.encode("\n" + results + "\nANSWER:")
            if len(ids) + max_new > 1024:
                return None
            return self.tok.decode(self.fg.greedy(self.net, ids, {sp["<|end|>"]}, max_new, self.dev)).strip()
