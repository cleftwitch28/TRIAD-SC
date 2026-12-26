"""The LLM interface layer (Gemini or Claude API; mock offline).

Four functions, one rule: the LLM reads and writes language; numbers and decisions come from the simulator,
the world model and the policy. Every output is checked in code.
  parse_signal(text)    unstructured news / supplier message -> {event_type, entity in the KG or None, severity, ...}
                        an entity that is not in the graph is dropped (never invented)
  narrate(record)       anomaly + action + KG path + uncertainty -> a risk report; every number in the report must
                        appear in the record (number faithfulness), otherwise one retry, then flagged
  what_if(question)     natural language -> scenario spec (validated against the KG) -> simulator run -> narration
  override(ctx)         uncertainty-aware human override: the gate is code (VAE error and sigma vs thresholds);
                        the LLM only explains the decision
Backends: Gemini (GEMINI_API_KEY) or Claude (ANTHROPIC_API_KEY), from the environment or triad_sc/.env; you add the key,
this code never prints or stores it. TRIAD_LLM picks the backend, TRIAD_LLM_MODEL the model. With no key, MockLLM is used.
13 Dec: TRIAD_LLM=triadgpt uses Shyam's own 355M model (triad/llm_triadgpt.py; TRIADGPT_DIR, TRIADGPT_CKPT).
The system prompts are module-level (parse_system, scenario_system, NARRATE_SYSTEM) so the evaluation scripts send
exactly the same prompts as the pipeline.
"""
import os, re, json

DEFAULT_MODEL = os.environ.get("TRIAD_LLM_MODEL", "claude-sonnet-5-5")


class ClaudeLLM:
    def __init__(self, model=DEFAULT_MODEL, max_tokens=900):
        import anthropic                      # pip install anthropic
        self.client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from the environment
        self.model, self.max_tokens = model, max_tokens
        self.name = f"claude:{model}"

    def complete(self, system, user, temperature=0.0):
        r = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, temperature=temperature,
                                        system=system, messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text")


def _dotenv(name):
    """Read NAME from triad_sc/.env if it is not in the environment (the file stays on your disk; never printed)."""
    if os.environ.get(name):
        return os.environ[name]
    f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if os.path.exists(f):
        aliases = {name} | ({"GOOGLE_API_KEY"} if name == "GEMINI_API_KEY" else set())
        for line in open(f, encoding="utf-8-sig", errors="ignore"):      # utf-8-sig: Notepad's BOM
            line = line.strip()
            if line.lower().startswith("export "):
                line = line[7:]
            k, sep, v = line.partition("=")
            if not sep:
                k, sep, v = line.partition(":")
            if k.strip().strip('"').strip("'").upper() in aliases and v.strip():
                return v.strip().strip('"').strip("'").strip()
    return None


class GeminiLLM:
    """Gemini through the Google GenAI SDK (pip install google-genai). Key: GEMINI_API_KEY (env or triad_sc/.env).
    Model: TRIAD_LLM_MODEL if set, otherwise the newest stable 'flash' model the key can call."""
    def __init__(self, model=None, max_tokens=900):
        from google import genai
        from google.genai import types
        key = _dotenv("GEMINI_API_KEY") or _dotenv("GOOGLE_API_KEY")
        try:      # fail fast (60 s, 2 tries) instead of the SDK's long default retry loop
            http = types.HttpOptions(timeout=60_000, retry_options=types.HttpRetryOptions(attempts=2))
        except Exception:
            http = types.HttpOptions(timeout=60_000)
        self.client = genai.Client(api_key=key, http_options=http)
        self.types = types
        self.max_tokens = max(max_tokens, 8192)   # Gemini 2.5+/3.x count internal 'thinking' against this budget
        fixed = model or _dotenv("TRIAD_LLM_MODEL")
        self.candidates = [fixed] if fixed else self._pick()     # newest first; used as fallbacks on 503/429
        self.model = self.candidates[0]
        self.name = f"gemini:{self.model}"

    _picked = None                                   # model list is fetched once per Python process

    def _pick(self):
        if GeminiLLM._picked:
            return list(GeminiLLM._picked)
        GeminiLLM._picked = self._pick_uncached()
        return list(GeminiLLM._picked)

    def _pick_uncached(self):
        try:
            names = [m.name.split("/")[-1] for m in self.client.models.list()
                     if "generateContent" in (getattr(m, "supported_actions", None) or [])]
            bad = ("lite", "image", "tts", "live", "audio", "embedding", "exp", "preview", "thinking")
            ok = [n for n in names if n.startswith("gemini-") and "flash" in n and not any(b in n for b in bad)]
            ver = lambda n: tuple(int(x) for x in re.findall(r"gemini-(\d+)(?:\.(\d+))?", n)[0] if x) if re.match(r"gemini-\d", n) else (0,)
            if ok:
                ok = sorted(set(ok), key=ver, reverse=True)
                return ok[:3] + (["gemini-2.5-flash"] if "gemini-2.5-flash" in names and "gemini-2.5-flash" not in ok[:3] else [])
        except Exception:
            pass
        return ["gemini-2.5-flash"]

    def complete(self, system, user, temperature=0.0):
        cfg = self.types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                               max_output_tokens=self.max_tokens)
        last = None
        for m in [self.model] + [c for c in self.candidates if c != self.model]:
            try:
                r = self.client.models.generate_content(model=m, contents=user, config=cfg)
                if m != self.model:                      # remember the model that answered (also for later instances)
                    self.model, self.name = m, f"gemini:{m}"
                    if GeminiLLM._picked and m in GeminiLLM._picked:
                        GeminiLLM._picked = [m] + [c for c in GeminiLLM._picked if c != m]
                return r.text or ""
            except Exception as e:      # overloaded (503), rate-limited (429) or retired for new users (404): next model
                code = getattr(e, "code", None) or getattr(e, "status_code", None)
                if code not in (404, 429, 500, 503, 504):
                    raise
                if code == 404:         # listed but not callable with this key: never try it again in this session
                    self.candidates = [c for c in self.candidates if c != m] or self.candidates
                    if GeminiLLM._picked:
                        GeminiLLM._picked = [c for c in GeminiLLM._picked if c != m] or GeminiLLM._picked
                    if m == self.model and self.candidates[0] != m:
                        self.model, self.name = self.candidates[0], f"gemini:{self.candidates[0]}"
                last = e
        if last is not None and getattr(last, "code", None) in (429, 500, 503, 504):
            import time
            time.sleep(20)              # every model busy: wait once, then one more try on the first one
            r = self.client.models.generate_content(model=self.candidates[0], contents=user, config=cfg)
            return r.text or ""
        raise last


class OllamaLLM:
    """Local open-weight LLM via Ollama HTTP API (stdlib urllib only; default http://127.0.0.1:11434, gemma4:31b)."""
    def __init__(self, model=None, max_tokens=900):
        self.url = (_dotenv("TRIAD_OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")
        self.model = model or _dotenv("TRIAD_LLM_MODEL") or "gemma4:31b"
        self.max_tokens = max_tokens
        self.num_ctx = int(_dotenv("TRIAD_OLLAMA_CTX") or "2048")
        self.keep_alive = _dotenv("TRIAD_OLLAMA_KEEP_ALIVE") or "60m"
        self.name = f"ollama:{self.model}"
        self._ensure_server()

    def _ping(self, timeout=2.5):
        import urllib.request
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=timeout) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False

    def _ensure_server(self):
        import subprocess, time
        if self._ping(timeout=3.0):
            return
        exe = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe")
        if not os.path.exists(exe):
            exe = "ollama"
        subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=(0x08000000 if os.name == "nt" else 0))
        for _ in range(30):
            time.sleep(0.5)
            if self._ping(timeout=2.0):
                return

    def complete(self, system, user, temperature=0.0):
        import urllib.request, time
        body = json.dumps({
            "model": self.model,
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": float(temperature),
                "num_predict": self.max_tokens,
                "num_ctx": self.num_ctx,
            },
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }).encode("utf-8")
        last = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(f"{self.url}/api/chat", data=body,
                                             headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=600) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return (data.get("message") or {}).get("content") or ""
            except Exception as e:
                last = e
                self._ensure_server()
                time.sleep(3 * (attempt + 1))
        raise last


class MockLLM:
    """Deterministic stand-in for tests: parses with keyword rules and writes template reports from the record."""
    name = "mock"

    def complete(self, system, user, temperature=0.0):
        if "TASK: parse" in system:
            txt = user.split("\nTEXT:", 1)[1].lower()
            et = next((e for e in ("earthquake", "flood", "cyclone", "attack", "conflict", "congestion", "surge") if e in txt), None)
            et = {"congestion": "port_congestion", "surge": "demand_surge"}.get(et, et)
            ents = json.loads(user.split("ENTITIES:")[1].split("\nTEXT:")[0])
            hits = sorted((v for v in ents.values() if v.lower() in txt), key=len, reverse=True)
            ent = hits[0] if hits else None
            sev = 0.8 if any(w in txt for w in ("severe", "major", "7.8", "halted", "collapsed")) else 0.5
            return json.dumps({"event_type": et, "entity": ent, "severity": sev, "confidence": 0.6, "evidence": user[-120:]})
        if "TASK: scenario" in system:
            txt = user.split("\nQUESTION:", 1)[1].lower()
            ents = json.loads(user.split("ENTITIES:")[1].split("\nQUESTION:")[0])
            hits = sorted((v for v in ents.values() if v.lower() in txt), key=len, reverse=True)
            ent = hits[0] if hits else None
            et = "attack" if any(w in txt for w in ("strait", "canal", "attack", "red sea")) else "earthquake"
            wk = re.search(r"(\d+)\s*week", txt)
            return json.dumps({"event_type": et, "entity": ent, "severity": 0.7, "onset_week": 250,
                               "duration_weeks": int(wk.group(1)) if wk else 8})
        rec = json.loads(user.split("RECORD:")[1])
        node = rec.get("most_anomalous_node", {})
        lines = [f"Risk report ({rec.get('title', 'disruption')}).",
                 f"Most anomalous node: {node.get('name')} (anomaly score {node.get('score')}).",
                 f"Recommended order change versus base-stock: {rec.get('order_change')} units.",
                 f"Recovery: {rec.get('recovery_weeks')} weeks; fill rate {rec.get('fill_rate')}."]
        if rec.get("kg_path"):
            lines.append("Cause traced through: " + " / ".join(rec["kg_path"]) + ".")
        return " ".join(lines)


def get_llm(prefer=None):
    """TRIAD_LLM = gemini | claude | ollama | triadgpt | mock | auto (default). auto: Gemini if its key is set, else Claude, else mock."""
    prefer = prefer or os.environ.get("TRIAD_LLM", "auto")
    if prefer == "triadgpt":
        from triad.llm_triadgpt import TriadGPTLLM
        return TriadGPTLLM()
    if prefer == "ollama":
        return OllamaLLM()
    if prefer == "gemini" or (prefer == "auto" and (_dotenv("GEMINI_API_KEY") or _dotenv("GOOGLE_API_KEY"))):
        return GeminiLLM()
    if prefer == "claude" or (prefer == "auto" and _dotenv("ANTHROPIC_API_KEY")):
        return ClaudeLLM()
    return MockLLM()


def _json(text):
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}


# ---------------------------------------------------------------- 1 parse signals
def parse_system():
    from triad.kg import EVENT_TYPES
    return ("TASK: parse. You extract one supply-chain disruption from a text. Answer with JSON only: "
            '{"event_type": one of ' + json.dumps(list(EVENT_TYPES)) + ' or null, "entity": the exact name of one '
            "entity from ENTITIES or null, \"severity\": 0..1, \"confidence\": 0..1, \"evidence\": a short quote}. "
            "Never name an entity that is not in ENTITIES.")


def parse_signal(llm, kg, text):
    from triad.kg import EVENT_TYPES
    system = parse_system()
    user = f"ENTITIES: {json.dumps(kg.entities())}\nTEXT: {text}"
    out = _json(llm.complete(system, user))
    ent = kg.link(out.get("entity"))
    out["entity_id"] = ent                                        # None if the LLM named something not in the graph
    out["entity_dropped"] = out.get("entity") is not None and ent is None
    if out.get("event_type") not in EVENT_TYPES:
        out["event_type"] = None
    out["severity"] = float(min(1.0, max(0.0, out.get("severity") or 0.0)))
    return out


# ---------------------------------------------------------------- 2 narrate
NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def numbers_in(obj):
    s = set()
    def walk(x):
        if isinstance(x, dict):
            [walk(v) for v in x.values()]
        elif isinstance(x, (list, tuple)):
            [walk(v) for v in x]
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            s.add(round(float(x), 2)); s.add(round(float(x), 1)); s.add(round(float(x))); s.add(round(float(x) * 100, 1))
        elif isinstance(x, str):
            for m in NUM.findall(x):
                s.add(round(float(m), 2))
    walk(obj)
    return s


def unsupported_numbers(text, record):
    allowed = numbers_in(record)
    bad = []
    for m in NUM.findall(text):
        v = float(m)
        if not any(abs(v - a) <= 0.051 for a in allowed):
            bad.append(m)
    return bad


NARRATE_SYSTEM = ("TASK: narrate. Write a concise risk report (4-7 sentences) for a supply-chain manager from RECORD. "
                  "Use only numbers that appear in RECORD, written as they appear (you may round to 1 decimal). "
                  "Name the anomalous node, what the policy is doing differently, the cause path, and the uncertainty. "
                  "Do not speculate beyond RECORD.")


def narrate(llm, record, retries=1):
    system = NARRATE_SYSTEM
    user = "RECORD: " + json.dumps(record, default=float)
    for attempt in range(retries + 1):
        text = llm.complete(system, user)
        bad = unsupported_numbers(text, record)
        if not bad:
            return {"text": text, "faithful_numbers": True, "unsupported": [], "attempts": attempt + 1, "llm": llm.name}
        user = "RECORD: " + json.dumps(record, default=float) + f"\nYour previous report used numbers not in RECORD: {bad}. Rewrite it."
    return {"text": text, "faithful_numbers": False, "unsupported": bad, "attempts": retries + 1, "llm": llm.name}


def faithfulness_perturbation(llm, record, perturbed):
    """Day 27 test: when the policy's action (or the anomalous node) changes, the narration must change with it."""
    a, b = narrate(llm, record), narrate(llm, perturbed)
    changed_input = (record.get("order_change") != perturbed.get("order_change") or
                     record.get("most_anomalous_node") != perturbed.get("most_anomalous_node"))
    key_b = [str(perturbed.get("order_change")), str((perturbed.get("most_anomalous_node") or {}).get("name"))]
    reflects = all(k in b["text"] for k in key_b if k and k != "None")
    return {"input_changed": changed_input, "narration_changed": a["text"] != b["text"],
            "reflects_new_values": reflects, "pass": (not changed_input) or (a["text"] != b["text"] and reflects)}


# ---------------------------------------------------------------- 3 what-if digital twin
def scenario_system():
    from triad.kg import EVENT_TYPES
    return ("TASK: scenario. Turn the manager's question into one scenario. JSON only: "
            '{"event_type": one of ' + json.dumps(list(EVENT_TYPES)) + ', "entity": exact name from ENTITIES, '
            '"severity": 0..1, "onset_week": integer 120..380, "duration_weeks": integer 1..52}.')


def what_if(llm, kg, question, run_fn):
    """run_fn(spec) -> record (runs the simulator and policies on the scenario, returns numbers)."""
    from triad.kg import EVENT_TYPES
    system = scenario_system()
    user = f"ENTITIES: {json.dumps(kg.entities())}\nQUESTION: {question}"
    spec = _json(llm.complete(system, user))
    spec["entity_id"] = kg.link(spec.get("entity"))
    if spec.get("event_type") not in EVENT_TYPES or spec["entity_id"] is None:
        return {"spec": spec, "error": "the question could not be mapped to an event on an entity in the graph"}
    spec["severity"] = float(min(1.0, max(0.0, spec.get("severity", 0.5))))
    spec["onset_week"] = int(min(380, max(120, spec.get("onset_week", 250))))
    spec["duration_weeks"] = int(min(52, max(1, spec.get("duration_weeks", 8))))
    record = run_fn(spec)
    return {"spec": spec, "record": record, "report": narrate(llm, record)}


# ---------------------------------------------------------------- 4 uncertainty-aware override
def override(llm, ctx, tau_e, tau_sigma, band=(0.5, 1.5)):
    """ctx: node, policy_order, human_order (or None), e (VAE error), sigma (mean posterior std).
    Code decides: under normal operation (e <= tau_e and sigma <= tau_sigma) the policy acts; when the world model is
    uncertain, a human proposal inside [band] x policy order is accepted, outside it is clipped to the band."""
    unsure = ctx["e"] > tau_e or ctx["sigma"] > tau_sigma
    h, p = ctx.get("human_order"), ctx["policy_order"]
    if not unsure or h is None:
        final, decision = p, "policy (world model confident)" if not unsure else "policy (no human proposal)"
    else:
        lo, hi = band[0] * p, band[1] * p
        final = min(max(h, lo), hi)
        decision = "human proposal accepted" if lo <= h <= hi else "human proposal clipped to the safety band"
    rec = dict(ctx, tau_e=tau_e, tau_sigma=tau_sigma, uncertain=bool(unsure), final_order=round(final, 1),
               decision=decision, band_low=round(band[0] * p, 1), band_high=round(band[1] * p, 1))
    rec["explanation"] = narrate(llm, {"title": "override decision", **rec})["text"]
    return rec
