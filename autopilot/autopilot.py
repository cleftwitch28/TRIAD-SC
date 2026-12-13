"""TRIAD-SC v12 Kaggle autopilot (8 Dec 2026). Runs every 30 minutes in GitHub Actions, so it works while the laptop
is off. It only uses the official Kaggle CLI with the account's own API token (repository secrets KAGGLE_USERNAME
and KAGGLE_KEY, which only the account owner sets; this script never prints them).

What it does on every run, in this order:
1. For every v12 notebook it is responsible for (config.json "queue"), find its current Kaggle kernel and status.
2. A notebook whose last session ended (complete) but whose evaluation is not finished is CONTINUED: the next session
   is pushed to its partner kernel ("<slug>-b" <-> "<slug>"), with the finished session's output attached as input
   (kernel_sources), so v12_driver.restore() resumes from the saved state. Two kernels alternate because a notebook
   cannot attach its own output.
3. Done = that session's output contains v12/logs/driver.log with the line "evaluation complete".
4. A session that ended in error is continued the same way (the state is saved every 15 min) at most
   config.max_errors times per notebook; after that the notebook is marked "needs Shyam" and left alone.
5. Free slots (config.max_active, Kaggle allows 5 CPU sessions at once) are filled from the queue in order;
   continuations go before new notebooks.
6. When every notebook in the queue is done, the summary notebook is pushed once with all final outputs attached.
State: autopilot/state.json (committed back by the workflow), log: autopilot/log.md (newest first).
Dry run: python autopilot.py --dry-run   (decides and logs, pushes nothing)
"""
import os, re, sys, json, glob, shutil, subprocess, tempfile, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, "config.json")))
STATE_F, LOG_F = os.path.join(HERE, "state.json"), os.path.join(HERE, "log.md")
NB_DIR = os.path.join(HERE, "notebooks")
DRY = "--dry-run" in sys.argv
KAGGLE = os.environ.get("KAGGLE_CLI", "kaggle")
USER = CFG["username"]
NOW = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
_lines = []


def log(m):
    _lines.append(f"- {NOW} {m}")
    print(m, flush=True)


def kag(*args, timeout=600):
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def status(ref):
    """running | queued | complete | error | cancelled | missing | unknown"""
    rc, out = kag("kernels", "status", ref, timeout=120)
    low = out.lower()
    if "404" in low or "not found" in low:
        return "missing"
    for s in ("running", "queued", "complete", "error", "cancel"):
        if re.search(rf"\b{s}", low):
            return "cancelled" if s == "cancel" else s
    return "unknown"


def my_kernels():
    rc, out = kag("kernels", "list", "--mine", "--page-size", "200", "--csv", timeout=120)
    rows = {}
    lines = [l for l in out.splitlines() if l.strip()]
    if rc != 0 or not lines or not lines[0].lower().startswith("ref"):
        # never act on an empty list: that could start a second copy of a notebook that is already running
        sys.exit("STOP: 'kaggle kernels list' failed (are the KAGGLE_USERNAME / KAGGLE_KEY secrets set?):\n" + out[-1500:])
    import csv
    for r in csv.DictReader(lines):
        rows[r["ref"]] = r.get("title", "")
    return rows


def norm(key):
    return key.replace("_", "-").lower()


def slugs(key, mine):
    """(slug_a, title_a, slug_b): slug_a = the kernel made in the browser for this notebook if there is one
    (matched on the slug or the title, so a browser notebook is never started a second time)."""
    tail = norm(key)
    found = [ref for ref, title in mine.items() if not ref.lower().endswith("-b") and
             (ref.lower().endswith(tail) or re.search(rf"(?<![a-z0-9]){re.escape(key.lower())}(?![a-z0-9])",
                                                    re.sub(r"[\s\-]+", "_", title.lower())))]
    a = found[0] if found else f"{USER}/triad-sc-v12-{tail}"
    return a, mine.get(a) or a.split("/")[1], a + "-b"


def other(st, key):
    return st[key]["b"] if st[key]["current"] == st[key]["a"] else st[key]["a"]


def is_done(ref):
    """Download the finished session's small text outputs and look for 'evaluation complete' in v12/logs/driver.log,
    or, if that file did not come down, in the notebook's own saved output (the driver prints the same line)."""
    d = tempfile.mkdtemp(prefix="kout_")
    pat = r"(driver\.log|__notebook__\.ipynb|__results__\.html|\.log)$"
    try:
        for _ in range(2):                                                      # one retry: downloads sometimes fail
            rc, out = kag("kernels", "output", ref, "-p", d, "--file-pattern", pat, timeout=1800)
            files = [f for f in glob.glob(os.path.join(d, "**", "*"), recursive=True) if os.path.isfile(f)]
            if files:
                break
        if not files:
            log(f"  could not download the outputs of {ref}: {out.strip()[-300:]}")
            return None                                                         # cannot tell
        return any("evaluation complete" in open(f, errors="ignore").read() for f in files)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def dataset_for(key):
    """The code dataset a notebook attaches: config "datasets" maps a key prefix (e.g. "dev_") to its own dataset."""
    for pre, ds in CFG.get("datasets", {}).items():
        if key.startswith(pre):
            return ds
    return CFG["dataset"]


def extra_datasets(key):
    """More datasets for one notebook: config "extra_datasets" maps a key (or key prefix) to a list (13 Dec: TRIAD-GPT v2 code)."""
    return [ds for pre, lst in CFG.get("extra_datasets", {}).items() if key.startswith(pre) for ds in lst]


def push(key, ref, title, sources, template):
    """Push one session (a new version of kernel `ref`) that runs notebook `template` with `sources` attached."""
    d = tempfile.mkdtemp(prefix="kpush_")
    try:
        shutil.copy(os.path.join(NB_DIR, template), os.path.join(d, "notebook.ipynb"))
        meta = {"id": ref, "title": title, "code_file": "notebook.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
                "enable_internet": False, "dataset_sources": [dataset_for(key)] + extra_datasets(key), "kernel_sources": sources,
                "competition_sources": [], "model_sources": []}
        if key.startswith(tuple(CFG.get("gpu_prefixes", []))):     # 12 Dec: TRIAD-GPT jobs need a GPU and internet
            meta.update(enable_gpu=True, enable_internet=True, machine_shape=CFG.get("gpu_shape", "NvidiaTeslaT4"))
        json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
        if DRY:
            log(f"DRY RUN: would push {ref} ({template}) with inputs {sources}")
            return True
        rc, out = kag("kernels", "push", "-p", d, timeout=600)
        ok = rc == 0 and "error" not in out.lower()
        log(f"{'pushed' if ok else 'PUSH FAILED'} {ref} ({key}) inputs {sources}: {out.strip()[:300]}")
        return ok
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    st = json.load(open(STATE_F)) if os.path.exists(STATE_F) else {}
    mine = my_kernels()
    queue = CFG["queue"]
    active, to_continue = 0, []
    for key in queue:
        a, title_a, b = slugs(key, mine)
        s = st.setdefault(key, {"a": a, "title_a": title_a, "b": b, "current": None, "sessions": 0,
                                "errors": 0, "state": "waiting"})
        if s["state"] in ("done", "needs Shyam"):
            continue
        if s["current"] is None:                     # adopt a kernel started in the browser
            sa = status(a) if a in mine else "missing"
            if sa in ("running", "queued", "complete", "error"):
                s.update(current=a, sessions=1, state="running")
                log(f"{key}: adopted browser kernel {a} ({sa})")
            else:
                continue                             # not started yet
        cur = s["current"]
        stt = status(cur)
        if stt in ("running", "queued", "unknown"):
            active += 1; s["state"] = "running"; continue
        if stt == "complete":
            s["last_ok"] = cur
            dn = False if s.get("checked") == cur else is_done(cur)
            s["checked"] = cur
            if dn:
                s["state"] = "done"; log(f"{key}: DONE after {s['sessions']} session(s) ({cur})"); continue
            if dn is None:
                log(f"{key}: {cur} complete but its driver.log could not be read - continuing anyway")
            to_continue.append(key)
        elif stt in ("error", "cancelled"):
            s["errors"] += 1
            if s["errors"] > CFG["max_errors"]:
                s["state"] = "needs Shyam"
                log(f"{key}: {cur} ended '{stt}' {s['errors']} times - stopped; look at its log on Kaggle")
                continue
            log(f"{key}: {cur} ended '{stt}' (error {s['errors']} of {CFG['max_errors']} allowed) - re-running it "
                f"from the last good session ({s.get('last_ok') or 'none: from the start'})")
            s["retry"] = True
            to_continue.append(key)
        elif stt == "missing":
            log(f"{key}: {cur} not found on Kaggle - left alone"); s["state"] = "needs Shyam"
    free = CFG["max_active"] - active
    pri = tuple(CFG.get("priority", []))             # key prefixes that get free slots first (e.g. "dev_")
    news = [k for k in queue if st[k]["current"] is None and st[k]["state"] == "waiting"]
    order = ([("c", k) for k in to_continue if k.startswith(pri)] if pri else []) + \
            ([("n", k) for k in news if k.startswith(pri)] if pri else []) + \
            [("c", k) for k in to_continue if not (pri and k.startswith(pri))] + \
            [("n", k) for k in news if not (pri and k.startswith(pri))]
    for kind, key in order:                          # priority keys first, then continuations, then new notebooks
        if free <= 0:
            break
        s = st[key]
        if kind == "n":
            first = CFG.get("first_inputs", {}).get(key, [])   # e.g. trained models of an earlier run to re-evaluate
            if push(key, s["a"], s["title_a"], first, f"v12_{key}.ipynb"):
                if not DRY:
                    s.update(current=s["a"], sessions=1, state="running")
                free -= 1
            continue
        retry = s.pop("retry", False)
        if retry:                    # error: same kernel again, inputs = last good session
            nxt, src = s["current"], ([s["last_ok"]] if s.get("last_ok") else [])
        else:                                        # normal: partner kernel, input = the session that just ended
            nxt, src = other(st, key), [s["current"]]
        title = s["title_a"] if nxt == s["a"] else nxt.split("/")[1]
        if push(key, nxt, title, src, f"v12_{key}.ipynb"):
            if not DRY:
                s.update(current=nxt, sessions=s["sessions"] + 1, state="running")
            free -= 1
        elif retry:
            s["retry"] = True
    if all(st[k]["state"] == "done" for k in queue) and not st.get("_summary"):
        refs = [st[k]["current"] for k in queue]
        if push("summary", f"{USER}/triad-sc-v12-summary", "triad-sc-v12-summary", refs, "v12_summary.ipynb") and not DRY:
            st["_summary"] = NOW
    counts = {}
    for k in queue:
        counts[st[k]["state"]] = counts.get(st[k]["state"], 0) + 1
    events = len(_lines)
    log(f"tick: {counts}; slots used {CFG['max_active'] - free}/{CFG['max_active']}")
    if not DRY:
        json.dump(st, open(STATE_F, "w"), indent=1)
    rows = ["| notebook | state | sessions | current kernel |", "|---|---|---|---|"]
    rows += [f"| {k} | {st[k]['state']} | {st[k]['sessions']} | {st[k]['current'] or '-'} |" for k in queue]
    if not DRY:
        open(os.path.join(HERE, "STATUS.md"), "w").write(
            "# v12 on Kaggle - status (updated by the autopilot when something changes)\n\n" + "\n".join(rows) + "\n")
    if events == 0 and not DRY:
        return                                       # nothing happened: keep the log (and the repository) quiet
    old = open(LOG_F).read() if os.path.exists(LOG_F) else "# v12 autopilot log (newest first)\n"
    head, _, rest = old.partition("\n")
    open(LOG_F, "w").write(head + "\n" + "\n".join(reversed(_lines)) + "\n" + rest)


if __name__ == "__main__":
    main()
