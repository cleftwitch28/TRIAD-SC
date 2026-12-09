r"""Status of the TRIAD-SC v12 Kaggle notebooks (8 Dec 2026).

    python kaggle_status.py            all your v12 notebooks: status, last run time, and for every FINISHED session
                                       the last progress lines and the verdict (downloaded from its output)
    python kaggle_status.py --quick    status and run time only (no downloads)

Needs the official Kaggle CLI and your token in %USERPROFILE%\.kaggle\kaggle.json (kaggle.com -> Settings -> API ->
Create New Token). kaggle_status.bat sets this up in its own small environment, so your main Python is not touched.
Kaggle does not give the log of a session while it is still running; for those you see "running" and the start time,
and the full log once that session ends (or open the version's log on kaggle.com).
"""
import os, re, sys, csv, glob, shutil, tempfile, subprocess

KAGGLE = os.environ.get("KAGGLE_CLI") or shutil.which("kaggle") or "kaggle"
QUICK = "--quick" in sys.argv


def kag(*a, timeout=600):
    r = subprocess.run([KAGGLE, *a], capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def status(ref):
    rc, out = kag("kernels", "status", ref, timeout=120)
    low = out.lower()
    for s in ("running", "queued", "complete", "error", "cancel"):
        if re.search(rf"\b{s}", low):
            return {"cancel": "cancelled"}.get(s, s)
    return "unknown (" + out.strip()[:60] + ")"


def details(ref):
    """Last progress lines and verdict lines of a finished session."""
    d = tempfile.mkdtemp(prefix="kst_")
    try:
        pat = r"(driver\.log|verdict_v12\.txt|.*_res_v12.*\.log)$"
        rc, _ = kag("kernels", "output", ref, "-p", d, "--file-pattern", pat, timeout=1800)
        if rc != 0 or not glob.glob(os.path.join(d, "**", "driver.log"), recursive=True):
            kag("kernels", "output", ref, "-p", d, timeout=3600)                 # older CLI: whole output
        out = []
        for f in glob.glob(os.path.join(d, "**", "driver.log"), recursive=True):
            lines = open(f, errors="ignore").read().splitlines()
            prog = [l for l in lines if re.search(r"s0: \(|FINISHED|paused|FAILED|evaluation|complete", l)]
            out += ["    " + l for l in prog[-4:]]
        for f in glob.glob(os.path.join(d, "**", "verdict_v12.txt"), recursive=True):
            for l in open(f, errors="ignore").read().splitlines():
                if "SEED-AVERAGED" in l or "RULE V12" in l:
                    out.append("    " + l.strip()[:220])
        return out or ["    (no driver.log in this session's output)"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    rc, out = kag("kernels", "list", "--mine", "--page-size", "200", "--csv", timeout=120)
    lines = [l for l in out.splitlines() if l.strip()]
    if rc != 0 or not lines or not lines[0].lower().startswith("ref"):
        sys.exit("Kaggle CLI failed - is kaggle.json in %USERPROFILE%\\.kaggle ?\n" + out[:500])
    rows = [r for r in csv.DictReader(lines) if "v12" in (r["ref"] + r.get("title", "")).lower()]
    rows.sort(key=lambda r: r["ref"])
    print(f"{len(rows)} v12 notebooks on your account\n")
    print(f"{'notebook':48s} {'status':10s} last run (UTC)")
    print("-" * 85)
    for r in rows:
        s = status(r["ref"])
        print(f"{r['ref'].split('/')[1][:48]:48s} {s:10s} {r.get('lastRunTime', '')[:16]}")
        if not QUICK and s in ("complete", "error"):
            print("\n".join(details(r["ref"])))
    print("\nTimes are UTC (IST = UTC + 5:30). 'complete' = that session ended: it either finished the whole job "
          "(look for 'evaluation complete' / RULE V12) or paused at 11 h and needs its next session.")


if __name__ == "__main__":
    main()
