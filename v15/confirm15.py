"""Rule V15: selection by the guard, then the single confirmation run and the descriptive conditions.
python confirm15.py select            choose one checkpoint (or B6) per training seed on the selection scenarios
python confirm15.py confirm           one run on the confirmation scenarios; refuses to start if a file changed or a result exists
python confirm15.py extra             withheld mechanism, five stress conditions, two historical replays (descriptive)"""
import sys, json, time, hashlib, os
from simlib import *
from rules import boot
import eval15 as E, happo15 as H, torch
OUT = HERE + "/results"; os.makedirs(OUT, exist_ok=True); SEEDS = range(5); REC_MARGIN = 0.5
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
FROZEN = ("confirm_rule_v15.md", "sim.c", "simlib.py", "rules.py", "rules_v15.json", "eval15.py", "happo15.py", "confirm15.py")
def check():
    want = json.load(open(HERE + "/freeze_v15.json"))
    for f, h in want.items(): assert sha(f"{HERE}/{f}") == h, f"{f} changed after the freeze"
def extra_metrics(bank, sc, y):
    on = bank.on[sc]; f = bank.f[sc]; bu, fw = np.zeros(len(sc)), np.full(len(sc), np.nan); D = bank.D[sc].sum(2)
    for b in range(len(sc)):
        w = np.zeros(W, bool); ne = 0
        for o in on[b]:
            if o >= 0 and o - 12 >= WARM and o + 52 < W: w[o:o + 52] = True; ne += 1
        if ne: bu[b] = np.maximum(0, y[b] - f[b])[w].sum() / ne; nb = np.maximum(0, np.diff(np.concatenate([[y[b][0]], y[b]]))); fw[b] = 1 - nb[w].sum() / D[b][w].sum()
        else: bu[b] = np.nan
    return bu, fw
def evaluate_all(name, bank, drl=True, clusters=False):
    T = bank.T; r = E.rule_of(name); wm = H.WM(name); run = H.Runner(T, wm, r); sc = np.arange(len(bank.seeds)); P = E.policies(T, r); R = {}; Y = {}
    torch.set_num_threads(1)
    for k in ("B2", "B0", "B5", "B6"): s = Sim(bank, sc, **P[k]); c = s.run(); Y[k] = s.y.copy(); R[k] = dict(cost=c)
    if drl:
        ch = json.load(open(OUT + "/chosen.json"))[name]
        for i in SEEDS:
            k = f"DRL{i}"
            if ch[i]["it"] == 0: Y[k] = Y["B6"]; R[k] = dict(cost=R["B6"]["cost"].copy()); continue
            d = torch.load(f"{HERE}/drl/drl_{name}_s{i}.pt", weights_only=False); A = H.load_actors(dict(d["ckpts"])[ch[i]["it"]]); o = run.play(bank, sc, A, False); Y[k] = o["y"].copy(); R[k] = dict(cost=o["cost"])
    for k in R:
        rl, rc, cl = metrics(bank, sc, Y[k], Y["B2"], True); bu, fw = extra_metrics(bank, sc, Y[k]); R[k].update(res_loss=rl, rec_elig=rc, fill=fill(bank, sc, Y[k]), bu=bu, fill_win=fw)
        if clusters: R[k]["clusters"] = cl
    return R
def select():
    out = {}
    for name in E.PIPES:
        T = Topo(name); r = E.rule_of(name); bank = Bank(T, list(range(280, 320)) + list(range(60000, 60200))); wm = H.WM(name); out[name] = []
        for i in SEEDS:
            d = torch.load(f"{HERE}/drl/drl_{name}_s{i}.pt", weights_only=False); R = H.score(T, wm, r, bank, [H.load_actors(a) for _, a in d["ckpts"]]); b6 = [float(np.nanmean(x)) for x in R[1][:3]]
            tab = [dict(it=0, cost=b6[0], res_loss=b6[1], rec=b6[2])] + [dict(it=int(d["ckpts"][j][0]), cost=float(np.mean(x[0])), res_loss=float(np.mean(x[1])), rec=float(np.nanmean(x[2]))) for j, x in enumerate(R[2:])]
            ok = [t for t in tab if t["rec"] <= b6[2] + REC_MARGIN / 2 + 1e-9]; pick = min(ok, key=lambda t: t["cost"]); out[name].append(dict(pick, table=tab)); print(name, "seed", i, "chosen", pick["it"], {k: round(pick[k] - tab[0][k], 3) for k in ("cost", "res_loss", "rec")}, flush=True)
    json.dump(out, open(OUT + "/chosen.json", "w"), indent=1)
fmt = lambda z: f"{z['mean']:+.3f} [{z['lo']:+.3f}, {z['hi']:+.3f}]"
def report(name, R, title):
    M = ("cost", "res_loss", "rec_elig"); mg = 0.01 * R["B2"]["cost"].mean(); L = [f"{title}: {name}, n={len(R['B2']['cost'])}", "policies cost/res_loss/rec_elig/fill/backlog unit weeks per disruption/fill in windows: " + "; ".join(f"{k} " + "/".join(f"{np.nanmean(R[k][m]):.3f}" for m in ("cost", "res_loss", "rec_elig", "fill", "bu", "fill_win")) for k in R)]; J = dict(n=len(R["B2"]["cost"]), margin=mg, means={k: {m: float(np.nanmean(v[m])) for m in ("cost", "res_loss", "rec_elig", "fill", "bu", "fill_win")} for k, v in R.items()})
    for a, b in (("B6", "B2"), ("B5", "B2"), ("B2", "B0"), ("B6", "B5")): J[f"{a}-{b}"] = {m: boot(R[a][m] - R[b][m]) for m in M + ("fill",)}
    d = J["B6-B2"]; ok = [d["cost"]["up95"] < mg, d["res_loss"]["hi"] < 0, d["rec_elig"]["hi"] < 0]; J["primary"] = [bool(x) for x in ok]; L.append(f"PRIMARY B6 - B2: cost {fmt(d['cost'])} up95 {d['cost']['up95']:+.3f} (margin {mg:.3f}) | res_loss {fmt(d['res_loss'])} | rec_elig {fmt(d['rec_elig'])} -> {'PASS' if all(ok) else 'FAIL'} {ok}")
    dr = [k for k in R if k.startswith("DRL")]
    if dr:
        for b in ("B2", "B6"): J[f"DRL-{b}"] = {m: E.hboot([R[k][m] - R[b][m] for k in dr]) for m in M + ("fill",)}
        d2, d6 = J["DRL-B2"], J["DRL-B6"]; sp = []
        for k in dr: v, o_ = E.verdict(R[k], R["B2"], mg); sp.append(bool(all(o_)))
        J["drl_seeds_pass"] = sp; J["H4"] = [bool(d6["cost"]["hi"] < 0), bool(d6["rec_elig"]["up95"] < REC_MARGIN)]
        L += [f"DRL - B2: " + " | ".join(f"{m} {fmt(d2[m])}" for m in M) + f"; seeds passing H1 to H3: {sum(sp)}/5", f"DRL - B6: " + " | ".join(f"{m} {fmt(d6[m])}" for m in M) + f"; rec up95 {d6['rec_elig']['up95']:+.3f} -> H4 {'SHOWN' if all(J['H4']) else 'not shown'} {J['H4']}"]
        J["p_improve"] = {b: {m: float(np.mean([[np.nanmean(np.where(np.isfinite(R[k][m] - R[b][m]), (R[k][m] < R[b][m]) + 0.5 * (R[k][m] == R[b][m]), np.nan))] for k in dr])) for m in M} for b in ("B2", "B6")}
    return J, L
def confirm():
    check(); f = OUT + "/confirm_v15.json"; assert not os.path.exists(f), "the confirmation has already been run"; J, L = {}, [f"rule V15 confirmation, {time.strftime('%Y-%m-%d %H:%M')}, rule sha256 {sha(HERE + '/confirm_rule_v15.md')}"]
    for name in E.PIPES:
        T = Topo(name); bank = Bank(T, range(54000, 54500 if T.p.fm is not None else 55000)); R = evaluate_all(name, bank, clusters=True); J[name], l = report(name, R, "CONFIRMATION"); L += l + [""]; print("\n".join(l), flush=True)
        np.savez_compressed(f"{OUT}/confirm_{name}.npz", **{f"{k}__{m}": v for k, d in R.items() for m, v in d.items()})
    n = sum(all(J[p]["primary"]) for p in J); L.append(f"HEADLINE: {n} of 6 pipelines pass H1 to H3 with B6 (needs 5) -> {'PASS' if n >= 5 else 'FAIL'}"); print(L[-1]); json.dump(J, open(f, "w"), indent=1); open(OUT + "/confirm_v15.txt", "w").write("\n".join(L) + "\n")
def extra():
    check(); J, L = {}, []
    for name in E.PIPES:
        T = Topo(name); fm = T.p.fm is not None; J[name] = {}
        for cond, s0 in (("heldout", 76000),) + E.STRESS:
            n = 200 if cond == "heldout" else (40 if fm else 100); bank = Bank(T, range(s0, s0 + n), cond); J[name][cond], l = report(name, evaluate_all(name, bank), cond); L += l + [""]; print("\n".join(l), flush=True)
        for case in ("redsea", "quake"):
            os.chdir(SRC); from triad.casestudy import build_case; from triad.kg import SupplyKG
            sc = build_case(T.p, case if case == "redsea" else "earthquake", SupplyKG(T.p, f"{T.p.topo_name}_{'redsea' if case == 'redsea' else 'ecuador'}"))[0]; os.chdir(HERE); bank = Bank(T, range(90000, 90050), sched_of=lambda s: sc); J[name][case], l = report(name, evaluate_all(name, bank), "REPLAY " + case); L += l + [""]; print("\n".join(l), flush=True)
    json.dump(J, open(OUT + "/extra_v15.json", "w"), indent=1); open(OUT + "/extra_v15.txt", "w").write("\n".join(L) + "\n")
if __name__ == "__main__": {"select": select, "confirm": confirm, "extra": extra}[sys.argv[1]]()
