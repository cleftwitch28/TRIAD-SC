"""One-time detection evaluation on the sealed TEST seeds (10000-10099).

Protocol (frozen in DETECTION_TEST_plan.md before any TEST window is scored):
  * Detectors, training data, seeds and hyperparameters are exactly those of triad/detection.py run():
    VAE seeds 0-4 (loaded from assets, not retrained), PCA16, IsolationForest, raw backlog rule,
    LSTM-AE and USAD refit on the same clean FIT windows with the same seeds.
  * USAD's alpha is the value chosen on VAL trained mechanisms (read back from detection.json); it is not re-chosen.
  * The alarm threshold tau is the one in detection.json (95th percentile of clean FIT chain scores, VAE seed 0).
  * TEST splits: seeds 10000-10099, trained mechanisms and the held-out transport delay, built by Pipeline.build_split.
  * Reported for every pipeline, whatever the values: chain ROC-AUC per detector (VAE mean and SD over 5 seeds),
    VAE seed 0 minus each baseline with the paired episode bootstrap (1000 resamples, seed 0),
    and at tau: false-alarm rate on clean TEST weeks, detection rate under each mechanism.

Modes:
  --check-val   refit the baselines and recompute the VAL numbers only; compare with detection.json (does not touch TEST)
  --run-test    the one-time TEST evaluation; a pipeline already in detection_test.json is never run again
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from triad import core as C
from triad.pipeline import Pipeline, chain_auc, chain_scores
from triad.assets import load_scaler
from triad.detection import (vae_scores, fit_lstmae, lstmae_scores, fit_usad, usad_scores, boot_diff)

PIPES = ["serial_m5", "serial_fm", "grid_m5", "grid_fm", "willems_m5", "willems_fm"]


def fit_baselines(fZ, fit, epochs=30):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    Xc = fZ[fit["cs"]]
    pca = PCA(n_components=C.LATENT, random_state=0).fit(Xc.reshape(-1, C.D_IN))
    iso = IsolationForest(n_estimators=200, max_samples=4096, random_state=0).fit(Xc.reshape(-1, C.D_IN)[::2])
    lae = fit_lstmae(Xc, epochs=epochs)
    usad, mm = fit_usad(Xc.reshape(-1, C.D_IN), epochs=epochs)
    return dict(
        PCA16=lambda Z, s: ((pca.inverse_transform(pca.transform(Z.reshape(-1, C.D_IN))) - Z.reshape(-1, C.D_IN)) ** 2).sum(1),
        IForest=lambda Z, s: -iso.score_samples(Z.reshape(-1, C.D_IN)),
        backlog=lambda Z, s: s["X"][:, :, 1].sum(axis=1).astype(float),
        LSTMAE=lambda Z, s: lstmae_scores(lae, Z),
        USAD=(usad, mm))


def evaluate(name, root, seedsets, log):
    pipe = Pipeline(name)
    out = Path(root) / name
    det = json.loads((out / "detection.json").read_text())
    S = det["S"]
    sc = load_scaler(out / "scaler.npz")
    alpha = float([k for k in det["detectors"] if k.startswith("USAD")][0].split("alpha ")[1].rstrip(")"))
    tau = det["threshold"]["tau_chain_p95_fit_clean"]
    t0 = time.time()
    fit = pipe.build_split(C.FIT_SEEDS, C.TRAIN_MECHANISMS, S)
    fZ = sc.transform(fit["X"])
    B = fit_baselines(fZ, fit)
    log(f"[{name}] baselines refit in {time.time() - t0:.0f} s")
    usad, mm = B.pop("USAD")
    B["USAD"] = lambda Z, s: usad_scores(usad, mm, Z, alpha)
    res = {"pipeline": name, "usad_alpha": alpha, "tau": tau}
    vaes = [C.load_model(out / f"vae_s{k}.pt") for k in range(5)]
    for mechs_label, seeds in seedsets.items():
        res[mechs_label] = {"seeds": [seeds.start, seeds.stop - 1], "splits": {}}
        for lab, mech in (("trained", C.TRAIN_MECHANISMS), ("transport_delay", C.HELD_OUT)):
            _one(res[mechs_label]["splits"], lab, pipe, seeds, mech, S, sc, vaes, B, tau, name, mechs_label, log)
    return res, det


def _one(store, lab, pipe, seeds, mech, S, sc, vaes, B, tau, name, mechs_label, log):
    if True:
        sp = pipe.build_split(seeds, mech, S)
        Z = sc.transform(sp["X"])
        vs = [vae_scores(m, Z) for m in vaes]
        va = [chain_auc(v, sp) for v in vs]
        r = {"VAE": [float(np.mean(va)), float(np.std(va, ddof=1))]}
        for nm, f in B.items():
            s_b = f(Z, sp)
            r[nm] = {"auc": float(chain_auc(s_b, sp)), "VAE_minus": boot_diff(vs[0], s_b, sp, n_boot=1000)}
        cs, pos, neg = chain_scores(vs[0], sp)
        r["at_tau"] = {"detection_rate": float((cs[pos] > tau).mean()), "n_pos": int(pos.sum()),
                       "false_alarm_rate": float((cs[neg] > tau).mean()), "n_neg": int(neg.sum()),
                       "false_alarms": int((cs[neg] > tau).sum())}
        store[lab] = r
        log(f"[{name}] {mechs_label} {lab}: VAE {r['VAE'][0]:.3f}±{r['VAE'][1]:.4f} | "
            + " | ".join(f"{k} {v['auc']:.3f}" for k, v in r.items() if isinstance(v, dict) and "auc" in v))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check-val", action="store_true")
    g.add_argument("--run-test", action="store_true")
    ap.add_argument("--assets", default="assets")
    ap.add_argument("--pipes", nargs="*", default=PIPES)
    a = ap.parse_args()
    if a.check_val:
        for p in a.pipes:
            res, det = evaluate(p, a.assets, {"VAL": C.VAL_SEEDS}, print)
            res = res["VAL"]
            d = det["detectors"]
            pairs = [("VAE trained", res["splits"]["trained"]["VAE"][0], d["VAE"]["trained"][0]),
                     ("VAE held", res["splits"]["transport_delay"]["VAE"][0], d["VAE"]["transport_delay"][0])]
            for nm, key in (("PCA16", "PCA16"), ("IForest", "IForest"), ("backlog", "backlog rule"), ("LSTMAE", "LSTM-AE")):
                pairs.append((nm + " trained", res["splits"]["trained"][nm]["auc"], d[key]["trained"][0]))
                pairs.append((nm + " held", res["splits"]["transport_delay"][nm]["auc"], d[key]["transport_delay"][0]))
            uk = [k for k in d if k.startswith("USAD")][0]
            pairs.append(("USAD held", res["splits"]["transport_delay"]["USAD"]["auc"], d[uk]["transport_delay"][0]))
            for nm, x, y in pairs:
                print(f"  {p:11s} {nm:16s} recomputed {x:.4f}  detection.json {y:.4f}  diff {x - y:+.4f}")
        return
    out = Path("detection_test.json")
    if out.exists():                       # only a crashed run may be resumed, and only for unfinished pipelines
        allres = json.loads(out.read_text())
        todo = [p for p in a.pipes if p not in allres["results"]]
        if not todo:
            sys.exit("detection_test.json already holds every requested pipeline: the TEST evaluation runs once.")
        allres.setdefault("resumed", []).append({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "pipes": todo})
    else:
        allres = {"protocol": "DETECTION_TEST_plan.md", "started": time.strftime("%Y-%m-%d %H:%M:%S"), "results": {}}
        todo = a.pipes
    for p in todo:
        allres["results"][p], _ = evaluate(p, a.assets, {"VAL": C.VAL_SEEDS, "TEST": C.TEST_SEEDS}, print)
        out.write_text(json.dumps(allres, indent=1))
    allres["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out.write_text(json.dumps(allres, indent=1))
    print("wrote", out.resolve())


if __name__ == "__main__":
    main()
