# DETECTION_TEST_plan.md: one-time detection evaluation on the sealed TEST seeds

Frozen on 19 December 2026, before any TEST window is scored. This file and `detection_test.py` are hashed in
`DETECTION_TEST_plan.sha256` and pushed to the public repository before the run.

## Why
The detection results in the manuscript (Section 7.6, Table 17) are computed on VAL seeds 320–399. VAL was not used
to fit any detector, but it was used to pick USAD's alpha. The TEST seeds 10000–10099 were set aside for the
detection benchmark and have never been scored by any detector. This plan opens them once.

## What runs
- Pipelines: all six (`serial_m5`, `serial_fm`, `grid_m5`, `grid_fm`, `willems_m5`, `willems_fm`).
- Seeds: TEST 10000–10099, built with `Pipeline.build_split`, once for the trained mechanisms (supplier outage,
  demand spike) and once for the held-out transport delay.
- Detectors, exactly as in `triad/detection.py run()`:
  - VAE: the five frozen checkpoints `vae_s0`–`vae_s4.pt` from the assets (no retraining);
  - PCA16, IsolationForest, raw backlog rule, LSTM-AE and USAD, refit on the same clean FIT windows with the same
    random seeds and hyperparameters (see the reproduction check below).
  - USAD alpha: the VAL choice stored in `detection.json`, not re-chosen.
  - Alarm threshold tau: the value stored in `detection.json` (95th percentile of clean FIT chain scores, VAE seed 0).

## Reproduction check, run on VAL before this file was hashed
`--check-val` on `serial_m5` reproduced the published VAL AUCs to four decimals for the VAE, PCA16, IsolationForest,
backlog rule and LSTM-AE, and the alarm rates at tau exactly (TPR 0.6202, FPR 0.0563, transport-delay TPR 0.8695). USAD
did not reproduce exactly: 0.8045 against 0.8037 on trained mechanisms, 0.8609 against 0.8658 on transport delay. Cause: the original USAD weights were never saved, and USAD's adversarial training
amplifies floating-point differences between machines (the published run was on another machine and torch build).
Consequence for this run: every baseline, USAD included, is refit once, and the same fitted models are scored on
VAL and on TEST in the same process. The manuscript reports the TEST numbers beside these same-run VAL numbers,
states the USAD difference above, and keeps the published VAL table unchanged.

## What is reported, whatever the values
For each pipeline and each mechanism type, on TEST and on VAL from the same refit:
1. chain ROC-AUC of every detector (VAE: mean and SD over its five seeds);
2. VAE seed 0 minus each baseline, with the paired episode bootstrap 95% interval (1000 resamples, seed 0);
3. at tau: the false-alarm rate on clean TEST weeks (count and rate) and the detection rate under each mechanism.

All of it goes into the manuscript's Section 7.6 next to the VAL results, with no selection among pipelines,
detectors or metrics. No hypothesis threshold is attached: the TEST results are reported as estimates with intervals.

## Rules
- Run once: `python detection_test.py --run-test` refuses to run if `detection_test.json` exists.
- A crash allows re-running only the pipelines that did not finish (`--pipes ...`), noted in this file's addendum.
- No detector, threshold, alpha or split may change after this file is hashed.
