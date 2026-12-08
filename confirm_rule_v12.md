# Rule V12: pre-specified confirmation and analysis plan for v12 (written 8 Dec 2026, before any v12 training)

Freeze: `confirm_rule_v12.sha256` holds the sha256 of this file. `evaluate_v12.py` refuses to run if they differ.
Public timestamp (reviewer-loopholes L16): post this file and its hash on OSF or in a public GitHub commit **before**
the first v12 training notebook starts, and record the link here in a separate file (this file must not change).
Earlier rules (V-CONF, V11) were internally pre-specified and hash-locked; only V12 is publicly time-stamped.

## 1. What v12 is
v12 = v11 (recovery-cost automaton, critic sees its 6 numbers, learned Lagrange multiplier, two-stage checkpoint
choice), unchanged in its learning settings, with two changes:
1. The residual corrects a **tuned static anchor** instead of single-S base-stock at S0 (blind spot of 8 Dec: a
   re-tuned heuristic matched v10's resilience on 3 of 6 pipelines).
2. It runs on **all six pipelines** (serial, grid 2x3, Willems chain 1; M5-calibrated and Favorita demand) with
   **5 training seeds** (0-4) each, 2,000,000 environment steps (1,000 updates), snapshots every 50 updates from
   update 350, on Kaggle CPU sessions with full-state resume (bit-identical to an uninterrupted run, tested).
Fixed settings: residual +-10, HAPPO as in v11 (entropy 0.001, 5 PPO epochs, linear lr decay, grad clip 0.5),
C1 = VAE latent observation, C3 = curriculum v2, constraint margin m = 0.08, eta = 1.0, lambda_0 = 1, cap 100,
reward (R - lambda C)/(1 + lambda). Device: CPU for every training run and every evaluation; all arms of every
comparison on the same hardware type.

## 2. Static baselines (L1, L2), tuned with the learner's own selection rule
Families and search budgets are in `v12_baselines.py` (header). B0 single-S base-stock at S0; B1 one (S, s) pair;
B2 base-stock with one level per node (serial: exhaustive 13^3 grid; networks: coordinate descent);
B3 = anchor + best constant correction per node in {-10..+10} (the learner's action set held fixed).
Selection for every family: stage 1 on SEL 280-319 (cost <= B0's cost, then lowest rec_elig), the best 5 to stage 2
on SEL2 60000-60199, choose the lowest rec_elig with cost <= B0's cost there (else lowest cost + rec_elig).
**Anchor = the B2 choice.** Baselines for the main variant are computed before this rule is frozen and shipped in
`baselines/main/`; variants with another training distribution or cost ratio (section 6) compute theirs with the same
script before their training starts. The Graves-Willems guaranteed-service model is not used: every stage has the
same holding cost and h = b, so the per-node level search on the simulated cost covers what a GSM placement adds.

## 3. Checkpoint choice for v12 (the same rule, against the anchor)
Candidates per seed: Liu's best model and every snapshot (updates 350, 400, ..., 950). Stage 1 on SEL 280-319: keep
candidates with cost <= the anchor's cost, rank by rec_elig; the best 5 (or the 5 lowest cost + rec_elig if none
qualifies) to stage 2 on SEL2 60000-60199; choose the lowest rec_elig with cost <= the anchor's cost there, else
the lowest cost + rec_elig. The selection seeds are used for nothing else.

## 4. Confirmation (primary), per pipeline
Scenarios: CONF 50000-50199 (n = 200, never used before), training mechanisms of the variant. Every chosen model and
B0-B3 evaluated once on the same scenarios. Paired per-scenario differences v12 - anchor.
- H1 cost: one-sided 95 % upper bound of the cost difference < +1 % of the anchor's cost.
- H2 res_loss: 95 % CI upper bound < 0.
- H3 rec_elig: 95 % CI upper bound < 0.
- Per seed: percentile bootstrap over scenarios (10,000 resamples, numpy default_rng(0)).
- Seed average: **two-level bootstrap** (resample training seeds, then scenarios; 10,000; default_rng(0)) (L9).
- **PASS** = H1, H2 and H3 on the seed average **and** on at least 4 of 5 seeds (a seed whose training failed counts
  as failing).

## 5. Generalisation claim (primary, across pipelines)
SUPPORTED if PASS on >= 4 of 6 pipelines including >= 1 grid and >= 1 Willems pipeline.

## 6. Variants (secondary; same code, same rule, same CONF scenarios)
- Ablation on serial_m5 (L4, L7): A raw observation, no curriculum; B C1 only; C C3 only; F no constraint
  (lambda fixed 0); E lambda fixed 1, 10, 100; PID Lagrangian (Kp 5, Ki 1, Kd 5; Stooke et al. 2020). Each 5 seeds,
  same anchor as main. Contrasts D(main) - each row on cost, res_loss, rec_elig: two-level bootstrap with each row's
  seeds resampled independently, Holm over all contrasts. If A is not worse than D, the contribution is stated as the
  recovery-aligned constraint and C1/C3 become "components tested".
- Leave-one-mechanism-out (L6), serial_m5: train without supplier outage, and without demand spike (main already holds
  out transport delay); baselines re-tuned under the fold's mechanisms; each variant's verdict uses section 4 on
  its training mechanisms, and its held-out pool (70000-70199, only the withheld mechanism) is reported.
- Cost ratio (L8), serial_m5: b/h = 4 and 9 (critical ratio 0.8, 0.9), baselines re-tuned at that ratio, section 4.
These variants make no claim beyond what their own verdict and the Holm-adjusted contrasts show.

## 7. Secondary families (main variant), each Holm-adjusted within its own file
- Confirmation file: v12 - B0, B1, B3 on cost, res_loss, rec_elig, and v12 - anchor on recovery_c, recovery_floor,
  fill rate, bullwhip (13 tests).
- Held-out mechanism (70000-70199) and stress grid (L6, 100 scenarios each): disruption rate x2 (71000-), severity x1.5
  (72000-), x2 (73000-), compound events (every event gets a twin of another mechanism at the same onset, 74000-),
  +2 weeks on every internal link (75000-); v12 - anchor and v12 - B0 on cost, res_loss, rec_elig.
- Real-event case studies (descriptive): Red Sea 2023-24 and Ecuador 2016 schedules (triad/casestudy.py, mock LLM
  parse, deterministic) on 50 demand seeds (90000-90049) for every pipeline.

## 8. Reported without a test
VAL 320-399 (development look, no decision depends on it); anchor - B0; the smallest H1 margin that would pass
(0.5/1/2/5 %); IQM and probability of improvement over (seed, scenario) pairs (Agarwal et al. 2021); clusters 11+
weeks slower than the anchor and recovered -> censored flips; lambda at the cap and C_pol/C_base in the second half of
training (infeasible if at the cap in more than half of the second-half updates) with the training-curve figure (L7);
decision time per week; backlog-unit-weeks per disruption and fill rate inside disruption windows (L17); Favorita
res_loss without the windows around the 200-week seam (L12); policy extraction: depth-3 tree R^2 (5 leave-episodes-out
folds), share of decisions that differ from the best constant offset, |correction| in disruption vs quiet weeks (L2);
multiverse of the recovery measure, 384 specifications (band factor 1.00/1.05/1.10/1.25 x streak 2/4/6/8 x horizon
26/52/78 x floor 0/0.05/0.10/0.20 of mean demand x warm-up 100/112): share with CI entirely below 0 (L5).

Definitions kept from earlier rules: cost per week after the 100-week warm-up; res_loss and recovery_floor from
triad/resilience.py; rec_elig = mean over eligible clusters of recovery weeks (censored 52, no impact 0); bullwhip on
grid and Willems = product of the nodes' order CVs (Pipeline.metrics), reported but not read as the serial
Fransoo-Wouters measure (L22). Two-stage checkpoint selection uses 240 simulated scenarios per seed and is part of the
method and its cost (L23).

Favorita pipelines: every v12 scenario pool takes its demand series from FIT-partition series that no training seed
uses (rows from 1000 on, one fixed block per pool, triad/v12_common.py), so no evaluation series was trained on.

## 9. Integrity
TEST 10000-10099 stays closed. Every number in a verdict is recomputed from per-scenario files; a missing or incomplete
file stops the evaluation. Deviations from this rule (crashes, restarts, a seed that cannot finish) are listed in a
deviations table whatever their effect. No setting in sections 1-7 is changed after the first v12 training run starts.
