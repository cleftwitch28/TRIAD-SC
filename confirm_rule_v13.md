# Rule V13: pre-specified confirmation plan for version 13 (written 10 Dec 2026, before any v13 training)

Freeze: `confirm_rule_v13.sha256` holds the sha256 of this file; `evaluate_v12.py` refuses to run a v13 evaluation if
they differ. Public timestamp: this file and its hash are committed to the public GitHub repository
cleftwitch28/TRIAD-SC **before** the first v13 training notebook starts. This file never changes afterwards.

## 0. Why there is a rule V13 (disclosure)
Rule V12 (confirm_rule_v12.md, frozen 8 Dec) was applied as written and v12 FAILED it on serial_m5 and grid_fm
(0/5 seeds each). Two development fixes (9 Dec, development seeds only) also failed: the residual collapsed onto its
base policy, and neither the residual nor a VAE-alarm rule shortened recovery against the tuned anchor
(claude/v12-diagnosis.md). The V12 failures are reported in full, unchanged, next to any V13 result.
V13 is a new version with one new capability and one corrected measurement, both stated here before training:
1. **Advance warning** (section 2). The tuned anchor, like any static policy, cannot use it.
2. **H3 band anchored to the anchor** (section 5). Development analysis (10 Dec) showed that rec_elig measures recovery
   against the policy's OWN pre-onset backlog, so a policy that stocks up before an onset narrows its own band and is
   scored as recovering later for acting early. V13's H3 takes the band from the anchor's pre-onset backlog on the
   same seed and schedule; everything else in the definition is unchanged. The old definition is reported as well.

## 1. What v13 is
v13 = v12's learner (HAPPO residual over the tuned anchor B2, recovery-cost automaton, critic sees its 6 numbers,
learned Lagrange multiplier, two-stage checkpoint choice, curriculum v2, VAE latent observation), on all six pipelines,
5 training seeds (0-4), 2,000,000 steps, snapshots every 50 updates from update 350, CPU, full-state resume, with:
- every agent observes two more numbers: the confidence of the strongest active warning and the age of the newest
  active warning / 12 (both 0 when no warning is active);
- base policy = anchor + the pipeline's warning-aware heuristic B5 (section 3); the residual corrects that;
- residual -4..+4, starting at P(no correction) = 0.6; recovery-constraint margin m = 0 (no slower than the anchor);
  eta 1.0, lambda_0 1, cap 100; reward (R - lambda C)/(1 + lambda).

## 2. Warning model (main setting, fixed)
For each disruption event of the schedule, with probability **recall = 0.7** a warning is issued **2-8 weeks**
(uniform integer) before the onset, with stated confidence U(0.55, 0.95). **False alarms**: Poisson, **1 per 52 weeks**,
at uniform weeks, confidence U(0.30, 0.75). A warning stays active for 12 weeks. Warnings are a deterministic
function of (seed, schedule) (envs/triad_env_v12.py `_gen_warnings`), so every policy sees the same warnings.
These settings stand for TRIAD's LLM signal layer; its measured accuracy is not yet available, so section 7 reports
the result at other recall / false-alarm levels.

## 3. Baselines
B0-B3 and the anchor B2 exactly as rule V12 section 2 (`baselines/main/`, unchanged). New:
**B5 = anchor + warning-aware heuristic**: while a warning with confidence p is active, the nodes in `nodes` order
a x p extra units per week (raise the order-up-to level ahead of an announced disruption; Atasoy, Gullu & Tan 2012;
Snyder). (a, nodes) per pipeline in `heur_v13.json`, chosen on seeds 41000-41199 (never used for anything else) with
a criterion fixed beforehand: cost one-sided 95 % upper bound < half the H1 margin, rec_elig (section 5) mean < 0,
then lowest res_loss; grid a in {2, 4, 6, 8, 12}, nodes in {retail, all}.

## 4. Checkpoint choice
Rule V12 section 3, unchanged (SEL 280-319, SEL2 60000-60199, comparator = the anchor), with rec_elig as in section 5.

## 5. Confirmation (primary), per pipeline
Scenarios: **51000-51199** (n = 200; never evaluated before by any version), training mechanisms. Every chosen model,
B0-B3 and B5 evaluated once on the same scenarios. Paired per-scenario differences v13 - anchor (B2).
- H1 cost: one-sided 95 % upper bound < +1 % of the anchor's cost.
- H2 res_loss: 95 % CI upper bound < 0.
- H3 rec_elig: 95 % CI upper bound < 0, where rec_elig = triad/resilience.py `rec_elig_anchored` (core.recovery_weeks
  clusters, eligibility, 5 % tolerance, 4-week sustain, 52-week horizon, no impact 0, censored 52; band base = median
  of the ANCHOR's recovery signal over the 12 weeks before the onset, same seed and schedule).
- Per seed: percentile bootstrap over scenarios (10,000, default_rng(0)); seed average: two-level bootstrap (10,000).
- **PASS** = H1, H2, H3 on the seed average **and** on at least 4 of 5 seeds.
- **H4 (the DRL's own contribution)**, reported with its own verdict: seed-averaged v13 - B5, cost one-sided 95 % upper
  bound < +1 % of the anchor's cost AND (res_loss or rec_elig 95 % CI upper bound < 0). A V13 PASS with H4 NOT SHOWN
  is reported as "the warning-informed system beats the tuned anchor; the DRL adds nothing beyond the heuristic".

## 6. Generalisation (primary)
SUPPORTED if PASS on >= 4 of 6 pipelines including >= 1 grid and >= 1 Willems pipeline.

## 7. Secondary and descriptive (each Holm-adjusted within its file where tested)
- Confirmation file: v13 - B0, B1, B3, B5 on cost, res_loss, rec_elig; v13 - anchor on recovery_c, recovery_floor, fill
  rate, bullwhip. rec_elig with the old (own-baseline) band reported for every policy.
- Warning-quality sensitivity (descriptive, file warnsens_v13.txt): the chosen v13 models minus the anchor and minus B0
  on the confirmation scenarios with recall 0.5 / 0.9, 0 / 2 false alarms per 52 weeks, and no warnings at all.
- Held-out mechanism, stress grid, case studies, VAL, multiverse, policy extraction: as rule V12 sections 7-8.

## 8. Development history (disclosed)
Development (no decisions on confirmation seeds): dev seeds 40000-40199 for go/no-go runs (`v13dev_*` notebooks,
1.2M steps); heuristic choice on 41000-41199. Only after a development go-ahead do the `v13_*` confirmation notebooks
run. TEST 10000-10099 stays closed. Deviations (crashes, restarts, seeds that cannot finish) are listed whatever their
effect. No setting in sections 1-5 changes after the first v13 confirmation notebook starts.
