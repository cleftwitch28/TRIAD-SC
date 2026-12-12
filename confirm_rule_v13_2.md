# Rule V13.2: amendment of rule V13.1 for grid_m5 (written 12 Dec 2026, before any v13.2 run)

Freeze: `confirm_rule_v13_2.sha256` holds the sha256 of this file; `evaluate_v12.py` refuses to run a v13.2 evaluation if
they differ. This file and its hash are committed to the public repository cleftwitch28/TRIAD-SC before the first v13.2
notebook starts, and never change afterwards.

## Scope
Pipeline **grid_m5** only. Rule V13.1 (confirm_rule_v13_1.md, sha256
ac9ebe72a975cd73046693ee2c23299ce0e9c85c83a56d704b4cf516f7286042) and its results on every other pipeline stand as they
are; the v13.1 grid_m5 confirmation (`v131_grid_m5`, seeds 51000-51199) is stopped at Shyam's request after the
development NO-GO below, in its second training session, before it evaluates any scenario; it is reported as stopped.

## The amendment (two changes; everything else as rule V13.1, word for word)
1. **Checkpoint choice** (rule V13 section 4). The warning-aware heuristic B5 itself (zero residual) is a candidate for
   every seed, and a candidate is feasible if its cost on the selection pool is at most the anchor's cost **plus half the
   H1 margin** (0.5 % of the anchor's cost), instead of at most the anchor's cost. Among feasible candidates the lowest
   rec_elig is chosen, as before; stage 1 (seeds 280-319) and stage 2 (seeds 60000-60199) are unchanged.
   (Safe policy improvement with the heuristic as the baseline policy: Laroche, Trichelair & Tachet des Combes,
   ICML 2019.)
2. **Number of confirmation scenarios**: 1000, seeds **52000-52999** (pool `conf3`), instead of 200 (51000-51199).

Training is unchanged (variant `v132` uses the v13.1 settings and tag `_v131`; m = 0.05). H1-H4, PASS = seed average
and >= 4 of 5 seeds, and all margins are unchanged.

## Why (disclosed)
Development go/no-go `v131dev_grid_m5` (dev seeds 40000-40199, not a confirmation): 0/5 seeds; seed-averaged H1 cost
-0.78 (passes), H2 res_loss -0.42 [-1.21, +0.33], H3 rec_elig +0.12 [-0.46, +0.68]. The selection table showed that the
"at or below the anchor's cost" filter removed the most resilient checkpoints (the B5-like start, cost +0.22 and
rec_elig 19.57 on the selection pool, and seed 4's late checkpoints, cost +0.69 to +1.31, rec_elig 19.11-19.25) although
H1 allows +1 %. The recovery effect on grid_m5 is small: B5 alone, rec_elig -0.37 [-0.92, +0.18] at n = 200 and
-0.27 [-0.51, -0.02] at n = 1000 (dev seeds 40000-40999), so 200 confirmation scenarios cannot detect it.

## Development protocol
Go/no-go `v132dev_grid_m5`: re-select among `v131dev_grid_m5`'s trained models under change 1 and evaluate on
dev seeds 40000-40999 (pool `dev1000`, contains the dev pool). Confirmation `v132_grid_m5` (fresh training,
seeds 52000-52999) runs only after Shyam's go-ahead. No scenario 52000-52999 has been evaluated by any version when this
file is written. All v13, v13.1 and v13.2 development results are reported next to the v13.2 result.
