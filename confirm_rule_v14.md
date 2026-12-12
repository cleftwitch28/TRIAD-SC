# Rule V14: TRIAD base policy with catch-up, and DRL over it (written 12 Dec 2026, before any v14 run)

Freeze: `confirm_rule_v14.sha256` holds the sha256 of this file; `evaluate_v12.py` refuses to run if they differ. This file,
its hash and `heur_v14.json` are committed to cleftwitch28/TRIAD-SC before the first v14 notebook starts and never change.

## Disclosed history
Rules V12, V13, V13.1 failed their confirmations (V13.1: serial_m5 1/5, grid_fm 0/5, serial_fm 0/5; willems_fm and
willems_m5 still running when this file is written; grid_m5 stopped after its development NO-GO). In every finished
V13.1 confirmation H1 (cost) and H2 (resilience) held and H3 (recovery time, rec_elig) failed. All are reported as they are.
Diagnosis (choice pool 41000+ only; claude/v14-plan.md): recovery is bounded by stock moving back down the chain
(~13 weeks after a disruption ends on every policy); within +1 % cost almost no policy shortens it, except a
backlog-triggered catch-up, which buys recovery more cheaply than holding more stock.

## Policies
- Anchor B2: the tuned base-stock (unchanged).
- B5: anchor + warning-aware heuristic (heur_v13.json, unchanged).
- **B6 (primary policy)**: B5 + catch-up. While the recovery signal of the latest week (retail backlog; last echelon on
  serial chains) exceeds k x its median over the 8 weeks before, order a extra units that week at the chosen nodes.
  (a, nodes, k) per pipeline in heur_v14.json, chosen on seeds 41000-41199 by a fixed criterion (cost one-sided up95 <
  half the H1 margin, mean rec_elig < 0, then lowest rec_elig).
- DRL (secondary): HAPPO residual over B6, training as V13.1 (m = 0.05, residual -4..+4, P(no correction) 0.6),
  5 seeds, 2M steps, checkpoint choice with the V13.2 guard (B6 itself is a candidate; feasible up to half the H1
  margin above the anchor's cost; then lowest rec_elig).

## Pipelines
Go (passed H1-H3 with B6 on development seeds 40000-40199): serial_m5, grid_fm, willems_m5, willems_fm.
No-go (reported as development failures, not confirmed): serial_fm (H3 -0.23 [-0.93, +0.48]), grid_m5 (H3 -0.44 [-1.01, +0.11]).

## Confirmation scenarios (fresh, never evaluated by any version when this file is written)
M5 pipelines: seeds 53000-53999 (pool conf4, n = 1000). FM pipelines: seeds 53000-53127 (pool conf4fm, n = 128; the
FIT demand rows left).

## Hypotheses (unchanged definitions; anchored recovery band as V13)
Per go pipeline, B6 vs anchor: H1 cost one-sided 95 % upper bound < +1 % of the anchor's cost; H2 res_loss 95 % upper
bound < 0; H3 rec_elig 95 % upper bound < 0; percentile bootstrap over scenarios. Pipeline PASS = H1 and H2 and H3.
**PRIMARY (headline): at least 3 of the 4 go pipelines PASS.** Predicted probability from the development results
about 0.93 (claude/v14-plan.md); every pipeline's verdict is reported.
Secondary: the DRL over B6 by the V13.1 rule (seed-averaged and >= 4 of 5 seeds), and H4 = DRL vs B6.

## Order of runs
v14p_<pipe> (primary, no training) and v14_<pipe> (DRL) for the four go pipelines. No re-run, no change of seeds,
margins or settings after any result is seen.
