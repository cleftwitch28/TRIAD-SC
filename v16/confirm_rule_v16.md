# Rule V16: constrained HAPPO residual over B6 with the no-cut rule (written 24 December 2026, before any V16 confirmation run)

`freeze_v16.json` will hold the SHA-256 of this file, of every script and of all trained policies. `confirm16.py` stops if any of
them changed and refuses to run a second time once a result exists.

## Why a new version
In V15 the learned policy was shown to be cheaper than B6 within the recovery limit (H4) on four of six pipelines; it was not
shown on serial_m5 and willems_m5. Development runs on 24 December 2026 showed that the learned policy also cut orders during
disruptions. V16 changes one thing: in a stressed week the negative corrections are unavailable. V15 and its verdicts stay as
reported; V16 is reported beside them.

## Policies
- B2, B5, B6, world model settings, HAPPO settings, 5 training seeds, 80 updates: as in V15, unchanged.
- No-cut rule: a week is stressed if a warning is active in that week, or if the retail backlog of the week before exceeds 1.05
  times its median over the 8 weeks before that. In a stressed week every actor chooses among corrections 0 to +4 (the
  probabilities of -4 to -1 are set to zero and the rest renormalised), in training and in use. All inputs are known when ordering.
- Selection, as in V15: checkpoints 20, 30, ..., 80 and B6 on the 240 selection scenarios; feasible if mean recovery time is at
  most B6's + 0.25 weeks; the cheapest feasible candidate is kept (`results16/chosen16.json`).
- Controls: the same training without the rule (m0); B6 with one constant cut in weeks that are not stressed, size chosen by the same guard.

## Confirmation scenarios (never simulated by any version when this file is written)
- M5 pipelines: seeds 55000-55999 (n = 1000).
- Favorita pipelines: disruption and warning seeds from 55000 on, with every demand series that no scenario of any version has
  used: positions 1800-2062 of the test partition and 900-999 and 1900-1940 of the validation partition of the frozen
  permutations. Each set of series is used with several independent disruption draws: 2 on serial_fm, 4 on grid_fm, 6 on
  willems_fm. Scenarios that share a demand path form one cluster and are resampled together.

## Hypothesis and claim
Per pipeline, DRL with the rule against B6, two level bootstrap (training seeds, then clusters; 10,000 resamples).
H4: the 95% interval of the cost difference lies below 0 and the one sided 95% upper bound of the recovery time difference lies
below +0.5 weeks.
**Primary claim: H4 is shown on at least 5 of the 6 pipelines.** "All pipelines" is written only if it is shown on all 6.
Reported for every pipeline whatever the outcome: H1 to H3 against B2 per training seed, resilience loss against B6 (expected to
be somewhat higher than B6's on most pipelines), the comparison with m0 and with the constant cut.

## One run
No change of seeds, margins, settings or policies after any confirmation result is seen, and no second run.
