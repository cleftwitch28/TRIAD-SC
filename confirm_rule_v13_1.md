# Rule V13.1: amendment of rule V13 (written 10 Dec 2026, before any v13 or v13.1 confirmation run)

Freeze: `confirm_rule_v13_1.sha256` holds the sha256 of this file; `evaluate_v12.py` refuses to run a v13.1 evaluation if
they differ. This file and its hash are committed to the public repository cleftwitch28/TRIAD-SC before the first v13.1
training notebook starts, and never change afterwards.

## The amendment (one setting)
Rule V13 (confirm_rule_v13.md, sha256 2ab2c72241fbd01426ce7a95b617953908ec85a1ebf39344d8fbb432895fd311) applies in full,
word for word, with ONE change to its section 1:

> recovery-constraint margin **m = 0.05** (the policy's out-of-band recovery weeks must be at most 95 % of the anchor's on
> the same scenario), instead of m = 0.

Everything else is unchanged: the warning model (section 2), baselines B0-B3 and B5 with `heur_v13.json` (section 3),
checkpoint choice (section 4), the confirmation scenarios 51000-51199, H1-H3 with the anchored H3 band, PASS = seed
average and >= 4 of 5 seeds, H4 (section 5), generalisation (section 6), secondary and descriptive analyses (section 7),
and the development protocol (section 8). The variant is `v131` (tag `_v131`), notebooks `v131dev_*` (development seeds
40000-40199) and `v131_*` (confirmation).

## Why (disclosed)
The only v13 result so far is the development go/no-go `v13dev_serial_m5` (dev seeds 40000-40199, not a confirmation):
3/5 seeds passed H1-H3; seed-averaged H2 res_loss -0.40 [-0.91, +0.21]; H4 not shown (v13 - B5: cost -0.38, res_loss
+0.70). The recovery constraint was never active (C_pol/C_base 0.976-0.986 against a limit of 1.00; lambda never at its
cap), so nothing in the objective protected resilience when the policy moved away from the heuristic to save cost
(seeds 0 and 2). m = 0.05 keeps the constraint active above the ~2 % the policies already reach. No confirmation scenario
(51000-51199) has been evaluated by v13 or v13.1 when this amendment is written. The v13 development result is reported
next to any v13.1 result.
