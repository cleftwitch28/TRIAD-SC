# Rule V15: anchor tuned per node, warning and catch up rules, constrained HAPPO residual (written 22 December 2026)

`freeze_v15.json` holds the SHA-256 of this file and of every script below. `confirm15.py` stops if any of them changed and
refuses to run a second time once a result exists.

## Why a new version
While checking the manuscript on 22 December 2026 we found that the level search behind the anchor B2 of rules V12 to V14
covered only 0.80 to 1.40 times one shared level. On the Willems networks, whose nodes handle 3.6 to 22.2 units a week, that
range excludes suitable levels: a base stock policy tuned on a wider range costs about 40 to 50% less per week than the V14
anchor. V14's gains on Willems were measured against that anchor and are superseded. Two smaller faults were found at the same
time: on the serial chain the node set "retail" pointed at the supplier stage, and the code added the warning quantity to the
weekly order while the text describes a raised level. V15 replaces the anchor, both rules and the learned policy on all six
pipelines and repeats the confirmation on new scenarios. The files of V12 to V14 stay in the repository with their outcomes.

## Simulator
`sim.c` with `simlib.py`: batched copy of the package simulator. `check_int.py` compares weekly cost, backlog, features,
resilience loss and recovery time with the package on 288 episodes (largest difference below 1e-11 for cost and backlog).

## Policies (parameters in `rules_v15.json`)
- B0: one shared level, cost minimum over 5 to 150.
- B2 (anchor): one integer level per node, 0 to 14 weeks of the node's mean throughput, coordinate descent on mean cost over
  240 selection scenarios (seeds 280-319 and 60000-60199, trained mechanisms) from two starting points.
- B5: the level of the chosen nodes rises by a_w * p * u_i while a warning of confidence p is active, u_i = mean throughput / 10.
- B6 (primary policy): B5 plus a_c * u_i units at the chosen nodes in weeks whose previous retail backlog exceeds k times its
  median over the 8 weeks before.
- Choice of (a_w, nodes), then (a_c, k, nodes), on seeds 41000-41199: one sided 95% bound of the cost difference to B2 below
  half the H1 margin, mean difference in resilience loss and in recovery time below 0, then the lowest recovery time.
- DRL (secondary policy): HAPPO residual over B6 (`happo15.py`), correction -4..+4 in units of u_i, 5 training seeds, 80 updates of
  128 episodes (4.1 million weeks), constraint: recovery charge no higher than B6's on the same scenarios, B6's reward and
  charge on the same scenario subtracted as baseline. World model for the policy: `wm15.py`, normal weeks of B2, fitting seeds 0-319.
- Guard: checkpoints 20, 30, ..., 80 and B6 itself are scored on the 240 selection scenarios; feasible if mean recovery time is
  at most B6's + 0.25 weeks; the cheapest feasible candidate is kept.

## Development check (seeds 40000-40999 on M5, 40000-40199 on Favorita), B6 against B2
All six pipelines pass H1 to H3 and go to confirmation.

## Confirmation scenarios (never simulated by any version when this file is written)
M5 pipelines: seeds 54000-54999 (n = 1000). Favorita pipelines: seeds 54000-54499 (n = 500), series 300 to 1799 of the test
partition of the frozen permutation, never assigned to a scenario before.

## Hypotheses
Per pipeline, B6 against B2, paired bootstrap over scenarios (10,000 resamples):
H1 one sided 95% upper bound of the cost difference below +1% of B2's cost; H2 the 95% interval of the resilience loss
difference below 0; H3 the same for recovery time (band: 1.05 times the anchor's median backlog of the 12 weeks before onset,
4 weeks in band, 52 week horizon). A pipeline passes if H1, H2 and H3 hold.
**Primary claim: at least 5 of the 6 pipelines pass.** Every verdict is reported.
Secondary, DRL: H1 to H3 against B2 with a two level bootstrap (training seeds, then scenarios) and at least 4 of 5 seeds
passing on their own; H4 against B6: the 95% interval of the cost difference below 0 and the one sided 95% upper bound of the
recovery time difference below +0.5 weeks.

## After the confirmation (descriptive)
Withheld transport delays (seeds 76000-76199), five stress conditions (77000, 78000, 79000, 80000, 81000; n = 100 on M5, 40 on
Favorita), two historical replays (90000-90049). No change of seeds, margins or settings after any result is seen.
