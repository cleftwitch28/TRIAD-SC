# Rule V15: results

The confirmation run was made once, on 22 December 2026 at 11:31 UTC (17:01 IST), by `python confirm15.py confirm`. Before it
started, `confirm15.py` checked the SHA-256 of every file listed in `../freeze_v15.json`; the rule hash is printed in the first
line of `confirm_v15.txt` (aab483f8...). Nothing in the rule, the scripts, the seeds or the margins changed after the freeze.

Outcome of the primary test: B6 passed H1 to H3 against B2 on all six pipelines (five were needed).

| File | What it holds |
|---|---|
| `chosen.json` | Checkpoint kept by the guard for each pipeline and training seed (`it` 0 means the guard kept B6), with the selection table |
| `confirm_v15.txt`, `confirm_v15.json` | Confirmation verdicts: means of every policy, B6 minus B2 (H1 to H3), learned policy against B2 and B6 (H4) |
| `confirm_<pipeline>.npz` | Per scenario values of every policy on the confirmation scenarios (cost, resilience loss, recovery, fill rate, clusters) |
| `extra_v15.txt`, `extra_v15.json` | Descriptive runs: withheld transport delays, five stress conditions, Red Sea and earthquake replays |
| `clusters_v15.json` | Every eligible disruption of the confirmation scenarios with its kind, span, severity and recovery under each policy (`../analysis/errors15.py`) |
| `wm_ablation_serial_m5.json` | Ablation of the detection world model on serial_m5, validation seeds 320 to 399, five training seeds (`../analysis/wm_ablation.py`) |
| `timing.json` | Training time of the 30 residual policies and decision time per week (`../analysis/timing15.py`) |
| `select.log`, `confirm.log`, `extra.log`, `errors.log` | Console output of the runs |

Other folders: `../drl/` holds the 30 trained residual policies (checkpoints at updates 20 to 80 and the training history),
`../wm_<pipeline>.pt` the six world models of the policy, `../logs/` the training logs.

To rerun the analysis scripts, set `TRIAD_SRC` as in `../README.md` and run them from the `v15` folder, for example
`python analysis/errors15.py`. `confirm15.py confirm` refuses to run again because `confirm_v15.json` exists.
