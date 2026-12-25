# Version 16: the learned policy may not cut orders in a stressed week

Version 15 plus one change to the HAPPO residual over B6. A week is stressed if a warning is active, or if the retail backlog of
the week before was more than 1.05 times its median over the 8 weeks before that. In such a week the corrections -4 to -1 are
unavailable, in training and in use. `confirm_rule_v16.md` is the rule; `../v15/` holds version 15, whose verdicts are unchanged.

`freeze_v16.json` holds the SHA-256 of the rule, the scripts, the six world models and all 60 trained policies. It was written on
24 December 2026 before the confirmation run and is itself fd806d21025028b131bcca31338d0e8f6a4890b55cd773000187e54edfd8c57b.
This folder was added to the repository on 25 December 2026, after the run. `confirm16.py` checks the freeze before it runs and
refuses a second run.

## Result (24 December 2026, one run)
H4 (cheaper than B6, with the bound on extra recovery time below half a week) was shown on 5 of the 6 pipelines, as the claim
requires. It was not shown on serial_m5, where the bound was +0.51 weeks. The same training without the change (`m0`) also showed
H4 on 5 of 6 on these scenarios, but failed on willems_m5 instead. All numbers are in `results16/confirm_v16.txt`.

## Files
| File | What it holds |
|---|---|
| `happo15m.py` | `happo15.py` with the change, switched on by `NOCUT=1`; with `NOCUT=0` it is the training of version 15 |
| `drl/drl_<pipeline>_s<seed>_m1.pt`, `_m0.pt` | trained policies with and without the change, checkpoints at updates 20 to 80 |
| `wm_<pipeline>.pt` | world models of the policy, refitted for this version |
| `results16/chosen16.json` | checkpoint kept by the guard for every pipeline and seed (0 means B6 was kept), and the size of the fixed cut control |
| `results16/confirm_v16.txt`, `.json` | confirmation: `m1` with the change, `m0` without it, `cut` the fixed cut in weeks that are not stressed |
| `results16/confirm_<pipeline>.npz` | values of every policy per scenario, with the cluster of each scenario |
| `results16/dev_<pipeline>.json` | development check on seeds 40000 to 40999 |
| `ev.py`, `logs/` | first development comparison on two pipelines; training logs |

## Run it again
1. Unpack `../kaggle/v14/v12_src.zip` and set `TRIAD_SRC` to the unpacked `v12_src` folder.
2. `libsim.so` is the frozen Linux build. On another machine build it with `gcc -O3 -march=native -shared -fPIC -Wl,-Bsymbolic -o libsim.so sim.c -lm`; its hash will then differ from the freeze.
3. `python jobs.py` (serial_m5, willems_m5) and `python jobs2.py` (the other four) train the policies that are missing from `drl/`.
4. `python confirm16.py select`, then `dev`. `confirm` stops because `results16/confirm_v16.json` exists.
