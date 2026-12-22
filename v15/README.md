# Version 15: anchor tuned per node, warning and catch up rules, constrained HAPPO residual

`confirm_rule_v15.md` is the rule. `freeze_v15.json` holds the SHA-256 of the rule and of every script; `confirm15.py` checks
it before it runs and refuses a second run.

1. Unpack `kaggle/v14/v12_src.zip` and set `TRIAD_SRC` to the unpacked `v12_src` folder.
2. `gcc -O3 -march=native -shared -fPIC -Wl,-Bsymbolic -o libsim.so sim.c -lm`
3. `python check_int.py` and `python check_policy.py`: batched simulator against the package simulator.
4. `python rules.py`: B0, B2, B5 and B6 of every pipeline -> `rules_v15.json`; `python eval15.py dev`: development check.
5. `python wm15.py <pipeline>`: world model for the policy; `python train_all.py`: 30 residual policies (start it twice to use two cores).
6. `python confirm15.py select`, then `confirm` (once), then `extra`.
