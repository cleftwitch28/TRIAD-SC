# v14x: descriptive extension of rule V14 (written 14 Dec 2026, before any v14x run)

What it is: an evaluation-only re-run of the trained v14 models (attached outputs of `v14_<pipe>`) and the rules B0, B2,
B5 and B6 on scenario pools that rule V14 does not use for its verdict:
- `heldout` (seeds 70000-70199): transport delay, a mechanism never used in training or in any choice;
- stress pools `rate2`, `sev15`, `sev2`, `compound`, `lead2` (71000-75099);
- case-study replays `case_redsea`, `case_earthquake` (90000-90049).

What it is not: it changes nothing in rule V14 (confirm_rule_v14.md, its sha256, heur_v14.json, the conf4/conf4fm
verdicts) and makes no new confirmatory claim. Every number from v14x is reported as descriptive, with its Holm-adjusted
interval, whatever it shows. No model is retrained, no checkpoint is re-chosen (the restored selection file is used), no
seed, pool or setting is changed after any v14x result is seen, and v14x is run once per go pipeline.

Code changes against kaggle/v14 (only these): v12_driver.py adds notebooks `v14x_<pipe>` (variant v14, pools conf4 /
conf4fm, parts select,heldout,stress,cases, evaluation only); evaluate_v12.py family() also evaluates B5 and B6 and adds
the tests B6 - B2 and v12 - B6; load_arrays() reads the run's confirmation pool (the fix of PR #24, unused here).
