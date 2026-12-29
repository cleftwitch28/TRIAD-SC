# Component ablation of the learned policy (written 28 Dec 2026, before any run)
One element of the v15 training is changed at a time; everything else (HAPPO settings, five seeds, fitting scenarios, 80 updates,
checkpoints, guard on the 240 selection scenarios) stays as in v15.
- raw: the 33 world model numbers of each node are replaced by its scaled 12 week window itself (132 numbers).
- nolim: no recovery limit in training (lambda fixed at 0). The guard at selection is kept, as in v15.
Scored on the v15 confirmation scenarios (already used, so descriptive; no claim is tested on them). All six pipelines are reported
whatever the outcome. Also: B6 without warnings, without catch up, with one shared level (rule parameters otherwise unchanged).
Order of jobs: Favorita pipelines first, then M5.
