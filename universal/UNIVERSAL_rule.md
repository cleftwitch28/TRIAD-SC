# Universal DRL test rule (frozen 23 Dec 2026, before the pretraining run)

Decided by Shyam on 23 Dec 2026: the paper's rule (H1 and H2 against B2), B6 reported without a verdict.

## 1. What is tested
The universal role-shared HAPPO residual over B6, pretrained once (`triad_app/drl/universal/pretrain.py`,
300 generated networks, validation choice as in its MODEL_CARD), deployed on company networks it has never seen with
the app's own steps: prepare (B2 tuned per node, B5/B6 rule chosen), then zero-shot universal policy plus the guard
(seeds 42000-42011; feasible if cost <= B2 + 0.5% and recovery <= B6; lowest recovery wins; otherwise B6 stays).
The policy the guard deploys is what is tested.

## 2. Test set
- 30 networks from `generator.random_company` with generator seeds 90000-90029 (pretraining used 10000-10299).
- 20 test seeds 46000-46019, 300 weeks each, disruptions and warnings as in the paper.
- Code: `triad_app/drl/universal/test_universal.py` (sha256 recorded in the run output and in section 5).

## 3. Pass criteria (both must hold)
Per network, mean weekly cost and mean recovery weeks (paper Eq. 6, anchored on B2) over the 20 seeds.
Cluster bootstrap over networks, 10,000 resamples, seed 2026.
- **H1 Cost:** one-sided 95% upper bound of the mean cost difference (deployed - B2) < +1% of B2.
- **H2 Recovery:** 95% interval of the mean recovery difference (deployed - B2), in weeks, entirely below zero.
Reported without a verdict: difference to B6 (cost %, recovery weeks, with intervals), share of networks on which the
DRL was deployed, zero-shot results before the guard, minutes from raw network to deployed policy.

## 4. Procedure
Runs once, in the Kaggle notebook right after pretraining, on the chosen `actors_best.pt`. A fail is reported as a
fail: no re-run, no change of margins, networks or seeds. Only if H1 and H2 both hold does the paper describe the
universal model as a result; otherwise it is reported as tested and not supported.

## 5. Frozen files
- test_universal.py sha256: 31730f7e429860912d6658bb3b92ce4af3bae0e6afde0ab6f28b967bb73ab760
