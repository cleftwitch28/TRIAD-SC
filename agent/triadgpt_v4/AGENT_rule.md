# AGENT test rule: TRIAD-GPT as an agent against Gemma 4 31B

Status: final, 25 December 2026. The margins were confirmed by Shyam on that day, before any model had been scored on the test set. `freeze_agent.py` records the hashes of this file, the model, the test set and the code before the test; nothing changes after that. This test takes the place of `ASK_rule_DRAFT_confirmed.md`, whose test was never run.

## 1. What is tested
One user message in one chat situation. The model sees the sites, places and policies of a company, the current event, a change that may be waiting for approval, the previous plan, and the message.
1. **PLAN**: the model writes one call, or two joined by "; ", from the tools of `triad_app/agent/tools.py`. The test messages use 36 of them. The two live news tools (`news`, `run_news`) were added later and no test message asks for them; the phase 2 model decodes with them in its list, as in the app, and Gemma is not told of them, so they can only cost TRIAD-GPT. TRIAD-GPT decodes under the grammar, so its calls always exist. Gemma gets the grammar in words and one worked example per kind of message from DEV; an invalid call counts as a miss.
2. **REPLY**: the model writes the reply from the gold RESULTS, which code computed on the simulator. Both models get the same RESULTS, so the reply is scored apart from the plan. Gemma sees one worked example per kind of message here too; the lists of sites, places and policies are left out of its reply prompt, because RESULTS already names what a reply needs. The few test messages without RESULTS are counted as right for Gemma.

Gemma 4 31B runs in Ollama at temperature 0 with a window of 24,576 tokens. The script stops if a prompt does not fit.

The test covers the models alone. In the app a code check stands behind the model (a thank-you is recognised in code first, and an unfaithful reply is replaced); none of that is active here.

## 2. Test set
- `work/test_agent/agent_test.jsonl`: 700 messages on 25 companies, sha256 `04778594cc74b9e575277ba50bb9e5daa8fd781a05638dd4378bfbce2d871163`.
- Company networks from a city pool that train and dev never use, and wordings (family 5 and the eighth wording of each project question) that train and dev never use. A script checked that no test wording occurs in the training wordings.
- Each changed policy in the test was scored on 32 scenarios of 300 weeks.
- Two informal exams, 186 free-form messages in all (97 and 89), are scored for the app and reported without a verdict.
- Limits to state in the paper: the messages come from templates written by the same authors as the training data, not from independent users. One gold plan is accepted per message.

## 3. Fixed on DEV (filled in before the freeze)
- Phase 1 gave `triadgpt_agent1_epoch2.pt`. Its DEV scores led to two changes: the decoder now offers the second call as ";" (before, no plan of two calls could be chosen), and phase 2 trains on 6 to 40 scenarios behind a check, on live news and on the weaker kinds of message.
- Phase 2 gave `triadgpt_agent2_epoch2.pt`. The selection rule, fixed before phase 2 was trained, was: use it if its DEV plan match and reply check are at most one point below phase 1's. Both are higher, so it is used.
- Checkpoint sha256: `dcde58f765908d4d0b0a74d1e26f962e897ed92b68b901220d5c407df69210d2` (`kaggle_results/agent2_out/triadgpt_agent2_epoch2.pt`).

| DEV, 816 messages | Phase 1 | Phase 2 (used) |
|---|---|---|
| Plan match | 0.901 | 0.915 |
| Right plan and right numbers | 0.815 | 0.914 |
| Reply numbers right | 0.914 | 0.999 |
| Ending right | 1.000 | 1.000 |

- Live news, 240 separate DEV messages: plan match 0.892, reply check 0.988. Requests to run a real story were planned right in 0.690 of 84 cases; in the app a code check covers them.
- Free-form exam, plans: exam 1 0.907 (phase 1 0.897), exam 2 0.888 (phase 1 0.921). Phase 2 is lower on exam 2.
- Changed before the freeze, with no test message scored: Gemma's window was raised from 16,384 to 24,576 tokens and its reply examples were shortened, because the earlier reply prompt was estimated at 21,500 tokens and would have been cut. All plans are asked first, then all replies.

## 4. Pass criteria, all four must hold (margins confirmed 25 December 2026)
Differences are paired by message; 95% intervals from a cluster bootstrap over companies (10,000 resamples, seed 2026).
- **G1 Plan not worse:** lower bound of TRIAD-GPT minus Gemma, exact plan match, above -0.05.
- **G2 Correct not worse:** lower bound of the same difference, right plan and right numbers, above -0.05.
- **G3 Numbers:** TRIAD-GPT replies with every needed number and none outside RESULTS at least 0.97, Wilson lower bound at least 0.95.
- **G4 Ending:** TRIAD-GPT closes the chat exactly when it should in at least 0.98 of messages, Wilson lower bound at least 0.96.

Reported without a verdict: results per kind of message, the app's stricter reply check, the CPU planner's plan match, median seconds.

## 5. Procedure (from `work/eval`, each step once; `run_agent_test.bat` does all of it)
1. `python freeze_agent.py <checkpoint>`
2. `python eval_agent.py --ckpt <checkpoint> --split test` (with `--news` for the phase 2 model)
3. `python eval_agent.py --rules --split test`
4. `python eval_agent_ollama.py --split test`
5. `python compare_agent.py ../logs/agent_test_<checkpoint name>_preds.jsonl ../logs/agent_test_gemma4_31b_preds.jsonl > ../logs/compare_agent.txt`

A run that stops before its result file exists is started again: TRIAD-GPT and the CPU planner from the beginning, Gemma from its last saved message. Such a restart is reported.

The verdict is section 4 applied to `compare_agent.txt`. It is reported as it comes out. No second run, no changed margin, no replacement test set. The paper's section on the language layer describes the agent with these numbers.
