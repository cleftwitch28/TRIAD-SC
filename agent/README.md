# Test of the assistant: TRIAD-GPT against Gemma 4 31B

One frozen test on 700 messages about 25 companies. `triadgpt_v4/AGENT_rule.md` is the rule. `triadgpt_v4/AGENT_freeze.sha256.txt` holds the
SHA-256 of the rule, the model, the messages and the code, written on 25 December 2026 at 18:03 IST, before the run. The run ended on
26 December 2026 at 05:07 IST. This folder was added to the repository afterwards.

## Result: three of four criteria met, so the test as a whole was not passed
| | TRIAD-GPT | Gemma 4 | Difference in points [95% interval] | Criterion |
|---|---|---|---|---|
| Plan correct | 87.7% | 91.3% | -3.6 [-6.0, -1.1] | lower bound above -5: **not met** |
| Plan and numbers correct | 87.7% | 85.9% | +1.9 [-1.0, +4.9] | lower bound above -5: met |
| All needed numbers, none from outside | 100.0% | 92.6% | +7.4 [+5.4, +10.1] | at least 97%: met |
| Chat ended exactly when it should be | 99.9% | 100.0% | -0.1 [-0.4, 0.0] | at least 98%: met |

Median time per message on the same laptop: 0.87 s and 56.7 s. All 52 failures of Gemma on numbers left a number out; none stated a false one.

## Files
- `triadgpt_v4/work/test_agent/agent_test.jsonl`: the messages with the expected plan, the results and the checked reply
- `triadgpt_v4/work/logs/`: outputs of TRIAD-GPT, Gemma 4 and the code planner (`rules`) for every message, and `compare_agent.txt`
- `triadgpt_v4/work/eval/`, `work/sft/`, `triad_app/agent/`: the frozen code. The checkpoint (1.4 GB, sha256 dcde58f7...10d2) is not in the repository.
- `after_the_test/`: `combine.py`, added to the application after the test. Code fills in the place, the site and the size that a message
  names. It was developed on the DEV messages and on these 700 messages, so no result on them counts as a test of it.

`python compare_agent.py` in `work/eval` recomputes the table from the two `_preds.jsonl` files.
