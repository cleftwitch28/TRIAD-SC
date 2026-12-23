# ASK test rule (DRAFT, not frozen) — TRIAD-GPT reasoning-step Q&A against Gemma 4 31B

Status: DRAFT. Margins in section 4 confirmed by Shyam on 23 Dec 2026 (unchanged). After the Kaggle fine-tune, this file is renamed `ASK_rule.md`, the dev choice
(section 3) is filled in, and `freeze_ask.bat` is run. Nothing in sections 2, 4 or 5 changes after any test output exists.

## 1. What is tested
The ask job: a user question about one company scenario is answered in three visible steps.
1. **PLAN** — the model picks one tool call (lookup_node, compare, best_policy, explain_alarm, cause_path, rule,
   what_if, none). TRIAD-GPT uses constrained decoding over the scenario's full candidate set (107 calls:
   every site × policy, every metric × policy pair, the what-if grid), so it cannot name a site or policy that
   does not exist.
2. **RESULTS** — code runs the call on the simulator and prints numbered lines. The model never writes them.
3. **ANSWER** — the model writes the reply from RESULTS. A reply with a number not shown in RESULTS gets one seeded
   retry (T 0.7, top-k 50, seed 1), as in v4's narrator.

Gemma 4 31B (Ollama, temperature 0, `think: false`) gets the same question, a tool description, 8 worked examples
from DEV (one per question type), and the same RESULTS from code; its call must match a candidate exactly
(after whitespace and number formatting are normalised by `ask_core.clean_plan`) or it counts as a plan miss.

## 2. Test set (frozen)
- `work/test_ask/ask_test.jsonl` — 554 questions, LF sha256 `2dcb99450426cd02c0c65c520fb95caf2956c7f39fd56989108b2297d0dd3a63`
- `work/test_ask/ask_test_records.jsonl` — 30 scenarios with every candidate call's RESULTS, LF sha256 `40f8ecf23b022f434ebf6102d834f4aba826e3c68b9d90dae156568f6595d074`
- 30 random company networks built from a city pool used by no train or dev network; question wording family 5,
  used by neither train (families 0–3) nor dev (family 4). Every gold answer was checked in code to use only
  numbers from RESULTS.
- Generator: `triad_app/ask/gen_ask.py` (split seed `test`), commit/hash recorded in the freeze file.

## 3. Choices fixed on DEV only (filled in before the freeze)
- Checkpoint: `ckpt/ask1/triadgpt_ask1_epoch<E>.pt` — the last epoch that passed the health gates of `finetune_ask.py`.
- Plan score: `sum` or `mean` log-probability — whichever has the higher DEV plan match (ties → `sum`).
- DEV results are reported in the freeze file; DEV is never used for the verdict.

## 4. Pass criteria (all three must hold) — margins to confirm
Paired by item; 95% intervals by cluster bootstrap over the 30 scenarios (10,000 resamples, seed 2026).
- **A1 Plan not worse:** lower 95% bound of (TRIAD-GPT − Gemma) exact plan match > −0.05.
- **A2 Faithful:** TRIAD-GPT final answers with no number outside RESULTS ≥ 0.98, and Wilson 95% lower bound ≥ 0.96.
- **A3 Answer not worse:** lower 95% bound of (TRIAD-GPT − Gemma) fully-correct rate > −0.05
  (fully correct = right plan, every number of the gold answer present, no unsupported number).

Reported descriptively, no verdict: key-number recall, first-try faithfulness, invalid plans, per-question-type
results, median seconds per question.

## 5. Procedure
1. `freeze_ask.bat` hashes this rule, the checkpoint, the test files and the eval code.
2. From `work/eval`, each once:
   - `python eval_ask.py --ckpt ..\ckpt\ask1\triadgpt_ask1_epoch<E>.pt --split test --score <sum|mean>`
   - `python eval_ask_ollama.py`
   - `python compare_ask.py <triadgpt preds> <gemma preds> > ..\logs\compare_ask.txt`
3. The verdict is section 4 applied to `compare_ask.txt`. A fail is reported as a fail. No re-run, no margin change,
   no new test set built to replace this one.
4. Only if all three pass does the paper's LLM section (5.3, 7.6) describe the reasoning-step model, with these numbers.
