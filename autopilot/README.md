# v12 Kaggle autopilot

Runs every 30 minutes on GitHub (laptop can be off). Each run:
1. continues every v12 notebook whose 11-hour session ended without "evaluation complete" (next session on the partner
   kernel `<slug>-b`, the finished session's output attached, so the run resumes from its saved state);
2. re-runs a session that ended in error from the last good output (at most 2 times, then marks it "needs Shyam");
3. fills free Kaggle slots (5) from the queue in config.json: wave 1 first, then the ablation, then wave 3;
4. pushes the summary notebook once everything is done.
What happened: autopilot/log.md (newest first). Per-notebook state: autopilot/state.json.

Setup (once): repository Settings -> Secrets and variables -> Actions -> New repository secret:
KAGGLE_USERNAME = shyamgoparaju, KAGGLE_KEY = the "key" from the kaggle.json you download at
kaggle.com -> Settings -> API -> Create New Token. (Newer Kaggle tokens: put it in KAGGLE_API_TOKEN instead.)
First run: Actions -> v12 Kaggle autopilot -> Run workflow (dry run ticked) and read log.md before it goes live.
Stop it: Actions -> v12 Kaggle autopilot -> ... -> Disable workflow.
