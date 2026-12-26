@echo off
rem run_agent_test.bat - the one-time test of TRIAD-GPT as an agent against Gemma 4 31B (AGENT_rule.md).
rem Double-click it with the laptop on charge. Close the app and games first. It can be started again if it stops.
setlocal
cd /d "%~dp0work\eval"
title TRIAD-GPT agent test
call conda activate triadgpt 2>nul
set "CK=..\..\..\kaggle_results\agent2_out\triadgpt_agent2_epoch2.pt"
set "L=..\logs"
set "TRIAD_APP_ROOT=%~dp0..\triad_app"
set "PYTHONPATH=%~dp0..\triad_app"
if not exist "%CK%" (echo STOP: the model is not in kaggle_results\agent2_out yet. & goto end)
python -c "import torch,sys; print('GPU:', torch.cuda.get_device_name(0)) if torch.cuda.is_available() else sys.exit('STOP: this Python has no GPU torch. Open the Anaconda Prompt, type: conda activate triadgpt, and start this file from there.')" || goto end
python -c "import tiktoken, numpy" 2>nul || (echo Installing the missing Python package, needs internet once & python -m pip install tiktoken numpy)
python -c "import tiktoken, numpy" || (echo STOP: the package tiktoken could not be installed. & goto end)
if exist "..\..\AGENT_freeze.sha256.txt" goto frozen

echo.
echo [1/6] Checking the model file
python -c "import hashlib,sys; h=hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest(); print(h); sys.exit(0 if h=='dcde58f765908d4d0b0a74d1e26f962e897ed92b68b901220d5c407df69210d2' else 'STOP: the model file is not complete. Download it again.')" "%CK%" || goto end
echo.
echo [2/6] Trial on 4 practice messages, both models
python eval_agent.py --ckpt "%CK%" --news --n 4 --tag _trial || goto end
python eval_agent_ollama.py --split dev --n 4 || goto end
echo.
echo [3/6] Freezing the rule, the model, the test set and the code
python freeze_agent.py "%CK%" || goto end

:frozen
echo.
echo Checking the freeze
python freeze_agent.py "%CK%" || goto end
echo.
echo [4/6] TRIAD-GPT and the CPU planner, 700 messages (about a quarter of an hour)
if not exist "%L%\agent_test_triadgpt_agent2_epoch2.json" (python eval_agent.py --ckpt "%CK%" --split test --news || goto end)
if not exist "%L%\agent_test_rules.json" (python eval_agent.py --rules --split test || goto end)
if not exist "%L%\exam_agent2.txt" python eval_exam.py "%CK%" news exams.jsonl > "%L%\exam_agent2.txt"
echo.
echo [5/6] Gemma 4 31B, 700 messages. This is the long part, the time left is shown.
if not exist "%L%\agent_test_gemma4_31b.json" (python eval_agent_ollama.py --split test || goto end)
echo.
echo [6/6] Verdict
python compare_agent.py "%L%\agent_test_triadgpt_agent2_epoch2_preds.jsonl" "%L%\agent_test_gemma4_31b_preds.jsonl" > "%L%\compare_agent.txt"
type "%L%\compare_agent.txt"
python freeze_agent.py "%CK%"
echo.
echo DONE. Tell Claude: test done.
:end
echo.
pause
