$ErrorActionPreference = "Stop"
$py = "C:\Users\marce\projects\explorations\whistle-ptbr\.venv\Scripts\python.exe"
$env:PYTHONPATH = "C:\Users\marce\projects\explorations\whistle-ptbr\src"
$env:CACTUS_TELEMETRY = "0"
$runDir = "C:\Users\marce\projects\explorations\whistle-ptbr\runs\v10_clean_ctc_muon"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null

# Phase 1C Step 2: 1 full clean epoch (8,415 steps) on denoised+repaired train_v5_clean.jsonl
# Starts from v9_wer_grpo best_wer_ema.pt + warm-starts ctc_head from converged v8_ctc_muon!
& $py -u "C:\Users\marce\projects\explorations\whistle-ptbr\src\whistle_ptbr\train_ctc_muon.py" `
  --tag v10_clean_ctc_muon `
  --resume-full "C:\Users\marce\projects\explorations\whistle-ptbr\runs\v9_wer_grpo\best_wer_ema.pt" `
  --init-ctc-head-from "C:\Users\marce\projects\explorations\whistle-ptbr\runs\v8_ctc_muon\resume_state.pt" `
  --train "C:\Users\marce\projects\explorations\whistle-ptbr\data\train_v5_clean.jsonl" `
  --val "C:\Users\marce\projects\explorations\whistle-ptbr\data\val.jsonl" `
  --max-steps 8415 `
  --batch-size 8 `
  --grad-accum 4 `
  --lr-muon 6e-4 `
  --lr-adamw 2e-5 `
  --lr-ctc-head 1e-3 `
  --ctc-weight 0.08 `
  --ctc-head-warmup 100 `
  --ctc-ramp-steps 300 `
  --ema-decay 0.9985 `
  --eval-every 840 `
  --save-every 200 `
  --seed 4049 `
  --workers 4 `
  --auto-resume `
  --out-cact "C:\Users\marce\projects\explorations\whistle-ptbr\exports\whistle-ptbr-v10-clean.cact" 2>&1 | Tee-Object -FilePath "$runDir\train.log" -Append
exit $LASTEXITCODE
