# Power-loss-safe launcher for Phase 1C Step 3: Clean-Corpus Dr.GRPO WER-RL (v11_clean_grpo)
# Starts from v10_clean_ctc_muon (16.26% FLEURS, 20.67% CV17, 21.37% 4-bench mean) on denoised train_v5_clean.jsonl.
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PSScriptRoot\src"
$env:CACTUS_TELEMETRY = "0"
$py = "$PSScriptRoot\.venv\Scripts\python.exe"
$runDir = "$PSScriptRoot\runs\v11_clean_grpo"
New-Item -ItemType Directory -Force -Path $runDir | Out-Null

& $py -u -m whistle_ptbr.train_wer_grpo `
  --tag v11_clean_grpo `
  --resume-full "$PSScriptRoot\runs\v10_clean_ctc_muon\best_loss_ema.pt" `
  --train "$PSScriptRoot\data\train_v5_clean.jsonl" `
  --val "$PSScriptRoot\data\val.jsonl" `
  --max-steps 500 `
  --clips-per-step 4 `
  --group-size 7 `
  --temperature 0.80 `
  --top-p 0.95 `
  --kl-beta 0.04 `
  --sft-weight 0.20 `
  --lr-muon 4e-5 `
  --lr-adamw 5e-6 `
  --ema-decay 0.992 `
  --eval-every 100 `
  --save-every 40 `
  --val-clips 128 `
  --max-clip-sec 10.5 `
  --augment-mode parakeet_cool `
  --auto-resume `
  --seed 5051 `
  --out-cact "$PSScriptRoot\exports\whistle-ptbr-v11-clean-grpo.cact" 2>&1 | Tee-Object -FilePath "$runDir\train.log" -Append
exit $LASTEXITCODE
