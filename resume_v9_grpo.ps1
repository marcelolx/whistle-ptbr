# Power-loss-safe launcher for Phase 1B: Direct WER-GRPO (Dr.GRPO) RL (v9_wer_grpo)
# Starts from v8_ctc_muon (17.15% FLEURS, 21.24% CV17, 22.34% 4-bench mean) and runs 400 GRPO steps (~3.5h).
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PSScriptRoot\src"
$py = "$PSScriptRoot\.venv\Scripts\python.exe"

& $py -m whistle_ptbr.train_wer_grpo `
  --tag v9_wer_grpo `
  --resume-full "$PSScriptRoot\runs\v8_ctc_muon\best_loss_ema.pt" `
  --train "$PSScriptRoot\data\train_v4.jsonl" `
  --val "$PSScriptRoot\data\val.jsonl" `
  --max-steps 400 `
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
  --seed 4049 `
  --out-cact "$PSScriptRoot\exports\whistle-ptbr-v9-grpo.cact"
