# Power-loss-safe launcher for Phase 1A: Auxiliary CTC + Hybrid Muon CQ W4A8 QAT (v8_ctc_muon)
# Starts from v7_muon_full (17.33% FLEURS WER) and trains 3,500 steps (~6.5h on GTX 1650).
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PSScriptRoot\src"
$py = "$PSScriptRoot\.venv\Scripts\python.exe"

& $py -m whistle_ptbr.train_ctc_muon `
  --tag v8_ctc_muon `
  --resume-full "$PSScriptRoot\runs\v7_muon_full\best_loss_ema.pt" `
  --train "$PSScriptRoot\data\train_v4.jsonl" `
  --val "$PSScriptRoot\data\val.jsonl" `
  --max-steps 3500 `
  --batch-size 8 `
  --grad-accum 4 `
  --lr-muon 6e-4 `
  --lr-adamw 2e-5 `
  --lr-ctc-head 3e-3 `
  --ctc-weight 0.08 `
  --ctc-head-warmup 400 `
  --ctc-ramp-steps 400 `
  --weight-decay 0.01 `
  --augment-mode parakeet_cool `
  --spec-augment `
  --ema-decay 0.9985 `
  --eval-every 700 `
  --auto-resume `
  --workers 4 `
  --seed 3037 `
  --out-cact "$PSScriptRoot\exports\whistle-ptbr-v8-ctc.cact"
