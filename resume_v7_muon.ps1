# Power-loss-safe launcher / auto-resumer for Whistle PT-BR v7 Full-Epoch Hybrid Muon QAT (~622h PT-BR).
# Starts from v6_muon_qat (18.54% FLEURS WER) and trains 1 full epoch (8,527 steps, ~13.5h on GTX 1650).
# Safe to re-run after any reboot or power loss; picks up atomically from runs\v7_muon_full\resume_state.pt.
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PSScriptRoot\src"
$py = "$PSScriptRoot\.venv\Scripts\python.exe"

& $py -m whistle_ptbr.train_muon `
  --tag v7_muon_full `
  --resume-full "C:\Users\marce\projects\explorations\math-for-llms\runs\v6_muon_qat\best_loss_ema.pt" `
  --train "$PSScriptRoot\data\train_v4.jsonl" `
  --val "$PSScriptRoot\data\val.jsonl" `
  --epochs 1 `
  --max-steps 0 `
  --batch-size 8 `
  --grad-accum 4 `
  --lr-muon 9e-4 `
  --lr-adamw 2.5e-5 `
  --weight-decay 0.01 `
  --augment-mode parakeet_cool `
  --spec-augment `
  --ema-decay 0.9988 `
  --eval-every 850 `
  --auto-resume `
  --workers 4 `
  --seed 2026 `
  --out-cact "$PSScriptRoot\exports\whistle-ptbr-v7-muon.cact"
