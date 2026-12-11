# Power-loss-safe launcher / auto-resumer for Whistle PT-BR v5 cooldown (~608h PT-BR).
# Safe to re-run after any reboot or power loss; picks up from runs\v5_cooldown\resume_state.pt.
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PSScriptRoot\src"
$py = "$PSScriptRoot\.venv\Scripts\python.exe"

& $py -m whistle_ptbr.train_cuda `
  --tag v5_cooldown `
  --full-finetune `
  --resume-full "$PSScriptRoot\runs\v4_parakeet\best_full.pt" `
  --train "$PSScriptRoot\data\train_v4.jsonl" `
  --epochs 1 `
  --batch-size 8 `
  --grad-accum 4 `
  --lr 4e-5 `
  --emb-lr-mult 1.8 `
  --rows-lr-mult 2.0 `
  --weight-decay 0.01 `
  --augment-mode parakeet_cool `
  --spec-augment `
  --label-smoothing 0.0 `
  --ema-decay 0.999 `
  --ema-every 5 `
  --auto-resume `
  --workers 4 `
  --log-every 100 `
  --eval-every-steps 1200 `
  --val-wer-clips 48
