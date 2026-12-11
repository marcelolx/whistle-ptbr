# Power-loss-safe launcher / auto-resumer for Whistle PT-BR v4 training.
# Safe to re-run after any reboot or power loss; picks up from runs\v4_parakeet\resume_state.pt.
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "$PSScriptRoot\src"
$py = "$PSScriptRoot\.venv\Scripts\python.exe"

& $py -m whistle_ptbr.train_cuda `
  --tag v4_parakeet `
  --full-finetune `
  --resume-full "$PSScriptRoot\runs\v3_full_clean\best_full.pt" `
  --train "$PSScriptRoot\data\train_v4.jsonl" `
  --epochs 2 `
  --batch-size 8 `
  --grad-accum 4 `
  --lr 8e-5 `
  --emb-lr-mult 2.0 `
  --rows-lr-mult 2.5 `
  --weight-decay 0.01 `
  --augment-mode parakeet `
  --spec-augment `
  --label-smoothing 0.05 `
  --ema-decay 0.999 `
  --ema-every 5 `
  --auto-resume `
  --workers 4 `
  --log-every 100 `
  --eval-every-steps 1200 `
  --val-wer-clips 48
