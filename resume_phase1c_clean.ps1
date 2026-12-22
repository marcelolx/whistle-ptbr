$ErrorActionPreference = "Stop"
$py = "C:\Users\marce\projects\explorations\whistle-ptbr\.venv\Scripts\python.exe"
$env:PYTHONPATH = "C:\Users\marce\projects\explorations\whistle-ptbr\src"
$env:CACTUS_TELEMETRY = "0"
$logDir = "C:\Users\marce\projects\explorations\whistle-ptbr\runs\phase1c_clean"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

& $py -u "C:\Users\marce\projects\explorations\whistle-ptbr\src\whistle_ptbr\score_and_clean_corpus.py" `
  --ckpt "C:\Users\marce\projects\explorations\whistle-ptbr\runs\v9_wer_grpo\best_wer_ema.pt" `
  --train "C:\Users\marce\projects\explorations\whistle-ptbr\data\train_v4.jsonl" `
  --scores "C:\Users\marce\projects\explorations\whistle-ptbr\data\train_v4_v9scores.jsonl" `
  --teacher-cache "C:\Users\marce\projects\explorations\whistle-ptbr\data\train_v4_teacher_cache.jsonl" `
  --out-manifest "C:\Users\marce\projects\explorations\whistle-ptbr\data\train_v5_clean.jsonl" `
  --stats-out "C:\Users\marce\projects\explorations\whistle-ptbr\results\phase1c_clean_stats.json" `
  --ce-threshold 1.15 `
  --max-teacher-clips 12000 `
  --batch-size 8 `
  --workers 4 2>&1 | Tee-Object -FilePath "$logDir\clean.log" -Append
exit $LASTEXITCODE
