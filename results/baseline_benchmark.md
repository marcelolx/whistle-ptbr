# PT-BR ASR Benchmark (baseline)

| Model | Lang | Dataset | Clips | WER % | CER % | RTF (lower=faster) | p50 (ms) | Size (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `whistle-base` | es | FLEURS-pt_br-test | 150 | **97.63** | 47.28 | 0.1817 | 2312.5 | 16.90 |
| `whistle-base` | auto | FLEURS-pt_br-test | 150 | **107.66** | 53.31 | 0.1895 | 2383.4 | 16.90 |
| `faster-whisper-tiny-int8` | pt | FLEURS-pt_br-test | 150 | **25.21** | 10.27 | 0.0330 | 422.6 | 72.04 |
| `faster-whisper-base-int8` | pt | FLEURS-pt_br-test | 150 | **16.65** | 7.48 | 0.0647 | 773.3 | 138.49 |
| `whistle-base` | es | CommonVoice17-pt-test | 150 | **92.73** | 41.30 | 0.1152 | 290.5 | 16.90 |
| `whistle-base` | auto | CommonVoice17-pt-test | 150 | **105.03** | 51.30 | 0.1172 | 287.7 | 16.90 |
| `faster-whisper-tiny-int8` | pt | CommonVoice17-pt-test | 150 | **40.86** | 16.30 | 0.1117 | 367.8 | 72.04 |
| `faster-whisper-base-int8` | pt | CommonVoice17-pt-test | 150 | **30.37** | 12.46 | 0.1940 | 674.8 | 138.49 |
