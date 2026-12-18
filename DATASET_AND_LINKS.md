# AnchorDecay — Datasets, Archive and Submission Links (Group 27)

**Group 27 Members:** Singh Vivek Sunilkumar (`202401110015`) · Swapnil Santosh Akhade (`202401110002`) · Mansi Harish Somani (`202401110005`)
**Project Guide:** Mrs. Anita Shingade — MIT Academy of Engineering, Pune

## Submission links

| Item | Link |
|---|---|
| Public GitHub repository | https://github.com/SwapnilAkhade824/AnchorDecay |
| Live Deployment (GitHub Pages portal) | https://swapnilakhade824.github.io/AnchorDecay/ |
| Live Results Dashboard | https://swapnilakhade824.github.io/AnchorDecay/outputs/exam_dashboard.html |
| Live KV-Cache Visualizer | https://swapnilakhade824.github.io/AnchorDecay/outputs/anchordecay_visualizer.html |
| Final Research Paper (PDF) | https://swapnilakhade824.github.io/AnchorDecay/paper/main.pdf |
| Presentation Slides (PDF) | https://swapnilakhade824.github.io/AnchorDecay/presentation/KV-Cache-Eviction-Presentation.pdf |
| Google Slides presentation | https://docs.google.com/presentation/d/1uw7CUiwIcr9n1AVGeneH2oew15K6tKInkqtQFPcnW7o/edit |

## Public benchmark datasets

| Dataset | Link | Split / size used | Loader |
|---|---|---|---|
| GSM8K | https://huggingface.co/datasets/openai/gsm8k | test: 200 (seed 0); train: 60 | `kvevict.data.load_gsm8k` |
| MATH-500 | https://huggingface.co/datasets/HuggingFaceH4/MATH-500 | test: 100 (seed 0) | `kvevict.data.load_math500` |

## Generated benchmarks (fully reproducible from code)

| Dataset | Generator | Size |
|---|---|---|
| Stated-Once | `kvevict.data.make_stated_once(n_per_cell=5, seed=0)` | 120 = 2 info types × 3 delays × 2 dependency × 2 repetition × 5 |
| Passkey | `kvevict.data.make_passkey(n=20, seed=0)` | 20 |

## Model

`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` — https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B

## Frozen experimental archive (`data/kv-eviction/`)

* **`results/`** — 44 JSONL logs, 17,469 generations (one line per problem × generation seed × eviction seed).
  The authoritative file list and record counts are in `artifacts/jsonl_inventory.csv`;
  `scripts/exam_demo.py --check` verifies all 44 files.
* **`artifacts/`** — frozen configs, calibration medians (`*_value_calibration.pt`), Value-norm probe,
  segmenter annotation sheet, compact benchmark summary, environment record, source snapshot.
* Original archive SHA-256: `0241d5ce8e7371c63162ab6d848ff19f0afc50584137bd13918ade8cd2799a2f`.

> `artifacts/compact_benchmark_records.jsonl` (93 MB) is a consolidated duplicate export of the result
> logs. It is not needed by any script and is excluded from GitHub; it is included in the Google Drive folder.

## Result files

| Path | Contents |
|---|---|
| `outputs/tables/01_fullkv_references.csv` | FullKV accuracy, lengths, derived budgets |
| `outputs/tables/02_train_pilot_autotune.csv` | 9-variant train-split AutoTune |
| `outputs/tables/03_run1_vs_run2_gsm8k.csv` | All GSM8K B=160 methods, both runs |
| `outputs/tables/04_compact_headline_and_paired.csv` | Headline accuracies + paired bootstrap CIs |
| `outputs/tables/05_stated_once_factorial.csv` | Stated-Once by condition |
| `outputs/tables/05b_stated_once_regime_paired.csv` | Derived vs stated paired differences |
| `outputs/tables/06_phase5_partial_h1_matched.csv` | Anchor-selector ablation (matched n=73 / n=43) |
| `outputs/tables/07_fixed_trace_replay.csv` | Teacher-forced replay metrics |
| `outputs/figures/fig1`–`fig6` | Publication charts |
