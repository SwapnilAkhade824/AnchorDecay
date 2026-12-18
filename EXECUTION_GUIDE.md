# AnchorDecay — Step-by-Step Execution Guide

This guide reproduces every result, figure and demo in the project. Part A needs only a normal laptop
(no GPU, no internet after installation). Part B re-runs the GPU experiments on Google Colab.

---

## Part A — Zero-GPU local reproduction (Windows / macOS / Linux)

### Step 1. Install prerequisites
* Python 3.10 – 3.12 (tested with 3.12.10)
* Any modern browser (Chrome / Edge / Firefox)

### Step 2. Get the code
```powershell
git clone https://github.com/SwapnilAkhade824/AnchorDecay.git
cd AnchorDecay
```
(Or unzip the project folder from the Google Drive / Classroom submission and `cd` into it.)

### Step 3. Create an environment and install dependencies
```powershell
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt  # numpy, pandas, matplotlib, scipy, tqdm
```

### Step 4. Run the live exam demo
```powershell
python scripts/exam_demo.py --all
```
Expected output:
* `[PASS]` for `kvevict.config`, `kvevict.segmenter`, `kvevict.graders`, `kvevict.stats`
* `[PASS] Frozen JSONL audit — 44/44 files, 17,469 records, mismatches=0`
* `[PASS] Frozen CSV match — EXACT_MATCH`
* Segmenter splits a real GSM8K trace into 19 steps (260 tokens → 57 anchors = 21.9%)
* Result tables for GSM8K, Stated-Once, the anchor-selector ablation and fixed-trace replay

Individual sections: `--check`, `--segment`, `--summary`, `--trace`.

### Step 5. Regenerate all tables, figures and pages from the raw logs
```powershell
python scripts/compile_all_results.py   # -> outputs/tables/*.csv (8), outputs/figures/*.png (6), outputs/compiled_data.json
python scripts/build_dashboard.py       # -> outputs/exam_dashboard.html
python scripts/build_visualizer.py      # -> outputs/anchordecay_visualizer.html (with invariant checks)
```

### Step 6. Open the interactive pages
* `outputs/exam_dashboard.html` — paper-style results companion (method, setup, results, two runs,
  diagnostics, real trace examples, limitations, viva notes).
* `outputs/anchordecay_visualizer.html` — token-by-token animation of the cache. Choose an example
  (simple or real GSM8K) and a policy (AnchorDecay `oldest`, AnchorDecay `lowA`, StepDelete).
  Keys: `Space` play/pause · `←` / `→` step · `F` jump to next flush · `R` reset.

---

## Part B — Full GPU re-run on Google Colab (optional)

1. Upload the project (or the `kv-eviction` ZIP archive) to **Google Drive → My Drive**.
2. Open `notebooks/02_Run2_Compact_Drive_AutoTune.ipynb` in Colab; select **Runtime → A100 GPU**.
3. Run the setup cell. It installs `transformers==4.57.1`, `datasets`, `accelerate`, `math-verify`,
   mounts Drive and creates `MyDrive/kv-eviction/results` and `.../artifacts`.
4. Run the cells in order:
   1. GPU correctness tests (`kvevict/tests_gpu.py`) — must all PASS.
   2. FullKV references and Value-norm calibration (60 GSM8K train problems).
   3. Train-split AutoTune pilot (9 AnchorDecay variants, selection score `acc − 0.25·nonterm − 0.10·loop`).
   4. Frozen test sweeps: GSM8K `B_gen = 160`, Stated-Once `B_gen = 512`, fixed-trace replay.
5. Every batch is appended to JSONL with `fsync`; if Colab disconnects, re-run the same cell and it resumes.
6. Copy the resulting `results/` folder into `data/kv-eviction/results/` and repeat Part A, Step 5.

Expected runtime: about 1–2 A100-days for the compact sweep.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: kvevict` | Run commands from the project root folder |
| `exam_demo.py` reports a mismatch | A JSONL file in `data/kv-eviction/results/` is missing or modified — restore it from the Drive archive |
| Unicode errors in the Windows console | Run `chcp 65001` first, or use Windows Terminal |
| Colab out of memory | Lower `GenCfg.batch_size` (64 → 32) |
