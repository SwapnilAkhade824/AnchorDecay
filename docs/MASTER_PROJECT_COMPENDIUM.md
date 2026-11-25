# AnchorDecay — Master Project Compendium

**Progressive KV-Cache Demotion for Multi-Step Reasoning Models**  
**Team:** Singh Vivek Sunilkumar, Swapnil Santosh Akhade, Mansi Harish Somani  
**Project Guide:** Mrs. Anita Shingade — Department of CSE (AI & ML), MIT Academy of Engineering, Pune  
**Primary Model:** `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (28 layers, 2 KV heads, 12 Q heads, $d_h = 128$, BF16 = **28.0 KiB per cached token position**)  
**Frozen Evidence Basis:** 44 verified JSONL files (**17,469 runs**) across Run 1 (partial Phase 4 + partial Phase 5 H1), Run 2 (Compact Drive AutoTune), and archive SHA-256 `0241d5ce8e7371c63162ab6d848ff19f0afc50584137bd13918ade8cd2799a2f`.

---

## 1. Executive Summary

Autoregressive reasoning models generate long chain-of-thought (CoT) traces (median 1,366–2,499 tokens on GSM8K/MATH-500), causing the Key–Value (KV) cache to grow linearly:

$$\text{KV bytes per sequence} \approx 2 \times L \times T \times H_{\text{kv}} \times d_h \times b$$

At $L=28, H_{\text{kv}}=2, d_h=128, b=2\text{ B (BF16)}$, each retained token position costs **28,672 bytes (28.0 KiB)**. Under tight memory caps ($B_{\text{gen}}$ generated token positions), naive token eviction fragments mathematical chains, whereas whole-step deletion permanently erases intermediate variables needed after later reasoning steps.

**AnchorDecay** is a training-free, four-state inference-time KV-cache policy implemented in our custom batched `kvevict` engine:
1. **PINNED:** Original prompt tokens (permanently protected).
2. **BUFFER:** Newest generated tokens (`recency=32`, refill buffer $\min(128, B_{\text{gen}}/2)$).
3. **TIER 1 (Full Steps):** Completed heuristic reasoning segments kept in full while space allows.
4. **TIER 2 (Anchors):** Low-utility completed steps progressively demoted to their top-$k$ ($k=3$) token positions scored by layer/head-normalized Value-vector L2 norm, then evicted oldest-first if capacity is still exceeded.

### Bottom-Line Scientific Verdict (Honest, Evidence-Backed)
- **GSM8K ($n=200, B_{\text{gen}}=160$):** AnchorDecay (`60.17%`) does **not** beat `PromptRandom Native` (`70.00%`, paired diff **$-9.83\text{ pp}$**, 95% CI $[-13.50, -6.25]$) and sits slightly below `StepDelete` (`63.00%`, $-2.83\text{ pp}$, CI crosses zero), while clearly beating `R-KV Pinned` (`38.17%`, **$+22.00\text{ pp}$**) and unpinned `R-KV` (`8.50%`).
- **Stated-Once ($n=120, B_{\text{gen}}=512$) — Critical Regime Discovery:** Aggregate accuracy (`63.89%` vs `StepDelete` `59.44%`, $+4.44\text{ pp}$, CI $[-0.83, +10.00]$) hides **two opposite regimes**:
  - **Derived ($n=60$, value computed mid-trace, NOT in prompt):** AnchorDecay is the **#1 compressed method (`53.33%`)**, beating `StepDelete` (`40.00%`) by a **statistically significant $+13.33\text{ pp}$ (95% CI $[+5.00, +21.67]$)**, beating `R-KV Pinned` (`4.44%`) by **$+48.89\text{ pp}$**, leading `PromptRandom Native` (`49.17%`) by $+4.17\text{ pp}$ (**$+11.7\text{ pp}$ at long delay**: `36.7%` vs `25.0%`), and achieving the lowest derived late-failure rate (**`45.0%`** vs `50.3%` / `58.3%` / `94.4%`).
  - **Stated ($n=60$, value already in PINNED prompt):** AnchorDecay (`74.44%`) trails `PromptRandom Native` (`84.44%`, $-10.00\text{ pp}$) because storing anchors from distractor steps consumes budget without protecting a fact already pinned in the prompt.
- **Why Value-Norm Underperformed on GSM8K:** Phase 2's Value-norm probe showed `word` tokens are `52.7%` of all tokens yet **93.5%** of top-5% Value-norm tokens, while `digit` tokens are `18.2%` of all tokens yet only **3.7%** of top-5% anchors. Matching that root cause, partial Phase 5 H1 ablations (matched $n=73$) show **Attention anchors (`69.9%`)** outperforming **Value-norm anchors (`64.8%`)** by $+5.1\text{ pp}$.

---

## 2. Architecture & Mathematical Formulation

### 2.1 Heuristic Reasoning-Step Segmenter (`kvevict/segmenter.py`)
Boundaries are detected online on generated tokens via:
- Newline (`\n`) or display-math endings (`\]`, `$$`)
- Sentence punctuation (`.!?`) once current segment length $\ge 12$ tokens
- Discourse markers (`Wait`, `Step`, `Therefore`, `So`, `Thus`, `Hence`, `Now`, `Next`, `Then`, `Alternatively`, `Hmm`, `But`, `First`, `Second`, `Finally`, `Let`, `Okay`, `Hold`) once length $\ge 4$
- Hard fallback split at `seg_max_len = 48` (counted in `evict_log`)

*Integrity note:* `segmenter_annotation.csv` contains predicted boundaries, but `gold_boundary_after` is blank; therefore segments are strictly described as **heuristic segments**, not manually validated semantic units.

### 2.2 Step-Utility Ranking (Which Tier-1 Step to Demote)
At each flush, eligible completed Tier-1 steps are scored by combining three min-max normalized signals across candidate steps:

$$U_s = \lambda_a \hat{I}_s + \lambda_v \hat{V}_s - \lambda_r \hat{R}_s$$

- $\hat{I}_s$: **Observation attention** from a rolling window of the last 8 post-RoPE queries (`QCapture`, reconstructed explicitly because PyTorch SDPA does not return attention weights) to the step's retained Keys.
- $\hat{V}_s$: **Value evidence** (mean normalized Value-norm score across tokens in step $s$).
- $\hat{R}_s$: **Key-centroid redundancy** (maximum cosine similarity between step $s$'s mean Key vector and any newer completed step's mean Key vector).
- Frozen weights: $\lambda_a = \lambda_v = \lambda_r = 1.0$. Lowest $U_s$ is demoted first.

### 2.3 Anchor Selection (Which $k=3$ Tokens to Keep inside a Demoted Step)
For each token position $i$:

$$A_i = \frac{1}{L \cdot H_{\text{kv}}} \sum_{l=1}^{L} \sum_{h=1}^{H_{\text{kv}}} \frac{\|V_{l,h,i}\|_2}{\max(m_{l,h}, \varepsilon)}$$

where $m_{l,h}$ are **fixed calibration medians** measured on 60 uncompressed GSM8K training traces (`DeepSeek-R1-Distill-Qwen-1.5B_value_calibration.pt`, range `2.97`–`25.83`). The top $k=3$ positions survive in Tier 2.

### 2.4 Check-Before-Append & RoPE-Safe Compaction (`kvevict/engine.py`)
Before every token append, if retained generated positions would exceed $B_{\text{gen}}$, the engine triggers a flush down to `target = B_gen - B_buf`. Crucially, **logical token positions** (used by RoPE) are tracked independently of **physical cache tensor indices**, ensuring surviving Keys retain exact positional geometry after tensor compaction.

---

## 3. Codebase Structure & Engineering Verification (Gate 1/3)

The extracted `kvevict/` package contains 12 clean modules (10/12 byte-for-byte identical between Run 1 and Run 2; only `engine.py` and `runner.py` added `tqdm` progress bars and formatted batch logs):

| Module | Responsibility |
|---|---|
| `config.py` | `GenCfg`, `EvictCfg`, SHA-1 config tagging, deterministic `stable_int`, `buffer_size`, `model_geometry` |
| `cache_utils.py` | `DynamicCache` layer KV getters/setters and `QCapture` post-RoPE query hook (window=8) |
| `segmenter.py` | Online heuristic segmenter + `boundary_prf` precision/recall/F1 scorer |
| `signals.py` | Observation attention reconstruction, Value-norm calibrator (`Method A` medians), Key-centroid cosine similarity |
| `engine.py` | Batched autoregressive decoding loop, check-before-append flush, RoPE-safe cache rebuild, fixed-trace replay |
| `evictors.py` | All 12 policies: `FullKV`, `PromptRandomNative`, `PromptRandomShared`, `RKV`, `RKV Pinned`, `RKV Shared`, `ThinKVInspired`, `VaSEInspired`, `AnchorDecay`, `StepDelete`, and 2 `+anchors` plug-ins |
| `data.py` | Deterministic loaders for GSM8K (200 test / 60 train), MATH-500 (100), Stated-Once (120 factorial), Passkey (20) |
| `graders.py` | `\boxed{}` / LaTeX / numeric extraction, `math_equal`, periodic-tail & repeated-line loop detectors |
| `runner.py` | Drive-resumable JSONL batch runner with `fsync` checkpointing and member sharding (`__m0`, `__m1`, ...) |
| `stats.py` | Hierarchical problem-cluster bootstrap CIs (1-stage & 2-stage), cell summaries, length inflation, seed SD |
| `tests_gpu.py` | Gate 1/3 GPU numerical and invariant test suite |

**Recorded Gate 1/3 Verification Results (Passed in both Run 1 and Run 2):**
- CPU unit tests (segmenter, graders, loop detector, stats): **PASS**
- Generation identity vs. Hugging Face `generate()`: **PASS** (`64/64` identical tokens)
- No-op cache rebuild (`5` flushes): **PASS** (`96/96` identical tokens)
- Batch consistency (batch=4 vs batch=1): **PASS** (`48/48` tokens on all 4 prompts)
- Cache compaction numerical equivalence (fp32): **PASS** (max $|\Delta \log p| = 6.12 \times 10^{-5}$, tol `2e-3`; ref sensitivity `8.32`)
- Observation-attention reconstruction vs. eager attention: **PASS** (max abs diff $= 8.44 \times 10^{-4}$, tol `1e-3`)
- Per-append strict budget-cap assertion across all 12 methods (`B_gen=96`, 320 steps): **PASS** (max retained = `96` everywhere; 3 infeasible flush events safely handled by logged oldest-non-prompt fallback)

---

## 4. Reconciling Both Experimental Runs (Run 1 → Run 2)

### Phase 1: FullKV References & Auto-Derived Budgets
| Dataset | Problems | Runs | FullKV Acc | Loop | NonTerm | Median / p90 Tokens | Peak KV (MB) | Derived $B_{\text{gen}}$ |
|---|---:|---:|---:|---:|---:|---|---:|---|
| GSM8K (test) | 200 | 600 | **84.2%** | 0.5% | 12.5% | 1,366 / 4,096 | 56.1 | `[160, 336, 688]` |
| MATH-500 | 100 | 300 | **78.7%** | 3.0% | 18.3% | 2,499 / 8,192 | 101.5 | `[304, 624, 1248]` |
| Stated-Once | 120 | 360 | **92.8%** | 0.8% | 4.2% | 2,052 / 3,338 | 63.8 | `[240, 512, 1024]` |
| Passkey | 20 | 60 | **56.7%** | 11.7% | 80.0% | 1,024 / 1,024 | 66.9 | `[128, 256, 512]` |

### Phase 2: Train-Split Pilot AutoTune (`60` GSM8K Train Problems, $B_{\text{gen}}=160$)
Nine AnchorDecay configurations were screened on the training split using the predeclared selection score $\text{Acc} - 0.25 \cdot \text{NonTerm} - 0.10 \cdot \text{Loop}$:
- **Winner:** `anchordecay_B160_206a13a5` (`anchor_evict="oldest"`): Acc `58.33%`, NonTerm **`27.22%`**, Loop **`0.00%`** → Score **`0.5153`**.
- Runner-up: `lam_a=0.0` (`0.4761`), `value_ref="pool"` (`0.4739`); default `lowA` scored only `0.4206` (`52.22%` non-termination).

### Run 1 vs. Run 2 Evolution
- **Run 1 (`AnchorDecay_KV_Eviction_Colab_A100 (1).ipynb`, A100-40GB):**
  - Froze `anchor_evict="lowA"` (`a04b7c39`).
  - Completed **all 8 compressed methods** on GSM8K $B=160$ (`600`–`1,200` runs each).
  - Started GSM8K $B=336$: `PromptRandom Native` reached **`84.2%`** (already matching FullKV!), and `PromptRandom Shared` reached **`84.6%`** (`896/1,200` runs) before stopping (~40% of Phase 4).
  - Separately, 3 team members (`__m1`, `__m2`, `__m3`) began partial Phase 5 H1 selector ablations (`kmeans` $n=43$, `attention` $n=73$, `random` $n=73$).
- **Run 2 (`AnchorDecay_Compact_Drive_AutoTune.ipynb`, A100-80GB):**
  - Pivoted to a compute-conscious, Drive-resumable **Compact AutoTune** sweep (avoiding 20–30 days of exhaustive GPU sweeps).
  - Froze the train-selected `anchor_evict="oldest"` (`304f92c9`) and matched `step_delete` (`5192537b`).
  - Completed the 4-method comparison (`PromptRandom Native`, `R-KV Pinned`, `StepDelete`, `AnchorDecay`) on **GSM8K ($B=160$)** and **Stated-Once ($B=512$)**, plus the **H3 Regime Map** and **Fixed-Trace Replay** ($n=30$).

---

## 5. Complete Compiled Results

### 5.1 GSM8K ($n=200, B_{\text{gen}}=160$) — All Run 1 & Run 2 Methods
| Method / Variant | Origin | Runs | Acc (95% CI) | Loop | NonTerm | Mean Tok | Flush (s) |
|---|---|---:|---|---:|---:|---:|---:|
| FullKV (Reference) | Phase 1 | 600 | **84.2%** | 0.50% | 12.5% | 1,838 | 0.000 |
| PromptRandom Native | Run 1 + 2 | 1,200 | **70.0%** `[65.0, 74.8]` | 2.17% | 23.5% | 2,003 | 0.020 |
| PromptRandom Shared | Run 1 | 1,200 | **66.3%** `[61.3, 71.2]` | 3.00% | 27.8% | 2,157 | 0.025 |
| StepDelete (`lowA`) | Run 1 | 600 | **64.0%** `[58.5, 69.7]` | 0.83% | 20.5% | 1,905 | 0.640 |
| StepDelete (`oldest`) | Run 2 | 600 | **63.0%** `[57.2, 68.5]` | 2.33% | 19.3% | 1,838 | 0.610 |
| ThinKV-inspired | Run 1 | 1,200 | **62.0%** `[56.7, 67.3]` | 2.75% | 29.4% | 2,236 | 6.370 |
| **AnchorDecay (`oldest`)** | **Run 2** | 600 | **60.2%** `[54.2, 65.8]` | **2.00%** | **23.2%** | **1,928** | **0.721** |
| VaSE-inspired | Run 1 | 1,200 | **59.1%** `[54.0, 64.3]` | 5.25% | 37.6% | 2,530 | 0.071 |
| AnchorDecay (`lowA`) | Run 1 | 600 | 58.0% `[52.0, 64.0]` | 8.83% | 53.3% | 3,021 | 1.235 |
| R-KV Pinned | Run 1 + 2 | 600 | 38.2% `[32.7, 43.8]` | 6.83% | 57.7% | 3,237 | 1.030 |
| R-KV (Unpinned) | Run 1 | 600 | 8.5% `[5.7, 11.5]` | 7.17% | 88.2% | 3,794 | 1.212 |

*Key engineering win:* Switching `anchor_evict` from `lowA` → `oldest` via train-only AutoTune raised accuracy `+2.2 pp`, cut loop rate `4.4x` (`8.83% → 2.00%`), slashed non-termination by `30.1 pp` (`53.3% → 23.2%`), and reduced output length by `36%` (`3,021 → 1,928` tokens).

### 5.2 Stated-Once ($n=120, B_{\text{gen}}=512$) — Aggregate & Derived vs. Stated Regime Split
| Method | Overall ($n=120$) | **Derived ($n=60$)** | Derived Short / Med / Long | Derived Late-Fail | **Stated ($n=60$)** |
|---|---:|---:|---|---:|---:|
| FullKV (Reference) | 92.8% | 92.8% | 95.0% / 90.0% / 93.3% | — | 92.8% |
| **AnchorDecay (`oldest`)** | 63.9% | **53.3%** | 73.3% / **50.0%** / **36.7%** | **45.0%** | 74.4% |
| PromptRandom Native | 66.8% | 49.2% | 74.2% / 48.3% / 25.0% | 50.3% | **84.4%** |
| StepDelete | 59.4% | 40.0% | 46.7% / 46.7% / 26.7% | 58.3% | 78.9% |
| R-KV Pinned | 32.2% | 4.4% | 3.3% / 8.3% / 1.7% | 94.4% | 60.0% |

**Paired Cluster-Bootstrap Differences (AnchorDecay minus Baseline):**
- **Derived ($n=60$):** vs StepDelete **`+13.33 pp`** (95% CI `[+5.00, +21.67]`, **statistically significant**); vs R-KV Pinned **`+48.89 pp`** (`[+39.44, +57.78]`, **sig.**); vs PromptRandom Native **`+4.17 pp`** (`[-3.33, +11.39]`).
- **Stated ($n=60$):** vs PromptRandom Native **`-10.00 pp`** (`[-16.39, -3.89]`, **sig.**); vs StepDelete `-4.44 pp` (`[-10.56, +2.22]`); vs R-KV Pinned **`+14.44 pp`** (`[+7.22, +21.67]`, **sig.**).

### 5.3 Partial Phase 5 H1 Selector Ablation (Matched $n=73$) & Value-Norm Probe
| Variant (GSM8K $B=160$, matched $n=73$) | Acc | Loop | NonTerm |
|---|---:|---:|---:|
| FullKV | 86.8% | 0.0% | 12.3% |
| PromptRandom Native | 72.8% | 1.6% | 19.2% |
| StepDelete (`lowA`) | 70.8% | 1.4% | 18.3% |
| **AnchorDecay — Attention anchors (`lowA`)** | **69.9%** | 3.2% | 25.6% |
| AnchorDecay — Value-norm anchors (`oldest`) | 67.1% | 1.8% | 19.2% |
| AnchorDecay — Value-norm anchors (`lowA`) | 64.8% | 6.4% | 49.3% |
| AnchorDecay — Random anchors (`lowA`) | 64.2% | 8.0% | 42.5% |

*(On matched $n=43$ where `kmeans` also ran: Attention `75.2%` > K-Means `74.2%` > Value-norm `oldest` `72.9%` > Value-norm `lowA` `72.1%` = Random `72.1%`.)*

### 5.4 Fixed-Trace Replay (Answer-Chain Consistency, $n=30$ GSM8K)
| Method | Mean $\log p$ | Answer-Span $\log p$ | Argmax Agreement |
|---|---:|---:|---:|
| FullKV | -0.2998 | -0.0389 | 90.64% |
| PromptRandom Native | -0.4306 | -0.1064 | 85.79% |
| **AnchorDecay (`oldest`)** | **-0.4449** | **-0.1103** | **85.39%** |
| StepDelete | -0.4725 | -0.1202 | 84.91% |
| R-KV Pinned | -0.4892 | -0.1386 | 84.54% |

---

## 6. Limitations, Scientific Integrity & Next Steps

1. **No general superiority claim:** AnchorDecay is a rigorously evaluated research prototype; it underperforms `PromptRandom Native` on GSM8K and `stated` tasks, while showing genuine promise on `derived` delayed-dependency tasks.
2. **Heuristic segmentation:** `segmenter_annotation.csv` lacks manual gold labels (`gold_boundary_after` is blank); boundary P/R/F1 remains future work.
3. **Seed-count asymmetry:** Stochastic baselines (`PromptRandom`) ran 3 gen × 2 evict seeds (`1,200` GSM8K / `720` Stated-Once) vs. deterministic methods' 3 × 1 (`600` / `360`); paired analysis aggregates per problem first to mitigate this.
4. **Coverage:** Compressed sweeps cover GSM8K ($B=160$, partial $B=336$) and Stated-Once ($B=512$); MATH-500 and Passkey have FullKV references only.
5. **Runtime overhead:** Python-level policy flush time (~`0.72 s` on GSM8K, `0.80 s` on Stated-Once) vs. `PromptRandom Native` (`0.02 s`) reflects unoptimized Python bookkeeping and SDPA observation-attention recomputation.
6. **Top next experiment:** Combine Run 2's **`anchor_evict="oldest"`** with **Attention-selected or digit-aware anchors** in a full matched-budget H1/H2 sweep.
