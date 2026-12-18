# AnchorDecay — Context-Aware Progressive KV-Cache Eviction for Reasoning Models

**MIT Academy of Engineering, Pune — Department of CSE (AI & ML)**
**Generative AI Practical Examination — Exam Reform Project**

| | |
|---|---|
| **Group No.** | **27** |
| **Research Paper Title** | *Is Reasoning-Step Structure Worth Its Cost in KV-Cache Eviction for Small Reasoning Models?* ([`paper/main.pdf`](paper/main.pdf)) |
| **Team (Name · PRN / Roll No.)** | Singh Vivek Sunilkumar (`202401110015`) · Swapnil Santosh Akhade (`202401110002`) · Mansi Harish Somani (`202401110005`) |
| **Project Guide** | Mrs. Anita Shingade |
| **Model** | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (28 layers, 12 Q heads, 2 KV heads, d = 128, BF16) |
| **Evidence** | 44 frozen JSONL logs · **17,469 generations** · verified offline |
| **GitHub Repository** | [github.com/SwapnilAkhade824/AnchorDecay](https://github.com/SwapnilAkhade824/AnchorDecay) |
| **Live Deployment (GitHub Pages)** | [swapnilakhade824.github.io/AnchorDecay](https://swapnilakhade824.github.io/AnchorDecay/) ([Dashboard](https://swapnilakhade824.github.io/AnchorDecay/outputs/exam_dashboard.html) · [Visualizer](https://swapnilakhade824.github.io/AnchorDecay/outputs/anchordecay_visualizer.html)) |
| **Presentation Slides** | [`presentation/KV-Cache-Eviction-Presentation.pdf`](presentation/KV-Cache-Eviction-Presentation.pdf) · [`KV-Cache-Eviction-Presentation.pptx`](presentation/KV-Cache-Eviction-Presentation.pptx) · [Google Slides](https://docs.google.com/presentation/d/1uw7CUiwIcr9n1AVGeneH2oew15K6tKInkqtQFPcnW7o/edit) |

---

## 1. Project Description

Reasoning LLMs write long chains of thought (median 1,366 tokens on GSM8K, 2,499 on MATH-500). During
generation every token's **Key** and **Value** vectors are kept in the **KV cache**, which grows linearly:

```
KV bytes per token position = 2 × L × H_kv × d × bytes = 2 × 28 × 2 × 128 × 2 = 28,672 B (28.0 KiB)
```

Under a tight memory budget something has to be evicted. Evicting individual tokens fragments
arithmetic, and deleting whole reasoning steps loses intermediate values that are needed later.

**AnchorDecay** is a training-free, inference-time cache policy that **progressively demotes** old
reasoning steps instead of deleting them. Each cached token is in one of four states:

| State | What is kept | Rule |
|---|---|---|
| **PINNED** | The original prompt | Never evicted |
| **BUFFER** | The newest generated tokens | Protected recency window |
| **TIER 1** | Completed reasoning steps, in full | Kept while space allows |
| **TIER 2** | Demoted steps → only their top-k = 3 **anchor** tokens | Anchors evicted oldest-first when space runs out |

### Objectives

1. Build a custom, RoPE-safe, batched decoding engine (`kvevict`) that enforces a strict generated-cache
   budget `B_gen` with a check-before-append guarantee.
2. Design and implement the four-state AnchorDecay policy (step segmentation, step-utility ranking,
   Value-norm anchor selection).
3. Compare it fairly against FullKV, PromptRandom, StepDelete, R-KV, ThinKV-style and VaSE-style baselines
   on GSM8K and on a purpose-built delayed-dependency benchmark (Stated-Once).
4. Report results honestly with problem-level cluster-bootstrap confidence intervals and diagnose why the
   method wins or loses.

---

## 2. System Design / Methodology

```mermaid
flowchart LR
    A["Prompt tokens"] --> P["PINNED"]
    G["New token"] --> C{"retained + 1 > B_gen ?"}
    C -- no --> BUF["BUFFER (recent)"]
    C -- yes --> F["Flush"]
    F --> S["Segment completed steps"]
    S --> U["Rank steps by utility U_s"]
    U --> D["Demote lowest-U step: keep top-3 anchors (TIER 2)"]
    D --> E["Still over budget? evict oldest anchors"]
    E --> BUF
    BUF --> T1["Completed step -> TIER 1"]
```

* **Step segmentation** (`kvevict/segmenter.py`): online boundaries at newlines, display-math ends,
  sentence ends (≥ 12 tokens) and discourse markers ("Wait", "So", "Therefore", …); fallback split at 48.
* **Step utility** — which step to demote: `U_s = λa·Î_s + λv·V̂_s − λr·R̂_s` (observation attention from
  the last 8 post-RoPE queries + Value evidence − Key-centroid redundancy, each min-max normalised).
* **Anchor score** — which tokens survive: `A_i = mean over (l,h) of ‖V_{l,h,i}‖₂ / m_{l,h}`, using fixed
  per-head calibration medians from 60 uncompressed training traces.
* **RoPE safety** (`kvevict/engine.py`): logical positions (for rotary encoding) are tracked separately from
  physical cache indices, so surviving Keys keep exact positional geometry after compaction.

| Module | Responsibility |
|---|---|
| `kvevict/config.py` | Generation / eviction configs, deterministic seeding, memory geometry |
| `kvevict/cache_utils.py` | HF `DynamicCache` access, `QCapture` post-RoPE query hook |
| `kvevict/segmenter.py` | Heuristic reasoning-step segmenter + boundary P/R/F1 |
| `kvevict/signals.py` | Observation attention, Value norms, key centroids, k-means |
| `kvevict/engine.py` | Batched decoding loop, check-before-append flush, RoPE-safe rebuild, trace replay |
| `kvevict/evictors.py` | 12 policies incl. AnchorDecay, StepDelete, PromptRandom, R-KV |
| `kvevict/data.py` | GSM8K, MATH-500, Stated-Once and Passkey loaders |
| `kvevict/graders.py` | Answer extraction, grading, loop / non-termination detection |
| `kvevict/runner.py` | Resumable, shardable JSONL sweep runner |
| `kvevict/stats.py` | Problem-cluster bootstrap CIs and cell summaries |
| `kvevict/tests_gpu.py` | GPU correctness test suite (Gate 1/3) |

---

## 3. Datasets

| Dataset | Source | Used |
|---|---|---|
| GSM8K | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) | 200 test problems (seeded), 60 train problems for calibration / AutoTune |
| MATH-500 | [`HuggingFaceH4/MATH-500`](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | 100 problems, FullKV reference |
| Stated-Once | Generated by `kvevict/data.py::make_stated_once` (seed 0) | 120 problems: derived vs stated × 3 delays × 2 dependency × 2 repetition |
| Passkey | Generated by `kvevict/data.py::make_passkey` | 20 sanity-check problems |

The **frozen experimental archive** (all generated outputs) is in `data/kv-eviction/`:
`results/` holds the 44 JSONL logs listed in `artifacts/jsonl_inventory.csv`. See
[`DATASET_AND_LINKS.md`](DATASET_AND_LINKS.md) for the full list and Drive links.

---

## 4. Setup & Execution

> Full step-by-step instructions: [`EXECUTION_GUIDE.md`](EXECUTION_GUIDE.md).

### A. Zero-GPU local verification (any laptop, ~1 minute)

```powershell
git clone https://github.com/SwapnilAkhade824/AnchorDecay.git
cd AnchorDecay
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

python scripts/exam_demo.py --all         # unit tests + 44-file audit + segmenter + tables + traces
python scripts/compile_all_results.py     # regenerate 8 tables, 6 figures, compiled_data.json
python scripts/build_dashboard.py         # regenerate outputs/exam_dashboard.html
python scripts/build_visualizer.py        # regenerate outputs/anchordecay_visualizer.html
```

Then open `outputs/exam_dashboard.html` and `outputs/anchordecay_visualizer.html` in any browser
(no server or internet needed). Visualizer keys: `Space` play/pause, `←/→` step, `F` next flush, `R` reset.

### B. Full GPU re-run (Google Colab, A100)

1. Open `notebooks/02_Run2_Compact_Drive_AutoTune.ipynb` in Colab with an A100 runtime.
2. Install: `pip install torch transformers==4.57.1 datasets accelerate math-verify`.
3. Run the cells top to bottom; results are written as resumable JSONL files to Google Drive.

---

## 5. Results & Outcomes

### Engineering verification (Gate 1/3, passed in both runs)

| Test | Result |
|---|---|
| Token identity vs HF `generate()` | 64/64 identical |
| No-op cache rebuild (5 flushes) | 96/96 identical |
| Batch=4 vs batch=1 | 48/48 identical |
| Compaction numerical equivalence (fp32) | max \|Δ log p\| = 6.12e-5 |
| Observation attention vs eager attention | max diff = 8.44e-4 |
| Strict budget cap, all 12 methods | never exceeded |

### GSM8K (n = 200, B_gen = 160)

| Method | Accuracy (95% CI) | Loop | Non-term. |
|---|---|---|---|
| FullKV (no compression) | 84.2% | 0.5% | 12.5% |
| PromptRandom (per-head) | 70.0% [65.0, 74.8] | 2.2% | 23.5% |
| StepDelete | 63.0% [57.2, 68.5] | 2.3% | 19.3% |
| **AnchorDecay** | **60.2% [54.2, 65.8]** | **2.0%** | **23.2%** |
| R-KV (prompt pinned) | 38.2% [32.7, 43.8] | 6.8% | 57.7% |
| R-KV | 8.5% [5.7, 11.5] | 7.2% | 88.2% |

![GSM8K](outputs/figures/fig1_gsm8k_all_methods.png)

### Stated-Once (n = 120, B_gen = 512) — the regime AnchorDecay was built for

| Method | Derived value (n = 60) | Derived, long delay | Stated value (n = 60) |
|---|---|---|---|
| FullKV | 92.8% | 93.3% | 92.8% |
| **AnchorDecay** | **53.3%** | **36.7%** | 74.4% |
| PromptRandom | 49.2% | 25.0% | 84.4% |
| StepDelete | 40.0% | 26.7% | 78.9% |
| R-KV (pinned) | 4.4% | 1.7% | 60.0% |

* Derived: AnchorDecay − StepDelete = **+13.33 pp, 95% CI [+5.00, +21.67] (significant)**.
* Stated: AnchorDecay − PromptRandom = −10.00 pp (the value is already in the pinned prompt).

![Stated-Once](outputs/figures/fig2_stated_once_regime_split.png)

### Key outcomes

1. Train-only AutoTune (`lowA` → `oldest` anchor eviction) raised GSM8K accuracy 58.0% → 60.2%, cut loops
   8.83% → 2.00% and non-termination 53.3% → 23.2%.
2. AnchorDecay is the **best compressed method when an intermediate value computed mid-reasoning must be
   recalled later**, and the advantage grows with delay.
3. On GSM8K it trails per-head random eviction; a probe shows Value-norm anchors pick words 93.5% of the
   time and digits only 3.7%, and attention-selected anchors did better (69.9% vs 64.8%, matched n = 73).

![AutoTune](outputs/figures/fig3_failure_modes_and_autotune.png)

---

## 6. Challenges & Future Scope

**Challenges:** full experiment grid would need 20–30 A100-days (pivoted to a compact, train-tuned sweep);
SDPA does not return attention weights (built `QCapture`); keeping RoPE positions correct after compaction;
Python-level flush overhead (0.72 s vs 0.02 s per sequence).

**Limitations:** one 1.5B model; heuristic (not hand-validated) segmentation; Stated-Once is synthetic;
partial anchor-selector ablation; baselines are our re-implementations.

**Future scope:** attention- or digit-aware anchors combined with `oldest` eviction; full matched-budget
ablations; a Triton/CUDA flush kernel; larger models and longer-context tasks.

---

## 7. Team Members (Group 27)

| Name | PRN / Roll No. | Email |
|---|---|---|
| Singh Vivek Sunilkumar | `202401110015` | `202401110015@mitaoe.ac.in` |
| Swapnil Santosh Akhade | `202401110002` | `202401110002@mitaoe.ac.in` |
| Mansi Harish Somani | `202401110005` | `202401110005@mitaoe.ac.in` |

*Project Guide:* Mrs. Anita Shingade (`anita.shingade@mitaoe.ac.in`), Department of CSE (AI & ML), MIT Academy of Engineering, Pune.

---

## 8. Repository Structure

```text
├── README.md · EXECUTION_GUIDE.md · DATASET_AND_LINKS.md · requirements.txt · index.html
├── kvevict/           core Python package (12 modules)
├── scripts/           offline compiler, dashboard / visualizer builders, exam demo
├── notebooks/         executed Colab notebooks (Run 1, Run 2)
├── outputs/           tables/, figures/, exam_dashboard.html, anchordecay_visualizer.html
├── paper/             final IEEE research paper (main.pdf, main.tex, references.bib, figures/)
├── presentation/      final 18-slide presentation (KV-Cache-Eviction-Presentation.pdf & .pptx)
├── docs/              project report, research spec, playbook, compendium
└── data/kv-eviction/  frozen results (44 JSONL) + artifacts
```
