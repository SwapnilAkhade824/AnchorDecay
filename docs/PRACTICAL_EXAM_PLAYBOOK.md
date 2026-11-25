# AnchorDecay — Practical Exam & Viva Playbook

Use this playbook on exam day to deliver a crisp presentation, run a foolproof zero-GPU live demo, and answer professor viva questions with exact, verified evidence.

---

## 1. The 60-Second Elevator Pitch (Memorize This)

> "Our project, **AnchorDecay**, investigates KV-cache memory compression for multi-step reasoning LLMs using `DeepSeek-R1-Distill-Qwen-1.5B`. Long chain-of-thought traces grow the KV cache at 28 KiB per token position. Token-level eviction fragments math steps, while deleting entire steps erases intermediate values needed later.
>
> AnchorDecay introduces a **four-state progressive demotion policy** — keeping the prompt **PINNED**, the recent window in a **BUFFER**, completed reasoning steps in **TIER 1**, and progressively demoting low-utility older steps into **TIER 2** by retaining only their top-3 normalized Value-norm **anchors** under a strict check-before-append budget.
>
> We built a custom RoPE-safe batched decoding engine (`kvevict`), passed all numerical and budget-cap tests, and evaluated it across 17,469 frozen runs on GSM8K and a delayed-dependency benchmark (`Stated-Once`). Our findings are honest and diagnostic: on GSM8K, per-head `PromptRandom Native` (`70.0%`) beats AnchorDecay (`60.2%`) because Value-norm over-selects words (`93.5%`) over digits (`3.7%`). However, on the exact regime AnchorDecay was designed for — **Stated-Once `derived`** tasks where a mid-trace computed value must survive long distractors — AnchorDecay is the **#1 compressed method (`53.3%`)**, beating whole-step deletion (`40.0%`) by a **statistically significant +13.33 percentage points** (`95% CI [+5.0, +21.7]`)."

---

## 2. 10-Slide Presentation Flow (Mapped to Compiled Figures)

| Slide | Title | Key Talking Points | Visual to Embed |
|---|---|---|---|
| **1** | Title & Team | AnchorDecay: Progressive KV-Cache Demotion for Reasoning Models; MITAOE Pune; Team & Guide. | Architecture badge |
| **2** | The KV-Cache Problem | Autoregressive decoding stores $K,V$ per token: $2 L T H_{\text{kv}} d_h b = 28.0\text{ KiB/pos}$. CoT traces hit 1,366–2,500+ tokens. | Memory formula |
| **3** | The Eviction Trade-Off | Token-level pruning fragments math; whole-step deletion loses early computed values. | Whiteboard analogy |
| **4** | AnchorDecay 4-State Design | `PINNED` → `BUFFER` → `TIER 1 (Full Steps)` → `TIER 2 (Top-k Anchors)` + $U_s$ utility & $A_i$ Value-norm equations. | 4-state diagram (Tab 1 of dashboard) |
| **5** | Engineering & Gate 1/3 Tests | Custom `kvevict` 12-module package; DynamicCache + SDPA + `QCapture`; RoPE logical-position tracking; compaction diff `6.12e-5`; strict budget caps. | Gate 1/3 PASS table |
| **6** | Run 1 → Run 2 Pivot | Original Phase 4 full matrix needed weeks of A100 compute; stopped ~40% after finishing GSM8K `B=160` (all 8 methods) & `B=336` partial; train-only AutoTune switched `lowA` → `oldest`, slashing non-termination `53.3% → 23.2%` and loops `8.8% → 2.0%`. | `outputs/figures/fig3_failure_modes_and_autotune.png` |
| **7** | GSM8K Headline Results | All 8 methods at `B=160`: `PromptRandom Native 70.0%`, `StepDelete 63.0%`, `AnchorDecay 60.2%`, `R-KV Pinned 38.2%`, `R-KV 8.5%`. Honest paired CI (`-9.83 pp` vs PromptRandom). | `outputs/figures/fig1_gsm8k_all_methods.png` |
| **8** | Stated-Once Discovery (H2/H3) | Splitting `derived` ($n=60$) vs `stated` ($n=60$): AnchorDecay wins `derived` (**53.3%**, **+13.33 pp sig. over StepDelete**, **+11.7 pp over PromptRandom at long delay**), loses `stated` because prompt is already pinned. | `outputs/figures/fig2_stated_once_regime_split.png` |
| **9** | Root-Cause Diagnostics | Value-norm probe (`93.5%` words, `3.7%` digits) explains partial Phase 5 H1 result (`Attention 69.9% > Value-norm 64.8%`); Fixed-Trace Replay confirms AnchorDecay beats StepDelete & R-KV Pinned; Python flush overhead (`0.72s` vs `0.02s`). | `outputs/figures/fig4_vnorm_probe_and_h1_ablation.png` & `fig5` / `fig6` |
| **10** | Limitations & Future Work | 1.5B model only; heuristic segmenter unvalidated; unequal eviction seeds; next step: Attention/digit-aware anchors + `oldest` eviction + CUDA flush kernel. | Summary checklist |

---

## 3. Foolproof 5-Minute Live Exam Demo Script (Zero GPU Required!)

Run these exact steps on your laptop in front of the examiner:

1. **Open the Live Cache Visualizer (2 min) — `outputs/anchordecay_visualizer.html`:**
   - Double-click it in Chrome/Edge (no server or Wi-Fi needed).
   - Pick the **simple** example and policy **AnchorDecay (oldest)**, press `Space` to play. Point out the four states (PINNED, TIER 1, TIER 2 anchors, BUFFER), the check-before-append flush, and the step-utility bars.
   - Switch the policy to **StepDelete** and then **AnchorDecay (lowA)**: show that only AnchorDecay `oldest` keeps the anchors `F`, `=`, `18` needed for the final `4 × F = 72` step.
   - Optionally switch to the real **GSM8K** example. Keys: `Space` play/pause, `←/→` step, `F` next flush, `R` reset.

2. **Open the Results Companion (1 min) — `outputs/exam_dashboard.html`:**
   - Scroll through Method → Results (GSM8K dot plot, Stated-Once derived vs stated delay chart, paired-difference forest plot) → Two runs → Why it loses on GSM8K → Examples (real traces, including an honest failure) → Viva notes.

3. **Run Live Python Verification in Terminal (2 min):**
   ```powershell
   python scripts/exam_demo.py --check
   python scripts/exam_demo.py --segment
   python scripts/exam_demo.py --summary
   ```
   - Point out: live `kvevict` CPU unit tests PASS, all **44/44 JSONL files (17,469 records)** pass integrity check with **0 mismatches**, recomputed numbers match frozen CSVs to `5.55e-17`, and the live `Segmenter` splits a real GSM8K trace into 19 steps (260 tokens → 57 Tier-2 anchors = `21.9%` footprint).

4. **Optional — Show Reproducibility (1 min):**
   ```powershell
   python scripts/compile_all_results.py
   ```
   - Demonstrates that all 8 CSV tables and 6 charts regenerate deterministically from raw frozen JSONL logs in ~12 seconds.

### 3-Member Demonstration Split *(proposed — adjust to actual contributions)*

| Member | Presents (slides) | Live demo part | Viva focus |
|---|---|---|---|
| Member 1 | 1–4: Problem, objectives, trade-off, AnchorDecay method | Visualizer | KV cache, GQA, 4 states, U_s and A_i equations (Q1–5) |
| Member 2 | 5–8: System design, verification, working demo, Run 1 → Run 2 | Terminal `exam_demo.py` | RoPE, QCapture, check-before-append, AutoTune pivot (Q6–11) |
| Member 3 | 9–12: Results, Stated-Once, diagnostics, outcomes & future scope | Dashboard | Results, bootstrap CIs, limitations, future work (Q12–20) |

---

## 4. Top 20 Professor Viva Questions & Crisp Answers

1. **What is a KV cache and why does it blow up during reasoning?**  
   During autoregressive decoding, each token's Key and Value projections at every layer are cached to avoid recomputing past tokens. Its memory scales linearly as $2 L T H_{\text{kv}} d_h b$ (`28.0 KiB/token` on our 1.5B model). Reasoning models emit 1,500–4,000+ CoT tokens, making KV memory dominate serving capacity.

2. **What is Grouped-Query Attention (GQA) in DeepSeek-R1-Distill-Qwen-1.5B?**  
   The model has `12` Query heads but only `2` Key-Value heads (`H_kv = 2`) per layer (6 query heads share each KV head), which reduces KV cache size 6× compared to standard Multi-Head Attention.

3. **Explain the 4 cache states of AnchorDecay.**  
   `PINNED` (original prompt, never evicted), `BUFFER` (recent generated tokens kept intact), `TIER 1` (completed reasoning segments retained in full), and `TIER 2` (demoted older segments compressed to top-$k=3$ anchors, evicted oldest-first if needed).

4. **How do you decide WHICH step to demote vs. WHICH tokens to keep?**  
   Two separate stages: (1) **Step demotion** ranks eligible Tier-1 steps by utility $U_s = \lambda_a \hat{I}_s + \lambda_v \hat{V}_s - \lambda_r \hat{R}_s$ (observation attention + Value evidence − Key-centroid redundancy) and demotes the lowest-$U_s$ step. (2) **Anchor selection** picks the top-$k=3$ tokens *inside* that step with highest normalized Value-norm score $A_i$.

5. **Why divide $\|V_{l,h,i}\|_2$ by calibration medians $m_{l,h}$?**  
   Different layers and KV heads have very different raw Value-norm scales (our calibration medians range from `2.97` to `25.83`). Dividing by fixed medians from 60 uncompressed training traces puts all $28 \times 2 = 56$ heads on a comparable scale before averaging.

6. **What is RoPE and why did you separate logical vs. physical positions?**  
   Rotary Positional Embeddings rotate $Q$ and $K$ according to their sequence position. When tokens are evicted and the KV tensor is physically compacted, surviving Keys still carry their original RoPE rotations. Tracking logical positions separately ensures future Queries compute exact relative distances; our fp32 compaction-equivalence test verified max $|\Delta\log p| = 6.12 \times 10^{-5}$.

7. **Why did you need `QCapture` instead of just setting `output_attentions=True`?**  
   We used PyTorch's memory-efficient `SDPA` backend, which does not materialize or return the full attention matrix. `QCapture` hooks post-RoPE Queries for the last 8 decoding steps and explicitly computes observation attention against retained Keys only at flush time (verified to max diff `8.44e-4` against eager attention).

8. **What does "check-before-append" mean?**  
   Before appending a new generated token, if `retained_gen + 1 > B_gen`, the evictor flushes the cache down to `B_gen - B_buf` *first*. This guarantees the generated-cache cap is never exceeded even temporarily (verified per-step by `debug_checks`).

9. **Why did you stop Run 1 at ~40% of Phase 4 and pivot to Run 2?**  
   The original grid (4 datasets × 3 budgets × 8 methods + full Phase 5) would have required 20–30 days of A100 runtime. Furthermore, at GSM8K `B=336`, `PromptRandom Native` already reached `84.2%` (matching FullKV!), proving `B=160` was the informative tight-budget regime. Pivoting let us fix `anchor_evict` via train AutoTune and complete Stated-Once (`B=512`) plus Fixed-Trace Replay cleanly.

10. **What was the single biggest improvement between Run 1 and Run 2?**  
    Switching `anchor_evict` from `lowA` to `oldest` using a strict train-split selection objective (`acc - 0.25*nonterm - 0.10*loop`). On GSM8K `B=160`, this raised accuracy `58.0% → 60.2%`, cut loops `8.83% → 2.00%`, slashed non-termination `53.3% → 23.2%`, and shrank mean trace length `3,021 → 1,928` tokens.

11. **Why did `lowA` anchor eviction cause 53.3% non-termination?**  
    Evicting the lowest-$A$ anchors across all Tier-2 steps tends to keep very old high-norm word tokens indefinitely while evicting newer, lower-norm anchors — causing stale context pollution and repetitive rambling. `oldest` enforces clean temporal aging of Tier-2 anchors.

12. **Did AnchorDecay beat PromptRandom Native on GSM8K? Why not?**  
    No (`60.2%` vs `70.0%`, paired diff `-9.83 pp`). Three reasons: (1) `PromptRandom Native` uses independent per-head random masks across 56 heads (broad probabilistic recall), whereas AnchorDecay uses one shared mask across all heads; (2) Value-norm over-selects words (`93.5%`) and misses digits (`3.7%`); (3) GSM8K facts are mostly already in the PINNED prompt.

13. **Then does AnchorDecay work anywhere? What did Stated-Once prove?**  
    Yes! Separating Stated-Once ($n=120$) into its two regimes reveals that on **`derived` ($n=60$)** — where the key variable `X` is *computed mid-trace* and needed after distractors — AnchorDecay is **#1 (`53.3%`)**, beating `StepDelete` (`40.0%`) by a **statistically significant `+13.33 pp`** (`95% CI [+5.00, +21.67]`) and beating `PromptRandom Native` by **`+11.7 pp` at long delay** (`36.7%` vs `25.0%`).

14. **Why did AnchorDecay lose on Stated-Once `stated` (`74.4%` vs `84.4%`)?**  
    In `stated`, `X` is explicitly written in the prompt, which is already PINNED for all methods. Spending generated-cache slots on distractor anchors yields no recall benefit and crowds out recent context.

15. **Why did unpinned R-KV collapse to 8.5% on GSM8K?**  
    Without prompt pinning, R-KV can evict crucial problem-statement tokens, causing the model to lose the question and hit `88.2%` non-termination. Adding prompt pinning (`R-KV Pinned`) lifted it to `38.2%`, still far below AnchorDecay (`60.2%`).

16. **What did your partial Phase 5 H1 selector ablation reveal?**  
    On matched $n=73$ GSM8K problems (`B=160`, `lowA`), **Attention anchors (`69.9%`)** beat **Value-norm anchors (`64.8%`)** and **Random anchors (`64.2%`)** by `+5.1 pp` — directly confirming our Phase 2 probe finding that Value-norm misses digits.

17. **What is Fixed-Trace Replay and what did it show?**  
    We teacher-forced 30 FullKV reasoning traces under each eviction policy to measure next-token distribution drift without compounding sampling divergence. AnchorDecay (`answer_logp=-0.1103`, `argmax_agree=85.39%`) ranked 2nd among compressed methods behind `PromptRandom Native` (`-0.1064`, `85.79%`) and ahead of `StepDelete` (`-0.1202`, `84.91%`) and `R-KV Pinned` (`-0.1386`, `84.54%`).

18. **Why use problem-cluster bootstrap CIs instead of treating all 600–1,200 runs as independent?**  
    Multiple seeds of the same problem are correlated. Treating runs as independent artificially shrinks confidence intervals. Resampling at the *problem* level (`n=200` GSM8K, `n=120` Stated-Once) respects the hierarchical nesting of seeds inside problems.

19. **Why is your segmenter called "heuristic" rather than "semantic"?**  
    It splits on surface cues (newlines, punctuation, discourse markers, `max_len=48`). Because `gold_boundary_after` in `segmenter_annotation.csv` was not manually annotated, we honestly report it as a heuristic segmenter, not a validated semantic parser.

20. **If you had 2 more weeks and GPU budget, what is the #1 experiment you would run?**  
    Combine Run 2's **`anchor_evict="oldest"`** with **Attention-selected (or digit-preserving hybrid) anchors** in a full matched-budget H1/H2 sweep, and vectorize the flush path in Triton/CUDA to close the `0.72 s` vs `0.02 s` latency gap.
