# KV Cache Eviction for Reasoning Models: Pre-Implementation Research Report

*Working name: AnchorDecay (rename pending: two unrelated papers already use "AnchorKV") | Team of 3 | Compute: Google Colab only | Prepared 19 Nov 2026, revised after review*

**How to read this report.** Claims are tagged **\[verified\]** when we checked them against the paper's own page, and **\[unverified\]** when they come only from the Gemini-generated dossier and must be checked before citing. Time estimates and compute figures are our own rough estimates, to be replaced by measurements in Week 1.

**Revision note.** This version resolves five issues raised in review: (1) per-head versus shared-mask PromptRandom baselines and storage-matched budget accounting (sections 6, 10, 11.3, 11.3c); (2) an explicit demotion candidate pool that includes Tier-1 steps from earlier flushes (section 6); (3) a defined anchor-selection score across layers and KV heads (section 6); (4) a check-before-append trigger, replacing the contradictory flush rule (sections 6 and 11.3c); (5) a hierarchical statistical protocol with problems as the sampling unit (sections 11.1 and 11.3). Items marked *proposed* are our implementation choices, to be validated in the pilot; they are not established formulas.

**Revision note 2.** A second review round adds six fixes: (1) one canonical budget unit, token positions, converted to slots and bytes only for reporting (6, 11.3c); (2) an explicit way to compute observation attention outside SDPA (6); (3) separate logical positions and physical cache indices (6); (4) a recency window in the native Random Attention baseline (3.1, 11.3); (5) a fixed reference for Value-norm normalization, so it does not depend on our own eviction history (6, 11.2); (6) a priority rule for Tier-2 anchor eviction and ineligibility of short steps (6).

## 1. Summary

Long chain-of-thought (CoT) reasoning makes the key-value (KV) cache of a language model grow until it dominates GPU memory. Eviction methods keep only part of the cache. Recent work disagrees on what matters: smart scoring methods such as R-KV and ThinKV report near-lossless accuracy at small budgets, while Random Attention reports that, once the prompt is protected, random eviction matches them. Our project asks **where retention signals actually matter during reasoning, and whether keeping a few high-Value anchor tokens from a demoted reasoning step beats deleting the step outright**. We will answer this with a controlled study on small open models, run entirely on Colab, and a minimal method built from the pieces that the pilots support.

## 2. Background

- During generation, a transformer stores a key and a value vector for every past token in every layer. This KV cache grows linearly with sequence length.
- Reasoning models produce thousands of CoT tokens per problem, so the cache of one request can rival the weights in size.
- **Eviction** discards some entries to stay within a fixed budget B. The risk is silent accuracy loss: a dropped token can break an equation or a variable binding.
- Production engines mostly avoid lossy eviction and use architectural sharing (GQA/MLA), quantization and offloading first, because eviction interacts badly with FlashAttention, paged memory and prefix caching. Our scope is single-request reasoning, where the decode cache dwarfs the prompt.

## 3. Research done (literature)

### 3.1 Papers we verified

| Paper | What it does | Relevance |
| --- | --- | --- |
| R-KV (Cai et al., arXiv:2505.24133) **\[verified\]** | Periodic decode-time eviction scoring tokens by observation attention and pairwise key redundancy | Primary baseline; token-level |
| ThinKV (Ramachandran et al., ICLR 2026, arXiv:2510.01290) **\[verified\]** | Classifies reasoning into thought types by attention sparsity; hybrid quantization and eviction; at each transition thought, shrinks earlier 128-token segments along a retention schedule of 64, 32, 16, 8 and 4 tokens, keeping representative entries chosen by K-means on post-RoPE keys (centroid keys and their values); extended PagedAttention kernel; near-lossless with under 5% of the cache on R1-Distill, GPT-OSS and AceReason | Closest prior work: already studies progressive segment demotion and representative-entry retention; primary competitor, and its K-means retention must be a selection baseline |
| Random Attention (Wang et al., Salesforce, arXiv:2609.03430) **\[verified\]** | Pins the prompt, evicts all other tokens uniformly at random per head, no scoring; the official implementation also keeps a short recency window **\[unverified: reported in review, confirm window size and budget handling in the official code\]** | Mandatory baseline (PromptRandom); main challenge to scoring methods |
| StepKV (Feng et al., arXiv:2609.22158, submitted 26 Aug 2026) **\[verified\]** | Treats reasoning steps as retention units; combines step utility with token saliency; evaluated on multi-hop QA and web-reasoning agents | Step-level competitor in agent settings; the name must not be reused |
| AnchorKV (arXiv:2608.02901) and AnchorKV (arXiv:2606.17872) **\[verified\]** | Two unrelated papers: anchor-residual compression, and safety-aware compression | Name collision; we will rename |

### 3.1b Additional related research (checked against the papers' own pages)

| Paper | What it does | Overlap and difference with our project |
| --- | --- | --- |
| TAM, Thought-Aware KV Cache Compaction (Liu et al., arXiv:2608.12331, submitted 1 Jun 2026; the EMNLP Findings 2026 venue is not confirmed by us) | Thought segmentation, adaptive per-segment budgets and pivotal-token protection of high-attention reasoning anchors, using attention-matching compaction; tested on AIME 2024 and MATH-500 with Qwen3-4B | Overlaps with our segmentation, adaptive budgets and anchor idea. Differences: compaction instead of eviction, and anchors chosen by attention. We test Value-norm anchors against it, so its pivotal-token rule becomes the attention-based selector in H1. Must be cited |
| Does Accuracy Equal Evidence? (Ai, He and Guo, arXiv:2608.01631, submitted 3 Aug 2026; the EMNLP Findings 2026 venue is not confirmed by us) | Fixed-trace replay of an uncompressed trace under compressed KV states; ten token-eviction methods and one quantization method on three models; metrics are final accuracy, answer-chain consistency and perturbation faithfulness; finds accuracy can stay high while evidence degrades | Not a competing method. It motivates a secondary faithfulness evaluation next to accuracy |
| ForesightKV (Dong et al., ICML 2026, arXiv:2602.03203) | Training-based eviction: a scoring model learned from future-attention labels, then refined with reinforcement learning; AIME 2024 and 2025 on three reasoning models; compared with R-KV, SnapKV and H2O | A learned scorer versus our training-free heuristics, so a different regime. Discuss it, and run its public code as an extra baseline only if time allows |
| VaSE (Chang et al., arXiv:2606.03928) | Training-free decode-time eviction that protects large-magnitude Value states and adds stochastic eviction for diversity (variants VaSE-AttnV and VaSE-DKV); reported on Qwen3-4B and 14B at about 4x compression; evicting large-Value states is reported to cause repetitive reasoning loops. We read the abstract and summaries, not the full method; the paper states its code is at github.com/terarachang/VaSE | Closest to our Value-norm idea. It weakens any claim that Value-norm protection is new; our question is what to keep inside a demoted step. A VaSE-inspired baseline is part of the main comparison until a faithful VaSE implementation is verified |

### 3.2 Papers from the Gemini dossier (not yet verified)

ChunkKV (NeurIPS 2025), TwinKV (arXiv:2608.27128), AvoKV-E (arXiv:2610.03007), VECTOR (arXiv:2605.23258), Page-EntroKV, TriAttention, IndexCache (arXiv:2603.12201), and "Reformulating KV Eviction" (NeurIPS 2026). **\[unverified\]** Every title, author list, venue and arXiv ID must be checked. One known discrepancy: the dossier credits IntentKV (arXiv:2606.09916) to Zhao et al. at ACL 2026, while another paper's reference list gives the authors as Li, Lou and Li (2026). Treat dossier citations as leads, not facts.

### 3.3 Classic foundations

H2O, Scissorhands, StreamingLLM and SnapKV: attention-score or window-based token eviction, strong on retrieval and question answering, known to be fragile on dense multi-step reasoning.

## 4. Research outcomes (what the field has established)

1. **Redundancy-aware scoring helps reasoning decode.** R-KV reports keeping close to full-cache accuracy with about 10% of the cache by pruning repeated CoT content. **\[verified, as reported by the authors\]**
2. **Structure-aware, progressive compression can be near-lossless.** ThinKV reports under 5% of the cache with near-lossless accuracy and up to 5.8x throughput over sequential R-KV, with a kernel that reuses evicted slots without compaction. **\[verified, as reported\]**
3. **The prompt is the fragile part of the cache.** Random Attention finds that much of the gap between methods comes from whether they happened to keep the prompt; with the prompt protected, random eviction matches strong selectors on math and science at about 4x compression, and is 32-43% faster than TriAttention in vLLM because it skips scoring. **\[verified, as reported\]**
4. **Signals still matter for facts stated once.** In Random Attention's own passcode probe, random eviction almost never recovers a fact stated once and needed many compression rounds later, while R-KV recovers it in about 84% of traces (reported as 83.6%) and VaSE in roughly a third. **\[verified, as reported\]**
5. **Step-level units help agents.** StepKV reports that step-level scoring sustains accuracy at low budgets where token-level baselines degrade, on multi-hop QA and web reasoning. **\[verified, as reported\]**
6. **Value-vector magnitude may matter** (VaSE, VECTOR, AvoKV-E, per the dossier). **\[unverified\]**

## 5. Research gap

**G1. An unresolved disagreement.** Scoring papers (R-KV, ThinKV) say signals matter; Random Attention says they barely do once the prompt is pinned, yet its own passcode probe shows a regime where they do. Nobody, to our knowledge from the papers we have read, has mapped *which regimes* of reasoning tasks need a signal at all, using a benchmark designed to test it.

**G2. Binary retention.** Token-level methods fragment steps; step-level methods keep or delete a whole step. ThinKV already decays older thoughts progressively (retention schedule of 64, 32, 16, 8 and 4 tokens) and keeps representative entries chosen by K-means on post-RoPE keys, so progressive demotion itself is not open. What remains open, as far as we have found, is a controlled comparison of **what to keep from a step that is being demoted** (Value-norm, key-centroid as in ThinKV, attention, random and whole-number-span selection) versus deleting it. VaSE reportedly already protects large-Value states (unverified), so Value-norm selection alone is not new, and the assumption that high-Value-norm tokens are the useful ones is untested on math traces.

**G3. Evaluation practice.** Many results use single runs and accuracy alone. Compression can lengthen outputs and cause repetition loops, which hides real cost. Matched-budget accounting (including the decode buffer) is easy to get wrong.

**G4. Accessibility.** Most reported results use 7B+ models and custom kernels. A clean, reproducible, small-model study that others can rerun on a free GPU is useful in itself.

## 6. Our project

**Research question.** Under a fixed KV budget, when does retention signal matter for multi-step reasoning, and does graduated step demotion with Value-anchors reduce reasoning failures and loops compared with token-level, random and binary step-level baselines?

**Hypotheses (falsifiable, fixed before experiments).**

- **H1.** Inside a demoted step, keeping top-k tokens by Value norm preserves more accuracy than keeping tokens chosen by key-space clustering (ThinKV-style), attention importance or random selection, or than preserving complete numerical spans.
- **H2.** Demoting a redundant step to anchors preserves more accuracy than deleting it, under matched memory consumption and on the accuracy-versus-actual-memory frontier (see 11.3c).
- **H3.** Prompt-pinned random eviction degrades on tasks where an early-derived value is needed late, while step-aware retention does not.
- **H4.** The anchor mechanism helps when added to R-KV or PromptRandom, not only inside our own system. For PromptRandom the plug-in is applied to the shared-mask variant, since per-head masks give ragged caches; native per-head PromptRandom is reported as a comparison only.

Any hypothesis may be rejected; reporting that outcome is a valid result.

**Method overview (four states).** PINNED (the problem statement, never evicted) → BUFFER (newest generated tokens, kept intact; B\_buf = min(128, B\_gen)) → TIER 1 ATOMIC (completed steps kept whole) → TIER 2 ANCHOR (old or redundant steps longer than k reduced to k = 2 to 4 tokens with the highest aggregated Value-norm score A\_i, defined below) → EVICTED.

**Algorithm sketch.**

1. Prefill: tag the problem as PINNED.
2. Decode normally; append tokens to the buffer.
3. **Trigger (check before append).** Before appending a generated token that would make the generated cache (buffer, Tier 1 and Tier 2) exceed B\_gen, run the flush and eviction procedure, and append the token only once enough capacity is available. The cap is therefore never exceeded, not even temporarily. The flush splits the flushed tokens into steps at semantic and mathematical boundaries (newline, "Wait", "Step", "Therefore", equation ends). A segment still unfinished at the flush carries over into the next flush, stays in the buffer and counts toward the budget. A maximum-length fallback split (16 to 64 tokens, to be tuned) is used only when no boundary appears, and every fallback split is logged separately. Segmentation precision, recall and F1 are measured against manual annotation, and segments are not called atomic until that check passes.
4. **Candidate pool.** At generation time t the pool is C\_t = all completed steps currently held in Tier 1: the steps completed by this flush plus every Tier-1 step retained from earlier flushes. Older steps are reconsidered at every flush, so no step is protected merely because it came from a previous flush. The unfinished carry-over segment is not a candidate, and steps already demoted to Tier 2 are not rescored (only their anchors can be evicted, step 6).
5. Score every step in C\_t with three normalized signals: observation attention from the last 8 generated tokens at time t, the peak aggregated Value-norm score of the step (A\_i, below), and step-level key redundancy against all newer completed steps already observed by time t (similarity of mean key centroids). A step's mean key centroid is computed once, when the step is completed, and stored, so it stays available as a comparison target after that step is demoted. Future tokens are never used. A step with no newer completed step has raw redundancy 0. **Eligibility:** a completed step of length k or less cannot be compressed to k tokens, so it is ineligible for anchor demotion and is not in C\_t; its tokens join the Tier-2 anchor pool directly (our reading of the review's rule) and are subject to the anchor-eviction priority in step 6.
6. While the cache would still exceed B\_gen after making room for the incoming token: demote the lowest-scoring step in C\_t to its top-k anchors and remove it from C\_t. Scores are computed once per flush and steps are demoted in ascending order of U. If C\_t is empty and the cache is still over budget, evict anchors one at a time by priority: the anchor with the lowest A\_i goes first (A\_i is stored when a token becomes an anchor), ties are broken by original token age (oldest first), and the loop repeats until the budget is met. This rule is tested against plain oldest-first anchor eviction in the pilot. If capacity is still insufficient, the run is logged as infeasible for that budget.
7. Pool scores across query heads, KV heads and layers into one token-position retention mask shared by every layer, so all layers keep the same positions and the same cache length. Per-layer or per-KV-head masks are a later variant, since they give ragged cache lengths. **This differs from Random Attention, which evicts independently per head.** Its explanation for why random eviction works is reported to rest partly on redundancy across attention heads **\[unverified: confirm in the paper before citing\]**, and one global mask removes that head-level diversity. The difference is not necessarily a flaw, but it is a confound, so the evaluation carries two PromptRandom baselines (native per-head and shared-mask) at an identical slot budget (see 11.3 and 11.3c).

**Proposed step score (to be tuned on the train split only).** For candidate step S\_k in the candidate pool C\_t:

```latex
U_k = \lambda_a \hat{I}_k + \lambda_v \hat{V}_k - \lambda_r \hat{R}_k
```

Here I\_k is the mean attention from the 8-token observation window to the keys in S\_k (computed as specified in the observation-attention paragraph below), V\_k is the maximum of the aggregated Value-norm score A\_i over tokens in S\_k (defined below), and R\_k is the maximum cosine similarity between the mean key of S\_k and the mean key of any newer step. The hats mean min-max normalization across the steps in C\_t at that flush, never using future tokens. Degenerate cases are defined in advance: a small epsilon is added to the denominator; if all candidate values are equal, the normalized value is 0; with a single candidate step, its normalized signals are 0 and the demotion loop falls back to oldest-first. Every degenerate case is logged. For redundancy we test post-RoPE keys and, where the architecture exposes them, pre-RoPE keys, because cosine similarity of post-RoPE keys mixes position with content. Attention and key signals are first computed per KV head group, then averaged across heads and layers to give one score per step, so a single mask can be applied to every layer; the Value signal uses the aggregation A\_i defined next. The step with the lowest U\_k is demoted first. The normalization and signal directions are our proposal, to be validated in the pilot, not assumed.

**Anchor-selection score (proposed).** One shared mask needs one score per token position, but each position has a different Value vector in every layer l, every KV head h and every head dimension. For position i we define

```latex
A_i = \operatorname{Aggregate}_{l,h}\left(\frac{\|V_{l,h,i}\|_2}{m_{l,h}}\right)
```

where m\_{l,h} is a reference median Value L2 norm for that layer and KV head. It puts layers and heads on a common scale. A median taken over the tokens retained at time t would be path-dependent: if earlier decisions removed many high-Value tokens, later medians come from a different population, so our own evictions would change the selection rule. We therefore compare two references in the pilot:

- **Method A (fixed calibration):** medians measured once per model from uncompressed FullKV traces on the train split, then frozen.
- **Method B (current pool):** the median over the uncompressed candidate pool (Tier-1 steps) and the active buffer, computed before each eviction operation. Tier-2 anchors are excluded; this reduces but does not remove dependence on eviction history, because demoted steps leave the pool.

Method A is the provisional default because it is path-independent (our choice, to be confirmed by the pilot). The reference is fixed at code freeze and is never changed silently between experiments. Min-max normalization within the demoted step remains a further alternative to test. Aggregate is the **mean** over l and h by default, and **maximum** over l and h is tested against it as a pilot ablation. Inside a demoted step, the k positions with the highest A\_i are kept. The same A\_i feeds the peak-Value term V\_k, so both roles of Value norm use one definition. This is a proposed implementation choice, not an established optimal formula; it is written out so that two people implementing this report build the same algorithm.

**Observation attention (implementation).** PyTorch's scaled\_dot\_product\_attention returns the attention output, not the attention-weight matrix, so I\_k cannot be read out of SDPA. We compute it separately, only at flush time:

```latex
A_{obs} = \operatorname{softmax}\left(\frac{Q_{obs} K^{\top}}{\sqrt{d_h}} + \text{mask}\right)
```

Q\_obs holds the post-RoPE queries of the last 8 generated tokens at each layer, kept in a small ring buffer filled during decoding (for example by a hook on the attention module), and K is the retained key cache of that layer. Query heads are grouped onto their KV head for grouped-query attention. The mask and positions follow the model's own conventions: causal masking is applied with logical positions (see the implementation note), and the softmax runs over the retained keys, the same set the model attends to. Attention is then averaged over the 8 queries, averaged over the positions of each step, averaged over the query heads of each KV group, and averaged across heads and layers. We validate the routine against eager-attention weights from the same model on a small input, and measure its added time and memory per flush, reported with the GPU type.

**Implementation note.** Hugging Face stores keys after rotary position embedding, so slicing the cache keeps original positions. Logical token position and physical cache index are separate concepts and are never treated as interchangeable. The logical position is the original position used for positional encoding; the physical index is where a retained entry sits in the compacted tensor. We track the original logical position of every retained entry in a tensor next to the compacted cache, and keep retained entries in ascending logical order when compacting. For a new token, position ids count total tokens seen so far (logical), while its cache insertion index is the end of the compacted cache (physical). The meaning of `cache_position` in Hugging Face depends on the cache implementation, so we do not assume it; we check on the selected model and the pinned Transformers version that rotary embeddings, the attention mask and cache insertion each receive the right kind of position. An identity test (no eviction must match vanilla generation) guards this. Hugging Face's DynamicCache.crop() only truncates from the end, as far as we know, so we write our own tensor-level selection and compaction. Five compaction tests: middle-token removal removes only the selected positions; the stored logical positions match the retained entries and RoPE positions are preserved; causal masking, built from logical positions, leaves every retained past entry visible and future entries masked; the next token's position id and cache index come out as specified above; and generation continues correctly after compaction.

## 7. What it solves and how

| Gap | Mechanism | Evidence we will produce |
| --- | --- | --- |
| G1 disagreement | A stated-once benchmark plus matched baselines (PromptRandom, R-KV, ours) at several budgets | Regime map: where random fails and signals help |
| G2 binary retention | Tier-2 anchors versus deletion; V-norm versus key-centroid, attention, random and numerical-span selection | Ablations isolating H1 and H2 at identical seeds |
| G3 evaluation | Multiple seeds, hierarchical bootstrap confidence intervals, loop rate, output-length inflation, strict budget-cap test | Honest tables and plots |
| G4 accessibility | 1.5B-class models, Colab-only, resumable runs, public logs | Reproducible repo |

## 8. Drawbacks and risks

- **Architecture confound.** Our shared mask differs from per-head Random Attention. Without the two PromptRandom variants at an equal storage budget, any gap or tie could come from the mask architecture instead of the method.
- **We may tie PromptRandom.** If random eviction matches us on math accuracy, the contribution rests on H3 and the failure analysis. This is the largest risk.
- **Value-norm assumption.** High-norm tokens may be punctuation or arbitrary tokens rather than numerical results. A pilot probe tests this early; if it fails, H1 is rejected and the paper becomes a negative-result study.
- **Overlap with ThinKV and StepKV.** Step units and progressive decay are not new. Our claim must stay narrow.
- **Segmentation brittleness.** Heuristic step boundaries may split equations; the length bounds and the 16-64 token limit can contradict "atomic".
- **Systems scope.** We use a Hugging Face loop with SDPA attention, not a kernel. We make no FlashAttention or vLLM claims, and any page-reclamation figure is a simulation.
- **Single-request scope.** Lossy eviction conflicts with prefix caching and multi-turn reuse.
- **Small models and subsets.** Results on 1.5B-class models and test subsets may not transfer to larger models.
- **Noisy timing.** Colab GPUs are shared; we report peak memory as the reliable metric and timing only with the GPU type stated.
- **Hyperparameters** (lambda weights, k, buffer size) must be tuned on a train split only.

## 9. Novelty

**What we do not claim:** step-level units (StepKV, ThinKV, ChunkKV), progressive decay and K-means representative-entry retention (ThinKV), thought segmentation with adaptive budgets and pivotal-token protection (TAM), prompt pinning (Random Attention), redundancy pruning (R-KV), GQA-aligned pooling, or Value-norm weighting in general (VaSE and others, **\[unverified\]**).

**What we do claim, if the pilots support it:**

1. A **controlled regime study** with a purpose-built benchmark of delayed derived-value dependencies (varying information type, delay, dependency and repetition). It goes beyond the single passcode probe in Random Attention to map where selection signals matter for math-style reasoning.
2. An **isolated test of demotion versus deletion with Value-anchors**, and of Value-norm selection against ThinKV-style key-clustering, attention, random and numerical-span selection, including as a plug-in to R-KV and PromptRandom.
3. A **stricter evaluation protocol** (seeds, loop rate, length inflation, budget-cap tests) for reasoning eviction.

**Honest assessment:** moderate novelty, with value in the study design as much as the method. The two-sentence pitch we can defend today: *"Existing evictors disagree on whether retention signals matter for reasoning. We map the regimes where they do, and test whether collapsing completed steps to a few high-Value anchors, rather than deleting them, recovers the accuracy that random and token-level eviction lose."*

## 10. Feasibility

**Technical.** Feasible. The core is Python and PyTorch: a custom decode loop around a Hugging Face model, cache slicing, graders and logging. No training or kernel work.

**Compute (Colab).**

- Free tier: typically a T4 (about 15 GB), sessions up to 12 hours, idle timeouts, no guaranteed availability. Paid plans can give L4 or A100 and sessions up to 24 hours, billed in compute units (reported around $9.99 per 100 units; a T4 burns roughly 1.2-1.8 units per hour). Check Colab's current page before buying.
- A T4 cannot run FlashAttention-2 and a 7B model in fp16 will not fit, so the primary model is **DeepSeek-R1-Distill-Qwen-1.5B**, with a second small model (for example Qwen3-1.7B) for generality. A 7B run on a paid A100 is an optional extra.
- Rough estimate: a 100-problem sweep of one method and one budget takes about 1-2 T4-hours. Five methods x three budgets x three seeds is on the order of 60-100 T4-hours before ablations, split across three team members' own accounts. If pilot seed variance forces more than three seeds, cost scales with the seed count, so extra seeds are reserved for the headline comparisons. Replace with measured speed in Week 1.

**Data.** GSM8K (100-200 test problems), a MATH-500 subset (about 100), a small train split for tuning, and a programmatically generated stated-once set. All public or self-generated.

**Team.** Three roles: (A) benchmarks, graders, statistics and failure analysis; (B) model stack, baselines, timing and memory; (C) segmenter, method and ablations.

**Go/no-go gates.**

- Gate 1 (end of reproduction): the algorithms are verified (identity and budget tests pass, each baseline behaves as its paper describes) and differences from published numbers are explained. Exact reproduction needs the same model, data, settings and code; on a 1.5B model we aim for method replication, checking that the qualitative trends transfer, not matching headline figures.
- Gate 2 (end of pilots): at least one hypothesis shows signal. If none do, pivot to the evaluation-study paper.
- Gate 3 (before full sweeps): identity and budget-cap tests pass.

## 11. Implementation plan

### 11.1 Repository and Colab workflow

```
kv-eviction/
  configs/        # models, budgets, seeds
  src/cache/      # base_evictor.py, prompt_random.py, rkv.py, anchor_decay.py, segmenter.py
  src/eval/       # datasets.py, graders.py, loop_detector.py, stated_once.py, runner.py
  src/analysis/   # tables.py, plots.py
  tests/          # test_identity.py, test_budget_cap.py, test_segmenter.py
  notebooks/      # 00_setup, 01_fullkv, 02_vnorm_probe, 03_run_sweep, 04_analysis (CPU)
  results/        # per-sample .jsonl (synced to Google Drive)
```

Code lives in GitHub; notebooks stay thin. Every run is resumable and shardable: one result line per problem, one output file per member (no write clashes), separate per-problem generation and eviction seeds, each derived from problem id, seed index and global seed, Drive mounted for persistence, package versions pinned in the setup cell. Analysis runs on a free CPU runtime.

### 11.2 Phases

| Phase | Work | Deliverable |
| --- | --- | --- |
| 0. Lock scope | Read R-KV, ThinKV, Random Attention, StepKV in full; verify all citations; rename; write hypotheses | Verified bibliography, frozen hypotheses |
| 1. Reproduce | Load model, FullKV accuracy on GSM8K, implement PromptRandom (native per-head and shared-mask variants) and R-KV, identity test, budget-cap test | Gate 1 report |
| 2. Pilots | Value-norm probe on 50+ traces, including the calibration medians for Method A and the Method A versus Method B comparison; anchor-eviction priority versus oldest-first; observation-attention validation and timing; segmenter quality check; build the stated-once set; failure taxonomy of 100 cases | Gate 2 decision |
| 3. Method | Modular implementation of atomic steps, redundancy-triggered demotion, anchor selection; tune on train split only | Working method, unit tests |
| 4. Sweeps | All methods x budgets x 3+ seeds on the benchmarks (final seed count set from pilot variance, see 11.3) | Complete .jsonl logs |
| 5. Ablations | Anchors vs deletion; V-norm vs key-centroid, attention, random and numerical-span selection; redundancy term on or off; Value aggregation across layers and heads (mean versus max); normalization reference (Method A versus B); anchor-eviction priority versus oldest-first; prompt pinning on or off; plug-in to R-KV and PromptRandom | Ablation table |
| 6. Analysis and writing | Figures, failure analysis, limitations, paper draft, code and log release | Paper and repository |

### 11.3 Evaluation protocol (fixed before running)

- **Models:** R-KV-compatible small reasoning models as above.
- **Benchmarks:** GSM8K, MATH-500 subset, stated-once diagnostic set, and a short retrieval sanity check.
- **Budgets:** one accounting rule for every method, defined in 11.3c: B\_total = B\_prompt + B\_gen, written in token positions and converted to KV slots and bytes (11.3c) for reporting and for matching per-head baselines. B\_gen is set as a fraction of the median FullKV trace length (for example about 12%, 25% and 50%) after measuring the trace-length distribution. The primary comparison is a fixed generated-cache budget with the actual total memory (prompt included) reported, as defined in 11.3c. A unit test counts every stored slot after every append, including the buffer, and checks it against the converted budget.
- **Baselines:** FullKV, PromptRandom in two variants (native per-KV-head, reproducing the published method including its recency window, with the window size and budget handling taken from the official code; and shared-mask, kept as a separate control with the same retention architecture as ours and, to isolate the mask architecture, the same prompt pin and recency window) at an identical converted storage budget, R-KV in its original configuration and in an explicitly prompt-pinned configuration, a ThinKV-inspired K-means baseline (its K-means selection and 64, 32, 16, 8, 4 schedule adapted to our shared Hugging Face cache manager; none of its quantization or PagedAttention kernel is reproduced, and the name ThinKV is used only if the authors' full implementation is run; we found no public code, so check), a VaSE-inspired baseline in the main comparison (named VaSE only after we read the full paper and official code, extract the exact eviction rule, stochasticity mechanism and original budget and scoring configuration, and verify our implementation), and ChunkKV and SnapKV if time allows. For each baseline we record whether its published mask is per-head or shared (check each paper's code). In every method the same problem and chat instructions are protected, the same budget is available (prompt, buffer and retained entries all counted), and the model, tokenizer and decoding settings are identical.
- **Decoding:** sampling at the model's recommended temperature with a hard `max_new_tokens`, at least three generation seeds, plus eviction seeds for stochastic evictors (see Statistics). Greedy decoding is avoided because R1-style models loop under it even with full cache, as far as we know.
- **Metrics:** accuracy at matched budget; loop or non-termination rate; generated-length inflation versus FullKV; peak KV memory; time per output token with the GPU type reported. Secondary: a fixed-trace replay on a small subset, measuring answer-chain consistency and perturbation faithfulness as in Ai et al., because accuracy alone can hide lost evidence.
- **Statistics (hierarchical):** problems and seeds are not interchangeable independent observations. Seeds are repeated observations nested inside problems.
  1. Pair all methods on the same problem IDs (and the same generation-seed index).
  2. Repeat across multiple generation seeds and, for stochastic evictors (PromptRandom, random anchors, VaSE-style stochastic eviction), multiple eviction seeds.
  3. Primary sampling unit is the problem ID. For each problem and method, average the metric over its seeds, then take paired differences between methods per problem.
  4. Cluster bootstrap: resample problem IDs with replacement, each resampled problem bringing all its seeds. The 95% interval of the mean paired difference is the headline interval. A two-stage version that also resamples seeds within each drawn problem is reported alongside, to carry seed variance into the interval.
  5. Report per-problem results (per-problem pass rate over seeds, and counts of problems where one method wins, ties or loses) next to the aggregate intervals, plus the seed-to-seed standard deviation within problems.
  6. Three seeds are used for pilots only. The final seed count is set from the pilot's within-problem seed variance; if eviction randomness has a large effect, add seeds for the headline comparisons.

**Selection strategies compared for H1 (what to keep inside a demoted step)**

| Strategy | Purpose |
| --- | --- |
| Random tokens | Control |
| Attention-based tokens | Attention importance |
| Key-centroid selection (K-means on post-RoPE keys) | ThinKV-style representative selection |
| Value-norm selection | Our H1 hypothesis |
| Numerical-span preservation | Keeps whole numbers and expressions, since one number can span several tokenizer tokens |

### 11.3c Budget accounting, fair deletion comparison and score separation

**One canonical budget unit: token positions.** Every budget in the algorithm and in the equations below (B\_prompt, B\_gen, B\_buf, B\_T1, B\_T2, k and the 128-token buffer) is a number of token positions of the shared-mask implementation. Slots and bytes are used only for conversion and reporting, never mixed into the equations. For a model with L layers, H\_kv KV heads, head dimension d\_h and b bytes per element:

```latex
S_{position} = L \cdot H_{kv}, \qquad M_{position} = 2 \cdot L \cdot H_{kv} \cdot d_h \cdot b
```

M\_position is the storage per retained position, excluding metadata; logical-position indices, tier tags and stored centroids are reported separately as overhead. **Per-head baselines are converted into the same storage budget:** a native per-KV-head method that keeps b positions in every layer and KV head holds b x L x H\_kv slots, which equals the storage of a shared-mask method with B = b positions, and the same prompt and recency-window positions count in both. Because independently selected heads keep different positions, the number of unique positions is not the number of stored entries, so for per-head methods we also report the mean number of unique positions retained. The unit test counts stored slots after every append and checks that they never exceed the converted budget.

**One budget rule for every method.** The protected prompt counts toward real memory, and the generated cache is managed separately:

```latex
B_{total} = B_{prompt} + B_{gen}, \qquad B_{gen} = B_{buf} + B_{T1} + B_{T2}
```

For baselines, B\_gen is every retained generated token. Because prompt length varies between problems, our primary comparison is a fixed generated-cache budget (Option A): every method gets the same B\_gen for a given problem, the prompt is protected, and we report the actual total cache memory including the prompt. The claim is therefore about a generated-cache budget, not a fixed total KV budget. The buffer is B\_buf = min(128, B\_gen). Compaction runs before appending any token that would exceed B\_gen (step 3 of the algorithm), never after, so the cap holds at every step; the hard-cap test counts slots after every append, including the buffer's growth. A fixed-total-budget variant (B\_gen = B\_total - B\_prompt, with any problem whose protected prompt exceeds the budget marked infeasible) is a later robustness check.

**H2 needs matched memory.** Keeping three anchors costs three entries that a deletion policy does not spend, so equal caps do not mean equal memory use. We run two comparisons and report both where compute allows:

1. Matched memory: when the deletion policy removes a step, it hands the freed positions to the next eligible tokens, so both policies hold the same number of entries at every step.
2. Memory-performance curves: each policy keeps its natural cache size, and we plot accuracy against actual memory used and compare the Pareto curves.

Anchor demotion is not called better if it only wins by being allowed to keep more entries.

**Value norm plays two roles, so we separate them.** Both use the aggregated score A\_i from section 6. It can decide which step is demoted (through the step score) and which tokens survive inside it (anchor selection). We run two ablation families:

1. Hold the demotion decision fixed and vary only anchor selection (the five strategies above).
2. Hold anchor selection fixed and vary the step-scoring policy (for example lambda\_v = 0, attention only, redundancy only, full score).

This shows whether gains come from Value-important steps or Value-important tokens.

**Equal position allowance for every anchor-selection strategy.** Each strategy keeps exactly the same number of token positions per demoted step (k). Numerical-span preservation picks complete spans inside that allowance; a span that does not fit in the remaining positions is skipped, and the next-best span that fits is tried. Positions that stay unfilled are reported and never replaced by extra memory, so H1 compares strategies at identical cost.

### 11.3b Stated-once benchmark (design)

Problems where the model must derive an intermediate value early, then perform long unrelated work, then use that value in the final answer. The value is not in the prompt, so prompt pinning cannot protect it. We vary four dimensions: information type (a stated fact versus a derived numerical result), delay (short, medium and long reasoning gaps), dependency (independent versus dependent later calculations) and repetition (value mentioned once versus repeated later). Random Attention's passcode probe and StepKV's delayed-observation analysis already show that delayed retrieval matters, so our contribution is a systematic study of delayed derived-value dependencies in math reasoning, not delayed retrieval itself. This is validated in the pilot before it is trusted.

### 11.4 Engineering guardrails

1. **Identity test first:** with no eviction, outputs must match vanilla generation token for token (or within a small logit tolerance).
2. **No test-set tuning.** Hyperparameters are chosen on a separate train split.
3. **Per-sample checkpointing** with resume on restart.
4. **Code freeze** before the full sweeps; tag the exact commit used.
5. **Pin library versions.** The Hugging Face cache API has changed between versions, and the logical-position and observation-attention checks in section 6 are re-run on the pinned versions and the selected model.
6. **Claim discipline:** nothing in the paper that was not measured.

### 11.5 Corrections to the Gemini dossier before we rely on it

- Replace greedy decoding with sampling and multiple seeds.
- Replace claims of "0 ms overhead", "about 50% less overhead than R-KV" and "0% union bloat" with measured numbers or remove them.
- Make budgets fit trace lengths per benchmark.
- Add ThinKV, StepKV and both AnchorKV papers to related work, and fix the IntentKV authorship.
- Drop FlashAttention-2 and vLLM compatibility claims for the Colab implementation. R-KV's headline figures appear to differ between its arXiv and NeurIPS versions (for example the budget quoted for the 105% result), so cite each number with its version, model and dataset only after checking the tables.

## 12. Next step

Build the Colab setup notebook and the generation loop with a pluggable evictor interface, then pass the identity and budget-cap tests (Phase 1) before writing any AnchorDecay-specific code.

## 13. References (verified entries only)

- Cai et al. R-KV: Redundancy-aware KV Cache Compression for Reasoning Models. arXiv:2505.24133.
- Ramachandran et al. ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models. ICLR 2026; arXiv:2510.01290.
- Wang et al. Random Attention: Rethinking KV Cache Eviction for Efficient Reasoning. arXiv:2609.03430.
- Feng et al. StepKV: Step-Aware KV Cache Compression for LLM Agents. arXiv:2609.22158.
- AnchorKV: Anchor-Residual KV Cache Compression. arXiv:2608.02901.
- Ni and Lao. AnchorKV: Safety-Aware KV Cache Compression via Soft Penalty with a Refusal Anchor. arXiv:2606.17872.
- Foundations to cite after checking: H2O, Scissorhands, StreamingLLM, SnapKV (arXiv:2404.14469), ChunkKV.
