"""GPU tests (report 11.4 guardrails + the five compaction tests of section 6).

Run all of them on the pinned versions and the selected model before any sweep.
"""
from __future__ import annotations

import torch
from transformers import DynamicCache

from .cache_utils import QCapture, get_layer_kv
from .config import GenCfg
from .engine import Engine
from .evictors import EvictPositionsOnce, NoOpRebuild, make_evictor
from .signals import observation_attention


def _items(prompts, seed=0):
    return [dict(prompt_ids=p, gen_seed=seed + i, evict_seed=seed + 100 + i, meta=i) for i, p in enumerate(prompts)]


@torch.no_grad()
def test_identity(model, tok, prompt_ids_list, n_new=64):
    """No eviction must equal vanilla HF generate token for token (greedy, batch 1)."""
    res = []
    for p in prompt_ids_list:
        eng = Engine(model, tok, GenCfg(temperature=0, max_new_tokens=n_new, batch_size=1), make_evictor("fullkv", None))
        ours = eng.generate(_items([p]))[0].gen_ids
        x = torch.tensor([p], device=model.device)
        ref = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=n_new, do_sample=False,
                             temperature=None, top_p=None, top_k=None)[0, len(p):].tolist()
        m = min(len(ours), len(ref))
        same = ours[:m] == ref[:m]
        res.append(same)
        print(f"identity: {'PASS' if same else 'FAIL'} ({m} tokens)")
        if not same:
            first = next(i for i in range(m) if ours[i] != ref[i])
            print("   first mismatch at", first)
    assert all(res), "identity test failed"


@torch.no_grad()
def test_rebuild_noop(model, tok, prompt_ids, n_new=96):
    """Compaction that keeps everything must not change generation at all."""
    g = GenCfg(temperature=0, max_new_tokens=n_new, batch_size=1)
    a = Engine(model, tok, g, make_evictor("fullkv", None)).generate(_items([prompt_ids]))[0].gen_ids
    b_seq = Engine(model, tok, g, NoOpRebuild(every=16)).generate(_items([prompt_ids]))[0]
    print(f"rebuild-noop: {'PASS' if a == b_seq.gen_ids else 'FAIL'} (flushes={b_seq.n_flush})")
    assert a == b_seq.gen_ids and b_seq.n_flush > 0


@torch.no_grad()
def test_batch_consistency(model, tok, prompts, n_new=48):
    """Left-padded batch vs one-by-one (bf16 kernels may diverge slightly: reported, not asserted)."""
    g = GenCfg(temperature=0, max_new_tokens=n_new, batch_size=len(prompts))
    batch = Engine(model, tok, g, make_evictor("fullkv", None)).generate(_items(prompts))
    for i, p in enumerate(prompts):
        single = Engine(model, tok, g, make_evictor("fullkv", None)).generate(_items([p]))[0].gen_ids
        bb = batch[i].gen_ids
        m = min(len(bb), len(single))
        agree = next((j for j in range(m) if bb[j] != single[j]), m)
        print(f"batch-consistency prompt {i}: identical for first {agree}/{m} tokens")


@torch.no_grad()
def test_compaction_equivalence(model32, tok, prompt_ids, evict_positions, at=40, n_new=96, atol=2e-3):
    """Physical compaction == attention masking of the same entries (fp32 model).

    Covers: middle-token removal, logical positions/RoPE preserved, causal mask over
    logical positions, next position id / cache index, and continued generation.
    """
    dev = model32.device
    g = GenCfg(temperature=0, max_new_tokens=n_new, batch_size=1)
    trace = Engine(model32, tok, g, make_evictor("fullkv", None)).generate(_items([prompt_ids]))[0].gen_ids
    P = len(prompt_ids)
    E = sorted(set(evict_positions))
    assert all(p < P + at for p in E), "evicted positions must exist at eviction time"
    # ours: forced replay with physical eviction at generated step `at`
    ev = EvictPositionsOnce(E, at=at)
    eng = Engine(model32, tok, g, ev)
    seen = {}
    eng.on_flush = lambda s, ctx, keep: seen.update(pos=torch.gather(ctx.pos, 2, keep)[0, 0].tolist(), n=ctx.n)
    it = _items([prompt_ids])
    it[0]["forced"] = trace
    s = eng.generate(it)[0]
    ours = torch.tensor(s.forced_logprobs)
    expect_pos = [p for p in range(seen["n"]) if p not in set(E)]
    assert seen["pos"] == expect_pos, "stored logical positions do not match retained entries"
    # reference: full cache, evicted keys masked through the 2-D mask
    def ref_run(mask_E: bool):
        cache = DynamicCache()
        x = torch.tensor([prompt_ids], device=dev)
        out = model32(input_ids=x, attention_mask=torch.ones_like(x), past_key_values=cache, use_cache=True)
        lps = []
        cur = P
        for gi, t in enumerate(trace):
            lp = torch.log_softmax(out.logits[0, -1].float(), -1)
            lps.append(float(lp[t]))
            if gi == len(trace) - 1:
                break
            mask = torch.ones(1, cur + 1, dtype=torch.long, device=dev)
            if mask_E and gi >= at:
                mask[0, E] = 0
            out = model32(input_ids=torch.tensor([[t]], device=dev), attention_mask=mask,
                          position_ids=torch.tensor([[cur]], device=dev), past_key_values=out.past_key_values,
                          use_cache=True, cache_position=torch.tensor([cur], device=dev))
            cur += 1
        return torch.tensor(lps)
    ref = ref_run(True)
    unmasked = ref_run(False)
    m = min(len(ours), len(ref))
    diff = (ours[:m] - ref[:m]).abs().max().item()
    sens = (unmasked[at + 1:m] - ref[at + 1:m]).abs().max().item()
    print(f"compaction-equivalence: max |dlogp| = {diff:.2e} (atol {atol}); sensitivity of reference = {sens:.2e}")
    assert sens > 10 * atol, "eviction set too weak to make the test meaningful; evict more positions"
    assert diff < atol, "compacted cache does not match masked reference"


@torch.no_grad()
def test_observation_attention(model_sdpa, model_eager, tok, prompt_ids, window=8, atol=1e-4):
    """Our A_obs (from captured post-RoPE queries + cache keys) vs eager attention weights."""
    dev = model_sdpa.device
    qc = QCapture(model_sdpa, window)
    qc.enabled = True
    x = torch.tensor([prompt_ids], device=dev)
    out = model_sdpa(input_ids=x, past_key_values=DynamicCache(), use_cache=True)
    L = model_sdpa.config.num_hidden_layers
    keys = [get_layer_kv(out.past_key_values, l)[0][0] for l in range(L)]
    n = x.shape[1]
    H = keys[0].shape[0]
    pos = torch.arange(n, device=dev).view(1, 1, -1).expand(L, H, -1)
    d = keys[0].shape[-1]
    ours = observation_attention([qc.buf[l][0] for l in range(L)], keys, pos,
                                 torch.arange(n - window, n, device=dev), d ** -0.5)
    qc.remove()
    att = model_eager(input_ids=x, output_attentions=True).attentions
    nH = att[0].shape[1]
    ref = torch.stack([a[0, :, -window:, :].float().view(H, nH // H, window, n).mean(dim=(1, 2)) for a in att])
    diff = (ours - ref).abs().max().item()
    print(f"observation-attention: max abs diff = {diff:.2e} (atol {atol})")
    assert diff < atol


@torch.no_grad()
def test_budget_cap_all(model, tok, prompts, methods, B_gen=96, n_new=320, medians=None, qcap=None, params=None):
    """Every method: cap never exceeded after any append (debug_checks asserts every step)."""
    g = GenCfg(temperature=0.6, max_new_tokens=n_new, batch_size=len(prompts), debug_checks=True)
    for m in methods:
        ev = make_evictor(m, B_gen, (params or {}).get(m, {}), medians)
        seqs = Engine(model, tok, g, ev, qcap=qcap).generate(_items(prompts))
        ok = all(s.max_n <= s.P + B_gen for s in seqs)
        fl = sum(s.n_flush for s in seqs)
        logs = {}
        for s in seqs:
            for k, v in s.estate.get("log", {}).items():
                logs[k] = logs.get(k, 0) + v
        print(f"budget-cap {m:32s}: {'PASS' if ok else 'FAIL'}  flushes={fl}  "
              f"max_gen_retained={max(s.max_n - s.P for s in seqs)}  log={logs}")
        assert ok and fl > 0
