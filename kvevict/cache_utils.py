"""Version-tolerant access to Hugging Face DynamicCache, and observation-query capture.

HF stores keys AFTER RoPE, so gathering entries keeps their original positions.
Logical position (used for RoPE) and physical cache index are tracked separately
by the engine; nothing here assumes they are equal.
"""
from __future__ import annotations

from functools import partial

import torch
from transformers import DynamicCache


def get_layer_kv(cache, l):
    """Return (keys, values) tensors [B, Hkv, T, d] of layer `l`, for old and new HF APIs."""
    if hasattr(cache, "layers"):              # transformers >= 4.56
        lay = cache.layers[l]
        return lay.keys, lay.values
    return cache.key_cache[l], cache.value_cache[l]   # older API


def build_cache(ks, vs):
    """Create a fresh DynamicCache from per-layer compacted K/V tensors (after eviction)."""
    c = DynamicCache()
    for l, (k, v) in enumerate(zip(ks, vs)):
        c.update(k, v, l)
    return c


def _rotate_half(x):
    # Standard RoPE helper: (x1, x2) -> (-x2, x1); combined with cos/sin it rotates
    # each pair of dimensions by the position-dependent angle.
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class QCapture:
    """Ring buffer of the post-RoPE queries of the last `window` tokens, per layer.

    SDPA does not return attention weights, so observation attention is recomputed
    at flush time from these queries and the retained keys (report section 6).
    Implemented as a forward-pre-hook on each attention module; recomputes q_proj
    (+ q_norm for Qwen3) and applies RoPE with the position embeddings the model
    itself passes (i.e. logical positions).
    """

    def __init__(self, model, window: int = 8):
        self.window = window
        self.enabled = False
        self.buf = {}
        self.handles = []
        layers = model.model.layers
        self.n_layers = len(layers)
        for l, layer in enumerate(layers):
            h = layer.self_attn.register_forward_pre_hook(partial(self._hook, l), with_kwargs=True)
            self.handles.append(h)

    def reset(self):
        self.buf = {}

    def remove(self):
        for h in self.handles:
            h.remove()

    @torch.no_grad()
    def _hook(self, l, module, args, kwargs):
        if not self.enabled:                  # only evictors that need attention turn this on
            return None
        # The hook sees the attention module's inputs: hidden states + (cos, sin)
        # rotary embeddings computed by the model from the LOGICAL position ids.
        hs = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
        pe = kwargs.get("position_embeddings", None)
        if pe is None and len(args) > 1:
            pe = args[1]
        cos, sin = pe
        B, q_len, _ = hs.shape
        w = min(self.window, q_len)            # prefill passes many tokens; keep only the last w
        hs = hs[:, -w:, :]
        hd = module.head_dim
        # Re-run the query projection (cheap) to obtain Q exactly as attention would.
        q = module.q_proj(hs).view(B, w, -1, hd)
        if hasattr(module, "q_norm"):          # Qwen3-style query norm, absent in Qwen2
            q = module.q_norm(q)
        q = q.transpose(1, 2)                                   # [B, nH, w, d]
        c = cos[:, -w:, :].unsqueeze(1)
        s = sin[:, -w:, :].unsqueeze(1)
        q = q * c + _rotate_half(q) * s        # apply RoPE -> post-RoPE queries, matching cached keys
        old = self.buf.get(l)
        if old is None or old.shape[0] != B:   # new batch (or batch shrank): restart the ring buffer
            new = q
        else:
            new = torch.cat([old, q], dim=2)
        self.buf[l] = new[:, :, -self.window:, :].contiguous()  # keep only the newest `window` queries
        return None

    def select_rows(self, rows: torch.Tensor):
        for l in list(self.buf.keys()):
            self.buf[l] = self.buf[l].index_select(0, rows)
