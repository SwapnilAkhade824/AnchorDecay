"""Retention signals: observation attention, Value norms (A_i), key centroids, K-means, numeric spans."""
from __future__ import annotations

import math
import re
from typing import List, Optional

import torch


@torch.no_grad()
def observation_attention(qbuf: List[torch.Tensor], keys: List[torch.Tensor], pos: torch.Tensor,
                          q_positions: torch.Tensor, scaling: float) -> torch.Tensor:
    """A_obs = softmax(Q_obs K^T * scaling + causal mask), report section 6.

    qbuf[l]: [nH, w, d] post-RoPE observation queries (one sequence)
    keys[l]: [Hkv, n, d] retained post-RoPE keys
    pos:     [L, Hkv, n] logical positions of retained entries
    q_positions: [w] logical positions of the observation queries
    Returns [L, Hkv, n]: attention averaged over the w queries and over the query
    heads of each KV group (softmax over retained keys = what the model attends to).
    """
    out = []
    for l, (q, k) in enumerate(zip(qbuf, keys)):
        nH, w, d = q.shape
        H, n, _ = k.shape
        g = nH // H                            # GQA group size: query heads sharing one KV head (12/2 = 6)
        qg = q.view(H, g, w, d).float()        # regroup queries under their KV head
        s = torch.einsum("hgwd,hnd->hgwn", qg, k.float()) * scaling   # scaled dot-product scores
        mask = pos[l][:, None, None, :] > q_positions[None, None, :, None]     # future keys
        s = s.masked_fill(mask, float("-inf"))  # causal mask: a query never sees later tokens
        a = torch.softmax(s, dim=-1).nan_to_num(0.0)
        out.append(a.mean(dim=(1, 2)))         # average over group heads and the w queries
    return torch.stack(out)


@torch.no_grad()
def value_norms(values: List[torch.Tensor]) -> torch.Tensor:
    """[L, Hkv, n] L2 norms of value vectors."""
    return torch.stack([v.float().norm(dim=-1) for v in values])


@torch.no_grad()
def aggregate_A(vn: torch.Tensor, med: torch.Tensor, mode: str = "mean") -> torch.Tensor:
    """A_i = Aggregate_{l,h}(||V_{l,h,i}|| / m_{l,h}). vn [L,H,n], med [L,H]."""
    # Divide by each (layer, head) calibration median so heads with large raw norms
    # do not dominate; clamp avoids division by zero.
    r = vn / med.clamp_min(1e-6)[..., None]
    if mode == "mean":
        return r.mean(dim=(0, 1))
    if mode == "max":
        return r.amax(dim=(0, 1))
    raise ValueError(mode)


@torch.no_grad()
def step_centroid(keys: List[torch.Tensor], phys: torch.Tensor) -> torch.Tensor:
    """Mean key of a step, per layer and KV head: [L, H, d] (float32)."""
    return torch.stack([k[:, phys, :].float().mean(dim=1) for k in keys])


def minmax(x: torch.Tensor, eps: float = 1e-8):
    """Min-max normalisation with the degenerate cases fixed in advance."""
    # Returns (normalised tensor, degenerate_flag). With 0/1 candidates or all-equal
    # values the signal carries no ranking information, so it is zeroed out.
    if x.numel() <= 1:
        return torch.zeros_like(x), True
    lo, hi = x.min(), x.max()
    if (hi - lo).abs() < eps:
        return torch.zeros_like(x), True
    return (x - lo) / (hi - lo + eps), False


@torch.no_grad()
def kmeans_reps(feat: torch.Tensor, k: int, gen: torch.Generator, iters: int = 15) -> List[int]:
    """Indices of the tokens nearest to k K-means centroids (k-means++ init).

    feat [m, f] (L2-normalised rows). We keep real entries nearest the centroids,
    not the centroids themselves (ThinKV keeps centroid keys; noted as a difference).
    """
    m = feat.shape[0]
    if k >= m:
        return list(range(m))
    x = feat.float()
    # k-means++ initialisation: first centre at random, each next centre sampled with
    # probability proportional to squared distance from the nearest existing centre.
    first = int(torch.randint(m, (1,), generator=gen))
    cents = [x[first]]
    for _ in range(1, k):
        d2 = torch.cdist(x, torch.stack(cents)).min(dim=1).values ** 2
        p = (d2 / d2.sum().clamp_min(1e-12)).cpu()
        nxt = int(torch.multinomial(p, 1, generator=gen)) if p.sum() > 0 else int(torch.randint(m, (1,), generator=gen))
        cents.append(x[nxt])
    C = torch.stack(cents)
    for _ in range(iters):
        assign = torch.cdist(x, C).argmin(dim=1)
        for j in range(k):
            sel = assign == j
            if sel.any():
                C[j] = x[sel].mean(dim=0)
    dist = torch.cdist(C, x)                       # [k, m]
    reps, taken = [], set()
    for j in range(k):
        for idx in dist[j].argsort().tolist():
            if idx not in taken:
                reps.append(idx)
                taken.add(idx)
                break
    return reps


_num_tok = re.compile(r"^\s?[0-9.,]+$")


def numeric_spans(texts: List[str]) -> List[tuple]:
    """Maximal runs of numeric tokens (Qwen tokenises digits one by one).

    Returns list of (start, end_exclusive, preceded_by_equals) relative to texts.
    """
    spans, i, n = [], 0, len(texts)
    while i < n:
        if _num_tok.match(texts[i]) and any(c.isdigit() for c in texts[i]):
            j = i
            while j + 1 < n and _num_tok.match(texts[j + 1]) and not texts[j + 1].startswith(" "):
                j += 1
            prev = "".join(texts[max(0, i - 2):i])
            spans.append((i, j + 1, "=" in prev))
            i = j + 1
        else:
            i += 1
    return spans
