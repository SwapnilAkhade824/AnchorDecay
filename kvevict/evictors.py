"""Eviction policies. All budgets are token positions (report 11.3c).

Every policy: flush when appending one more token would exceed P + B_gen,
evict down to target = P + B_gen - B_buf, so every method has the same cap,
the same refill buffer and the same flush cadence.

Names ending in "_inspired" are our re-implementations from the papers' text,
NOT the authors' code (report 11.3: do not call them ThinKV / VaSE).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Optional

import torch
import torch.nn.functional as F

from .config import buffer_size
from .segmenter import Segmenter, SegmenterCfg
from .signals import (aggregate_A, kmeans_reps, minmax, numeric_spans, step_centroid)


def _log(s, key, inc=1):
    lg = s.estate.setdefault("log", defaultdict(int))
    lg[key] += inc


class Evictor:
    name = "base"
    needs_qcap = False
    per_head = False
    stochastic = False

    def __init__(self, B_gen: Optional[int] = None, B_buf_max: int = 128, recency: int = 32,
                 medians: Optional[torch.Tensor] = None, value_ref: str = "fixed", aggregate: str = "mean"):
        self.B_gen = B_gen
        self.slack = buffer_size(B_gen, B_buf_max)
        self.recency = 0 if B_gen is None else max(0, min(recency, B_gen - self.slack))
        self.medians = medians
        self.value_ref = value_ref
        self.aggregate = aggregate

    def describe(self):
        return dict(name=self.name, per_head=self.per_head, stochastic=self.stochastic,
                    B_gen=self.B_gen, B_buf=self.slack, recency=self.recency)

    def needs_flush(self, s) -> bool:
        return self.B_gen is not None and s.n + 1 > s.P + self.B_gen

    def target(self, s) -> int:
        return s.P + self.B_gen - self.slack

    def select(self, ctx) -> torch.Tensor:
        raise NotImplementedError

    # ---- shared helpers
    def A_scores(self, ctx, pool_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Aggregated Value-norm score A_i for every retained position (shared mask)."""
        vn = ctx.vnorm()
        if self.value_ref == "fixed" and self.medians is not None:
            med = self.medians.to(vn.device)
        else:
            if self.value_ref == "fixed":
                _log(ctx.s, "warn_no_calibration_medians")
            if pool_mask is None:
                pool_mask = ctx.pos_shared() >= ctx.P
            med = vn[:, :, pool_mask].median(dim=-1).values
        return aggregate_A(vn, med, self.aggregate)

    def protected_mask(self, ctx, pin_prompt=True) -> torch.Tensor:
        n = ctx.n
        prot = torch.zeros(n, dtype=torch.bool, device=ctx.eng.device)
        if pin_prompt:
            prot |= ctx.pos_shared() < ctx.P
        if self.recency > 0:
            prot[n - self.recency:] = True
        return prot

    @staticmethod
    def force_fit(ctx, present: torch.Tensor, target: int) -> torch.Tensor:
        """Infeasible budget: drop oldest non-prompt entries until the cap holds (logged)."""
        excess = int(present.sum()) - target
        if excess > 0:
            _log(ctx.s, "infeasible_flushes")
            gen_idx = ((ctx.pos_shared() >= ctx.P) & present).nonzero().squeeze(-1)
            present[gen_idx[:excess]] = False
        return present


class FullKV(Evictor):
    name = "fullkv"

    def __init__(self, **kw):
        super().__init__(B_gen=None, **{k: v for k, v in kw.items() if k != "B_gen"})

    def needs_flush(self, s):
        return False


class NoOpRebuild(Evictor):
    """Test helper: rebuilds the cache every `every` tokens but keeps everything."""
    name = "noop_rebuild"

    def __init__(self, every: int = 16, **kw):
        super().__init__(B_gen=None)
        self.every = every

    def needs_flush(self, s):
        return s.n_fed_gen > 0 and s.n_fed_gen % self.every == 0 and s.estate.get("last") != s.n_fed_gen

    def target(self, s):
        return s.n

    def select(self, ctx):
        ctx.s.estate["last"] = ctx.s.n_fed_gen
        return torch.arange(ctx.n, device=ctx.eng.device)


class EvictPositionsOnce(Evictor):
    """Test helper: at generated step `at`, evict exactly the given logical positions."""
    name = "evict_positions_once"

    def __init__(self, positions, at: int, **kw):
        super().__init__(B_gen=None)
        self.positions, self.at = list(positions), at

    def needs_flush(self, s):
        return s.n_fed_gen == self.at and not s.estate.get("done")

    def target(self, s):
        return s.n - len(self.positions)

    def select(self, ctx):
        ctx.s.estate["done"] = True
        pos = ctx.pos_shared()
        drop = torch.zeros_like(pos, dtype=torch.bool)
        for p in self.positions:
            drop |= pos == p
        return (~drop).nonzero().squeeze(-1)


# ---------------------------------------------------------------- shared-mask scored base
class ScoredShared(Evictor):
    pin_prompt = True

    def scores(self, ctx) -> torch.Tensor:
        raise NotImplementedError

    def select(self, ctx):
        sc = self.scores(ctx)
        prot = torch.isinf(sc) & (sc > 0)
        assert int(prot.sum()) <= ctx.target, "protected set larger than budget"
        idx = sc.topk(ctx.target).indices
        return idx.sort().values


class PromptRandomShared(ScoredShared):
    """Prompt pinned + recency window + ONE random mask shared by all layers and heads."""
    name = "prompt_random_shared"
    stochastic = True

    def scores(self, ctx):
        r = torch.rand(ctx.n, generator=ctx.rng).to(ctx.eng.device)
        r[self.protected_mask(ctx)] = float("inf")
        return r


class PromptRandomNative(Evictor):
    """Random Attention style: prompt pinned, recency window, independent random choice
    per layer and per KV head. Same count per head => same slot budget as shared B.
    Recency window size must be checked against the official code (report 3.1)."""
    name = "prompt_random_native"
    per_head = True
    stochastic = True

    def select(self, ctx):
        L, H, n, P, W = ctx.L, ctx.H, ctx.n, ctx.P, self.recency
        dev = ctx.eng.device
        nc = n - P - W
        keep_c = ctx.target - P - W
        assert 0 <= keep_c <= nc
        r = torch.rand(L, H, nc, generator=ctx.rng).to(dev)
        top = r.topk(keep_c, dim=-1).indices.sort(dim=-1).values + P
        pre = torch.arange(P, device=dev).view(1, 1, -1).expand(L, H, -1)
        win = torch.arange(n - W, n, device=dev).view(1, 1, -1).expand(L, H, -1)
        return torch.cat([pre, top, win], dim=-1)


class RKV(Evictor):
    """R-KV-style (approximation; verify against github.com/Zefan-Cai/R-KV before naming it R-KV).

    score = lam * importance - (1 - lam) * redundancy, per layer and KV head.
    importance: observation attention of the last 8 tokens, max-pooled (kernel 7).
    redundancy: mean cosine similarity of a key to the other candidate keys.
    pin_prompt=False is the 'original configuration' (prompt can be evicted);
    shared=True pools per-head scores into one mask (needed for the anchor plug-in).
    """
    needs_qcap = True

    def __init__(self, lam: float = 0.1, pin_prompt: bool = False, pool_kernel: int = 7,
                 shared: bool = False, **kw):
        super().__init__(**kw)
        self.lam, self.pin_prompt, self.pool_kernel, self.shared = lam, pin_prompt, pool_kernel, shared
        self.per_head = not shared
        self.name = "rkv" + ("_pinned" if pin_prompt else "") + ("_shared" if shared else "")

    def head_scores(self, ctx) -> torch.Tensor:
        L, H, n = ctx.L, ctx.H, ctx.n
        attn = ctx.obs_attn()                                    # [L,H,n]
        if self.pool_kernel > 1:
            attn = F.max_pool1d(attn.reshape(L * H, 1, n), self.pool_kernel, 1,
                                self.pool_kernel // 2).reshape(L, H, n)
        c0 = ctx.P if self.pin_prompt else 0
        c1 = n - self.recency
        out = torch.full((L, H, n), float("inf"), device=attn.device)
        keys = ctx.keys()
        for l in range(L):
            kc = F.normalize(keys[l][:, c0:c1, :].float(), dim=-1)      # [H,nc,d]
            sim = kc @ kc.transpose(1, 2)
            nc = sim.shape[-1]
            sim.diagonal(dim1=1, dim2=2).zero_()
            red = sim.sum(-1) / max(1, nc - 1)
            imp = attn[l, :, c0:c1]

            def mm(x):
                lo, hi = x.min(-1, keepdim=True).values, x.max(-1, keepdim=True).values
                return (x - lo) / (hi - lo + 1e-8)
            out[l, :, c0:c1] = self.lam * mm(imp) - (1 - self.lam) * mm(red)
        return out

    def scores(self, ctx):                       # shared variant
        hs = self.head_scores(ctx)
        fin = torch.isfinite(hs)
        sc = torch.where(fin, hs, torch.zeros_like(hs)).mean(dim=(0, 1))
        sc[~fin[0, 0]] = float("inf")
        return sc

    def select(self, ctx):
        if self.shared:
            sc = self.scores(ctx)
            return sc.topk(ctx.target).indices.sort().values
        hs = self.head_scores(ctx)
        return hs.topk(ctx.target, dim=-1).indices.sort(dim=-1).values


class VaSEInspired(Evictor):
    """VaSE-inspired (not VaSE): keep the top rho fraction of evictable entries by
    Value-norm score A_i, fill the rest uniformly at random. Shared mask."""
    name = "vase_inspired"
    stochastic = True

    def __init__(self, rho: float = 0.5, **kw):
        super().__init__(**kw)
        self.rho = rho

    def select(self, ctx):
        dev = ctx.eng.device
        prot = self.protected_mask(ctx)
        cand = (~prot).nonzero().squeeze(-1)
        c = ctx.target - int(prot.sum())
        A = self.A_scores(ctx)
        ntop = int(round(self.rho * c))
        order = A[cand].argsort(descending=True)
        top = cand[order[:ntop]]
        rest = cand[order[ntop:]]
        perm = torch.randperm(rest.numel(), generator=ctx.rng).to(dev)
        rnd = rest[perm[: c - ntop]]
        keep = torch.cat([prot.nonzero().squeeze(-1), top, rnd])
        return keep.sort().values


class ThinKVInspired(Evictor):
    """ThinKV-inspired progressive segment shrinking (no thought classification,
    no quantization, no PagedAttention kernel). 128-token segments shrink along
    64, 32, 16, 8, 4 by K-means on post-RoPE keys (layer-averaged, heads
    concatenated); we keep the real entries nearest each centroid."""
    name = "thinkv_inspired"
    stochastic = True       # k-means++ initialisation

    def __init__(self, seg: int = 0, **kw):
        super().__init__(**kw)
        # ThinKV uses 128-token segments and the schedule 64, 32, 16, 8, 4. At small budgets a
        # 128-token segment never completes before the cap is hit, so seg=0 ("auto") scales the
        # segment to the budget (<= 128) and halves down to 4. Logged in describe().
        if seg <= 0:
            seg = 128 if self.B_gen is None else min(128, max(16, (self.B_gen // 4) // 16 * 16))
        self.seg = seg
        sched, x = [], seg // 2
        while x >= 4:
            sched.append(x)
            x //= 2
        self.schedule = sched

    def describe(self):
        d = super().describe()
        d.update(seg=self.seg, schedule=self.schedule)
        return d

    def select(self, ctx):
        s, P, dev = ctx.s, ctx.P, ctx.eng.device
        st = s.estate.setdefault("blocks", {})                     # b -> dict(level, kept[list])
        pos = ctx.pos_shared()
        lookup = torch.full((ctx.cur_len,), -1, dtype=torch.long, device=dev)
        lookup[pos] = torch.arange(ctx.n, device=dev)
        present = torch.ones(ctx.n, dtype=torch.bool, device=dev)
        limit = ctx.cur_len - self.recency
        nb = (limit - P) // self.seg
        for b in range(nb):
            if b not in st:
                a = P + b * self.seg
                st[b] = dict(level=-1, kept=list(range(a, a + self.seg)))
        excess = ctx.n - ctx.target
        keys = ctx.keys()
        sizes = [self.seg] + self.schedule
        lk = lookup.tolist()
        while excess > 0:
            live = [b for b in sorted(st) if st[b]["level"] < len(self.schedule) - 1 and st[b]["kept"]]
            if not live:
                break
            progressed = False
            for b in live:
                if excess <= 0:
                    break
                blk = st[b]
                new_size = sizes[blk["level"] + 2]
                kept = [p for p in blk["kept"] if lk[p] >= 0]
                if len(kept) <= new_size:
                    blk["level"] += 1
                    blk["kept"] = kept
                    progressed = True
                    continue
                phys = torch.tensor([lk[p] for p in kept], device=dev)
                feat = torch.stack([F.normalize(k[:, phys, :].float(), dim=-1) for k in keys]).mean(0)  # [H,m,d]
                feat = F.normalize(feat.permute(1, 0, 2).reshape(len(kept), -1), dim=-1)
                reps = set(kmeans_reps(feat, new_size, ctx.rng))
                drop = [i for i in range(len(kept)) if i not in reps]
                present[phys[drop]] = False
                excess -= len(drop)
                blk["kept"] = [kept[i] for i in sorted(reps)]
                blk["level"] += 1
                progressed = True
            if not progressed:
                break
        # still over budget: drop whole oldest segments
        for b in sorted(st):
            if excess <= 0:
                break
            ph = lookup[torch.tensor(st[b]["kept"], device=dev, dtype=torch.long)] if st[b]["kept"] else None
            if ph is not None:
                ph = ph[ph >= 0]
                ph = ph[present[ph]]
                present[ph] = False
                excess -= ph.numel()
                st[b]["kept"] = []
                _log(s, "segments_dropped")
        present = self.force_fit(ctx, present, ctx.target)
        return present.nonzero().squeeze(-1)


# ---------------------------------------------------------------- AnchorDecay (ours)
class StepTracker:
    """Incremental step segmentation of the generated history (shared by AnchorDecay and the plug-in)."""

    def __init__(self, seg_cfg: SegmenterCfg):
        self.seg_cfg = seg_cfg

    def update(self, ctx, lookup, A, k, keys):
        s = ctx.s
        st = s.estate
        if "steps" not in st:
            st.update(steps=[], anchors={}, cursor=ctx.P)
        seg = Segmenter(ctx.tok_str, self.seg_cfg)
        ids = [ctx.gen_token(p) for p in range(st["cursor"], ctx.cur_len)]
        new_steps, cursor, nfb = seg.segment(ids, st["cursor"])
        st["cursor"] = cursor
        if nfb:
            _log(s, "fallback_splits", nfb)
        for a, b in new_steps:
            phys = lookup[a:b]
            phys = phys[phys >= 0]
            if phys.numel() == 0:
                continue
            cent = step_centroid(keys, phys).half()   # stored once at completion
            short = (b - a) <= k
            st["steps"].append(dict(start=a, end=b, status="short" if short else "T1", cent=cent))
            _log(s, "steps")
            if short:
                _log(s, "short_steps")
                if k > 0:
                    for p, ph in zip(range(a, b), lookup[a:b].tolist()):
                        if ph >= 0:
                            st["anchors"][p] = float(A[ph])
        return st


class AnchorDecay(Evictor):
    """PINNED -> BUFFER -> TIER1 (whole steps) -> TIER2 (k anchors) -> EVICTED.

    anchor_k=0 gives binary step deletion (StepDelete, H2 baseline).
    anchor_select in {value_norm, random, attention, kmeans, numspan} (H1).
    """
    name = "anchordecay"

    def __init__(self, anchor_k: int = 3, anchor_select: str = "value_norm",
                 lam_a: float = 1.0, lam_v: float = 1.0, lam_r: float = 1.0,
                 anchor_evict: str = "lowA", exact_target: bool = False,
                 seg_max_len: int = 48, **kw):
        super().__init__(**kw)
        self.k, self.anchor_select = anchor_k, anchor_select
        self.lam_a, self.lam_v, self.lam_r = lam_a, lam_v, lam_r
        self.anchor_evict, self.exact_target = anchor_evict, exact_target
        self.tracker = StepTracker(SegmenterCfg(max_len=seg_max_len))
        self.needs_qcap = (lam_a > 0) or anchor_select == "attention"
        self.stochastic = anchor_select in ("random", "kmeans")
        self.name = "step_delete" if anchor_k == 0 else "anchordecay"

    def describe(self):
        d = super().describe()
        d.update(k=self.k, anchor_select=self.anchor_select, lam=(self.lam_a, self.lam_v, self.lam_r),
                 anchor_evict=self.anchor_evict, exact_target=self.exact_target,
                 value_ref=self.value_ref, aggregate=self.aggregate)
        return d

    def rank_anchors(self, ctx, a, b, phys, A, obs):
        k = self.k
        m = phys.numel()
        sel = self.anchor_select
        if sel == "value_norm":
            order = A[phys].argsort(descending=True).tolist()
        elif sel == "random":
            order = torch.randperm(m, generator=ctx.rng).tolist()
        elif sel == "attention":
            order = obs[phys].argsort(descending=True).tolist()
        elif sel == "kmeans":
            feat = torch.stack([F.normalize(kk[:, phys, :].float(), dim=-1) for kk in ctx.keys()]).mean(0)
            feat = F.normalize(feat.permute(1, 0, 2).reshape(m, -1), dim=-1)
            reps = kmeans_reps(feat, min(k, m), ctx.rng)
            rest = [i for i in A[phys].argsort(descending=True).tolist() if i not in set(reps)]
            return reps, rest
        elif sel == "numspan":
            texts = [ctx.tok_str(ctx.gen_token(p)) for p in ctx.pos_shared()[phys].tolist()]
            spans = numeric_spans(texts)
            spans.sort(key=lambda t: (not t[2], -t[0]))         # results after '=' first, then latest
            chosen = []
            for s0, s1, _ in spans:
                if len(chosen) + (s1 - s0) <= k:
                    chosen.extend(range(s0, s1))
            if len(chosen) < k:
                _log(ctx.s, "numspan_unfilled_positions", k - len(chosen))
            rest = [i for i in A[phys].argsort(descending=True).tolist() if i not in set(chosen)]
            return chosen, rest
        else:
            raise ValueError(sel)
        return order[:k], order[k:]

    def select(self, ctx):
        s, P, dev, k = ctx.s, ctx.P, ctx.eng.device, self.k
        pos = ctx.pos_shared()
        n = ctx.n
        lookup = torch.full((ctx.cur_len,), -1, dtype=torch.long, device=dev)
        lookup[pos] = torch.arange(n, device=dev)
        present = torch.ones(n, dtype=torch.bool, device=dev)
        keys = ctx.keys()
        st = s.estate
        anchors = st.get("anchors", {})
        # Value reference. Method B: Tier-1 steps + buffer = generated, non-anchor entries.
        pool = pos >= P
        if anchors:
            ap = lookup[torch.tensor(list(anchors.keys()), device=dev)]
            pool[ap[ap >= 0]] = False
        A = self.A_scores(ctx, pool_mask=pool)
        st = self.tracker.update(ctx, lookup, A, k, keys)
        anchors = st["anchors"]
        excess = n - ctx.target
        obs = ctx.obs_attn().mean(dim=(0, 1)) if self.needs_qcap else None
        # candidate pool C_t: every Tier-1 step (new and from earlier flushes); steps that
        # overlap the recency window (same window every baseline protects) wait for a later flush.
        limit = ctx.cur_len - self.recency
        cidx = [i for i, x in enumerate(st["steps"]) if x["status"] == "T1" and x["end"] <= limit]
        C = [st["steps"][i] for i in cidx]
        if excess > 0 and C:
            spans = [lookup[x["start"]:x["end"]] for x in C]
            spans = [sp[sp >= 0] for sp in spans]
            I = torch.stack([obs[sp].mean() if (obs is not None and sp.numel()) else torch.tensor(0., device=dev) for sp in spans])
            V = torch.stack([A[sp].max() if sp.numel() else torch.tensor(0., device=dev) for sp in spans])
            # redundancy vs newer completed steps (centroids stored at completion; demoted steps included)
            allc = torch.stack([F.normalize(x["cent"].float(), dim=-1) for x in st["steps"]])        # [S,L,H,d]
            starts = torch.tensor([x["start"] for x in st["steps"]], device=dev)
            sims = torch.einsum("alhd,blhd->ablh", allc[cidx], allc).mean(dim=(-1, -2))       # [|C|,S]
            newer = starts[None, :] > starts[torch.tensor(cidx, device=dev)][:, None]
            R = torch.where(newer, sims, torch.full_like(sims, -1.0)).max(dim=1).values
            R = torch.where(newer.any(dim=1), R, torch.zeros_like(R))                          # no newer step -> 0
            In, dI = minmax(I)
            Vn, dV = minmax(V)
            Rn, dR = minmax(R)
            if dI or dV or dR:
                _log(s, "degenerate_normalisation")
            U = self.lam_a * In + self.lam_v * Vn - self.lam_r * Rn
            if len(C) == 1 or float(U.max() - U.min()) < 1e-8:
                order = list(range(len(C)))                         # oldest first
                _log(s, "oldest_first_fallback")
            else:
                order = sorted(range(len(C)), key=lambda i: (float(U[i]), C[i]["start"]))
            for i in order:
                if excess <= 0:
                    break
                x, ph = C[i], spans[i]
                m = ph.numel()
                chosen, rest = self.rank_anchors(ctx, x["start"], x["end"], ph, A, obs)
                keep_local = list(chosen)
                if self.exact_target and m - len(keep_local) > excess:
                    keep_local = (list(chosen) + list(rest))[: m - excess]
                kl = set(keep_local)
                drop = [j for j in range(m) if j not in kl]
                present[ph[drop]] = False
                excess -= len(drop)
                pos_list = pos[ph].tolist()
                for j in keep_local:
                    anchors[pos_list[j]] = float(A[ph[j]])
                x["status"] = "T2"
                _log(s, "demotions")
        if excess > 0 and anchors:
            if self.anchor_evict == "lowA":
                cand = sorted(anchors.items(), key=lambda kv: (kv[1], kv[0]))
            else:
                cand = sorted(anchors.items(), key=lambda kv: kv[0])
            for p, _ in cand:
                if excess <= 0:
                    break
                ph = int(lookup[p])
                del anchors[p]
                if ph >= 0 and present[ph]:
                    present[ph] = False
                    excess -= 1
                    _log(s, "anchor_evictions")
        present = self.force_fit(ctx, present, ctx.target)
        # forget anchors that were force-evicted
        if anchors:
            lk, pr = lookup.tolist(), present.tolist()
            for p in list(anchors.keys()):
                if lk[p] < 0 or not pr[lk[p]]:
                    del anchors[p]
        return present.nonzero().squeeze(-1)


class AnchorPlugin(Evictor):
    """H4: anchor floor added to a shared-mask base (PromptRandomShared or RKV(shared)).

    Every completed step longer than k keeps at least its min(k, present) highest-A
    entries; the base policy's scores fill the remaining budget. Same cap, same target.
    """

    def __init__(self, base: ScoredShared, anchor_k: int = 3, seg_max_len: int = 48, **kw):
        super().__init__(**kw)
        self.base, self.k = base, anchor_k
        self.B_gen, self.slack, self.recency = base.B_gen, base.slack, base.recency
        self.needs_qcap = base.needs_qcap
        self.stochastic = base.stochastic
        self.name = base.name + "+anchors"
        self.tracker = StepTracker(SegmenterCfg(max_len=seg_max_len))

    def select(self, ctx):
        s, P, dev, k = ctx.s, ctx.P, ctx.eng.device, self.k
        pos = ctx.pos_shared()
        lookup = torch.full((ctx.cur_len,), -1, dtype=torch.long, device=dev)
        lookup[pos] = torch.arange(ctx.n, device=dev)
        A = self.A_scores(ctx)
        st = self.tracker.update(ctx, lookup, A, 0, ctx.keys())
        sc = self.base.scores(ctx)
        must = torch.isinf(sc) & (sc > 0)
        floor = torch.zeros_like(must)
        for x in st["steps"]:
            ph = lookup[x["start"]:x["end"]]
            ph = ph[ph >= 0]
            if (x["end"] - x["start"]) <= k or ph.numel() == 0:
                continue
            top = ph[A[ph].argsort(descending=True)[:min(k, ph.numel())]]
            floor[top] = True
        floor &= ~must
        room = ctx.target - int(must.sum())
        if int(floor.sum()) > room:
            _log(s, "floor_trimmed", int(floor.sum()) - room)
            fi = floor.nonzero().squeeze(-1)
            drop = fi[A[fi].argsort()[: int(floor.sum()) - room]]
            floor[drop] = False
        keep = must | floor
        rem = ctx.target - int(keep.sum())
        sc2 = sc.clone()
        sc2[keep] = float("-inf")
        if rem > 0:
            keep[sc2.topk(rem).indices] = True
        return keep.nonzero().squeeze(-1)


# ---------------------------------------------------------------- registry
METHODS = ["fullkv", "prompt_random_native", "prompt_random_shared", "rkv", "rkv_pinned",
           "rkv_shared", "thinkv_inspired", "vase_inspired", "anchordecay", "step_delete",
           "prompt_random_shared+anchors", "rkv_shared+anchors"]

_COMMON = {"B_buf_max", "recency", "medians", "value_ref", "aggregate"}


def make_evictor(method: str, B_gen: Optional[int], params: Optional[dict] = None,
                 medians: Optional[torch.Tensor] = None) -> Evictor:
    p = dict(params or {})
    common = {k: p.pop(k) for k in list(p) if k in _COMMON}
    common["medians"] = medians
    if method == "fullkv":
        return FullKV()
    if method == "noop_rebuild":
        return NoOpRebuild(**p)
    if method == "prompt_random_native":
        return PromptRandomNative(B_gen=B_gen, **common)
    if method == "prompt_random_shared":
        return PromptRandomShared(B_gen=B_gen, **common)
    if method == "rkv":
        return RKV(B_gen=B_gen, pin_prompt=False, **p, **common)
    if method == "rkv_pinned":
        return RKV(B_gen=B_gen, pin_prompt=True, **p, **common)
    if method == "rkv_shared":
        return RKV(B_gen=B_gen, pin_prompt=True, shared=True, **p, **common)
    if method == "thinkv_inspired":
        return ThinKVInspired(B_gen=B_gen, **p, **common)
    if method == "vase_inspired":
        return VaSEInspired(B_gen=B_gen, **p, **common)
    if method == "anchordecay":
        return AnchorDecay(B_gen=B_gen, **p, **common)
    if method == "step_delete":
        p["anchor_k"] = 0
        return AnchorDecay(B_gen=B_gen, **p, **common)
    if method.endswith("+anchors"):
        base_name = method[: -len("+anchors")]
        ak = p.pop("anchor_k", 3)
        sml = p.pop("seg_max_len", 48)
        base = make_evictor(base_name, B_gen, {**p, **{k: v for k, v in common.items() if k != "medians"}}, medians)
        assert isinstance(base, ScoredShared) or (isinstance(base, RKV) and base.shared), "plug-in needs a shared-mask base"
        return AnchorPlugin(base, anchor_k=ak, seg_max_len=sml, **common)
    raise ValueError(method)
