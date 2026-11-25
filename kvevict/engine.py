"""Batched decode loop with pluggable eviction (report sections 6, 11.3c).

Layout: one DynamicCache with tensors [B, Hkv, T, d], LEFT-padded. For each row the
valid entries are always the rightmost `s.n` columns (appends go to the end, and
every rebuild re-packs to the right). A 2-D attention mask marks padding.

* Logical position (RoPE) is passed explicitly as position_ids; the physical
  insertion index is passed as cache_position. They are never interchanged.
* Check-before-append: before a token's KV is appended (i.e. before it is fed),
  if s.n + 1 > P + B_gen the evictor runs first, so the cap is never exceeded.
* Every method in a batch gets identical per-head counts, so the 2-D mask is
  shared across layers and heads; per-head methods keep different positions per
  head at the same count (equal slot budget, report 11.3c).
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

import torch

from .cache_utils import QCapture, get_layer_kv
from .config import GenCfg
from .signals import observation_attention, value_norms


class SeqState:
    def __init__(self, item: dict, gen_seed: int, evict_seed: int, forced: Optional[List[int]] = None):
        self.item = item
        self.prompt_ids: List[int] = list(item["prompt_ids"])
        self.P = len(self.prompt_ids)
        self.gen_ids: List[int] = []
        self.n = self.P                    # valid (retained) cache entries, per head
        self.n_fed_gen = 0                 # generated tokens whose KV entered the cache
        self.pos_base: Optional[torch.Tensor] = None   # [L,H,n_base] after last eviction
        self.n_base = self.P
        self.tail_start = self.P
        self.gen_rng = torch.Generator().manual_seed(gen_seed)
        self.ev_rng = torch.Generator().manual_seed(evict_seed)
        self.finished = False
        self.stop_reason = None
        self.estate: dict = {}
        self.max_n = self.P
        self.n_flush = 0
        self.flush_time = 0.0
        self.forced = forced
        self.forced_logprobs: List[float] = []
        self.forced_argmax_match: List[bool] = []

    @property
    def cur_len(self) -> int:          # logical length of what is in (or has passed through) the cache
        return self.P + self.n_fed_gen

    def positions(self, L: int, H: int, device) -> torch.Tensor:
        if self.pos_base is None:
            base = torch.arange(self.n_base, device=device).view(1, 1, -1).expand(L, H, -1)
        else:
            base = self.pos_base
        tail_len = self.n - self.n_base
        if tail_len > 0:
            tail = torch.arange(self.tail_start, self.tail_start + tail_len, device=device).view(1, 1, -1).expand(L, H, -1)
            return torch.cat([base, tail], dim=-1)
        return base


class FlushCtx:
    """Everything an evictor may look at for one sequence at flush time (no future tokens)."""

    def __init__(self, eng: "Engine", cache, row: int, s: SeqState, T: int, target: int):
        self.eng, self.s, self.row, self.target = eng, s, row, target
        self.n, self.P, self.cur_len = s.n, s.P, s.cur_len
        self.L, self.H, self.d = eng.L, eng.H, eng.d
        self._k, self._v = [], []
        for l in range(self.L):
            k, v = get_layer_kv(cache, l)
            self._k.append(k[row, :, T - s.n:, :])
            self._v.append(v[row, :, T - s.n:, :])
        self.pos = s.positions(self.L, self.H, eng.device)       # [L,H,n]
        self.rng = s.ev_rng
        self._obs = None
        self._vn = None

    def keys(self):
        return self._k

    def values(self):
        return self._v

    def pos_shared(self) -> torch.Tensor:
        return self.pos[0, 0]

    def obs_attn(self) -> torch.Tensor:
        if self._obs is None:
            qc = self.eng.qcap
            assert qc is not None and qc.enabled, "evictor needs observation attention: QCapture disabled"
            q = [qc.buf[l][self.row] for l in range(self.L)]
            w = q[0].shape[1]
            qpos = torch.arange(self.cur_len - w, self.cur_len, device=self.eng.device)
            self._obs = observation_attention(q, self._k, self.pos, qpos, self.eng.scaling)
        return self._obs

    def vnorm(self) -> torch.Tensor:
        if self._vn is None:
            self._vn = value_norms(self._v)
        return self._vn

    def gen_token(self, logical: int) -> int:
        return self.s.gen_ids[logical - self.P]

    def tok_str(self, tid: int) -> str:
        return self.eng.tok_str(tid)


class Engine:
    def __init__(self, model, tokenizer, gen_cfg: GenCfg, evictor, qcap: Optional[QCapture] = None):
        self.model, self.tok, self.cfg, self.evictor = model, tokenizer, gen_cfg, evictor
        self.device = next(model.parameters()).device
        c = model.config
        self.L = c.num_hidden_layers
        self.H = getattr(c, "num_key_value_heads", c.num_attention_heads)
        self.d = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.scaling = self.d ** -0.5
        self.qcap = qcap
        eos = model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        if tokenizer.eos_token_id is not None:
            self.eos.add(tokenizer.eos_token_id)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self._str_cache: Dict[int, str] = {}
        self.on_finish: Optional[Callable] = None     # f(seq, k_list, v_list, pos)
        self.on_flush: Optional[Callable] = None      # f(seq, ctx, keep)

    def tok_str(self, tid: int) -> str:
        s = self._str_cache.get(tid)
        if s is None:
            s = self.tok.decode([tid])
            self._str_cache[tid] = s
        return s

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def _sample(self, logits: torch.Tensor, seqs: List[SeqState]) -> List[int]:
        T, top_p = self.cfg.temperature, self.cfg.top_p
        if T <= 0:
            return logits.argmax(-1).tolist()
        probs = torch.softmax(logits.float() / T, dim=-1)
        sp, si = probs.sort(dim=-1, descending=True)
        cum = sp.cumsum(-1)
        sp = sp.masked_fill((cum - sp) > top_p, 0.0)
        c = sp.cumsum(-1)
        # one uniform per row from that sequence's own CPU generator (batch-independent stream)
        u = torch.tensor([float(torch.rand(1, generator=s.gen_rng)) for s in seqs], device=logits.device)
        idx = torch.searchsorted(c, (u * c[:, -1]).unsqueeze(-1)).clamp(max=c.shape[-1] - 1)
        return si.gather(-1, idx).squeeze(-1).tolist()

    # ------------------------------------------------------------------ rebuild
    @torch.no_grad()
    def _rebuild(self, cache, attn_mask, active, seqs, flush_rows):
        T_old = attn_mask.shape[1]
        rows = [r for r, si in enumerate(active) if not seqs[si].finished]
        keeps, n_before = {}, {}
        for r in rows:
            s = seqs[active[r]]
            if r in flush_rows:
                n_before[r] = s.n
                t0 = time.perf_counter()
                target = self.evictor.target(s)
                ctx = FlushCtx(self, cache, r, s, T_old, target)
                keep = self.evictor.select(ctx)
                if keep.dim() == 1:
                    keep = keep.view(1, 1, -1).expand(self.L, self.H, -1)
                keep = keep.to(self.device).long()
                m = keep.shape[-1]
                assert m <= target, f"{self.evictor.name}: kept {m} > target {target}"
                if self.on_flush is not None:
                    self.on_flush(s, ctx, keep)
                s.pos_base = torch.gather(ctx.pos, 2, keep)
                s.n_base = m
                s.tail_start = s.cur_len
                s.n = m
                s.n_flush += 1
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                s.flush_time += time.perf_counter() - t0
                keeps[r] = keep
        new_T = max(seqs[active[r]].n for r in rows)
        B2 = len(rows)
        phys = torch.zeros(B2, self.L, self.H, new_T, dtype=torch.long, device=self.device)
        new_mask = torch.zeros(B2, new_T, dtype=attn_mask.dtype, device=self.device)
        for j, r in enumerate(rows):
            s = seqs[active[r]]
            m = s.n
            if r in keeps:
                # keep indexes into the valid block, which started at T_old - n_before
                idx = keeps[r] + (T_old - n_before[r])
            else:
                idx = torch.arange(T_old - m, T_old, device=self.device).view(1, 1, -1).expand(self.L, self.H, -1)
            phys[j, :, :, new_T - m:] = idx
            new_mask[j, new_T - m:] = 1
        rows_t = torch.tensor(rows, device=self.device)
        ks, vs = [], []
        for l in range(self.L):
            k, v = get_layer_kv(cache, l)
            gi = phys[:, l].unsqueeze(-1).expand(-1, -1, -1, self.d)
            ks.append(torch.gather(k.index_select(0, rows_t), 2, gi))
            vs.append(torch.gather(v.index_select(0, rows_t), 2, gi))
        from .cache_utils import build_cache
        new_cache = build_cache(ks, vs)
        del ks, vs
        if self.qcap is not None and self.qcap.enabled:
            self.qcap.select_rows(rows_t)
        return new_cache, new_mask, [active[r] for r in rows], rows

    # ------------------------------------------------------------------ main loop
    @torch.no_grad()
    def generate(self, items: List[dict]) -> List[SeqState]:
        cfg, dev, ev = self.cfg, self.device, self.evictor
        seqs = [SeqState(it, it["gen_seed"], it["evict_seed"], it.get("forced")) for it in items]
        B = len(seqs)
        if self.qcap is not None:
            self.qcap.reset()
            self.qcap.enabled = bool(getattr(ev, "needs_qcap", False))
        maxP = max(s.P for s in seqs)
        input_ids = torch.full((B, maxP), self.pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros(B, maxP, dtype=torch.long, device=dev)
        for i, s in enumerate(seqs):
            input_ids[i, maxP - s.P:] = torch.tensor(s.prompt_ids, device=dev)
            attn[i, maxP - s.P:] = 1
        position_ids = (attn.cumsum(-1) - 1).clamp(min=0)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        from transformers import DynamicCache
        out = self.model(input_ids=input_ids, attention_mask=attn, position_ids=position_ids,
                         past_key_values=DynamicCache(), use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
        del out
        active = list(range(B))
        attn_mask = attn
        n_decode_steps, n_tokens = 0, 0
        # Inner progress bar: one update per autoregressive decoding iteration
        # for this batch. The outer runner separately tracks batch completion.
        from tqdm.auto import tqdm
        decode_bar = tqdm(
            total=cfg.max_new_tokens,
            desc=f"Generating batch ({B} sequences)",
            unit="step",
            dynamic_ncols=True,
            leave=False,
        )
        while True:
            # 1) choose next token for each active row (sampled or forced replay)
            nxt = self._sample(logits, [seqs[si] for si in active])
            for r, si in enumerate(active):
                s = seqs[si]
                if s.finished:
                    continue
                if s.forced is not None:
                    g = len(s.gen_ids)
                    lp = torch.log_softmax(logits[r].float(), -1)
                    if g < len(s.forced):
                        s.forced_logprobs.append(float(lp[s.forced[g]]))
                        s.forced_argmax_match.append(int(lp.argmax()) == s.forced[g])
                        nxt[r] = s.forced[g]
                    else:
                        s.finished, s.stop_reason = True, "forced_end"
                        self._finish(s, cache, attn_mask, r)
                        continue
                s.gen_ids.append(nxt[r])
                n_tokens += 1
                if nxt[r] in self.eos and s.forced is None:
                    s.finished, s.stop_reason = True, "eos"
                elif len(s.gen_ids) >= cfg.max_new_tokens:
                    s.finished, s.stop_reason = True, "max_new_tokens"
                if s.finished:
                    self._finish(s, cache, attn_mask, r)
            alive = [r for r, si in enumerate(active) if not seqs[si].finished]
            decode_bar.update(1)
            decode_bar.set_postfix(
                active=len(alive),
                generated=n_tokens,
                flushes=sum(s.n_flush for s in seqs),
            )
            if not alive:
                break
            # 2) check-before-append
            flush_rows = set(r for r in alive if ev.needs_flush(seqs[active[r]]))
            n_done = len(active) - len(alive)
            if flush_rows or n_done >= max(1, int(cfg.rebuild_drop_frac * len(active))):
                tok_by_si = {active[r]: nxt[r] for r in range(len(active))}
                cache, attn_mask, active, rows = self._rebuild(cache, attn_mask, active, seqs, flush_rows)
                nxt = [tok_by_si[si] for si in active]
            # 3) feed tokens: logical position ids, physical cache_position
            T = attn_mask.shape[1]
            inp = torch.tensor([[t] for t in nxt], device=dev)
            pos_ids = torch.tensor([[seqs[si].cur_len] for si in active], device=dev)
            attn_mask = torch.cat([attn_mask, torch.ones(len(active), 1, dtype=attn_mask.dtype, device=dev)], dim=1)
            out = self.model(input_ids=inp, attention_mask=attn_mask, position_ids=pos_ids,
                             past_key_values=cache, use_cache=True,
                             cache_position=torch.tensor([T], device=dev))
            cache = out.past_key_values
            logits = out.logits[:, -1, :]
            del out
            n_decode_steps += 1
            for si in active:
                s = seqs[si]
                s.n += 1
                s.n_fed_gen += 1
                if not s.finished:
                    s.max_n = max(s.max_n, s.n)
                    if ev.B_gen is not None and s.n > s.P + ev.B_gen:
                        raise RuntimeError(f"budget cap violated: n={s.n} P={s.P} B_gen={ev.B_gen}")
            if cfg.debug_checks:
                self._debug_check(seqs, active, attn_mask, cache)
        decode_bar.close()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        wall = time.perf_counter() - t_start
        peak = torch.cuda.max_memory_allocated() if dev.type == "cuda" else 0
        for s in seqs:
            s.batch_stats = dict(batch_size=B, batch_wall_s=wall, batch_tokens=n_tokens,
                                 batch_decode_steps=n_decode_steps,
                                 s_per_token_batch=wall / max(1, n_tokens),
                                 s_per_step=wall / max(1, n_decode_steps),
                                 peak_mem_batch_bytes=peak)
        return seqs

    def _finish(self, s: SeqState, cache, attn_mask, r: int):
        if self.on_finish is None:
            return
        T = attn_mask.shape[1]
        ks, vs = [], []
        for l in range(self.L):
            k, v = get_layer_kv(cache, l)
            ks.append(k[r, :, T - s.n:, :])
            vs.append(v[r, :, T - s.n:, :])
        self.on_finish(s, ks, vs, s.positions(self.L, self.H, self.device))

    def _debug_check(self, seqs, active, attn_mask, cache):
        k0, _ = get_layer_kv(cache, 0)
        assert k0.shape[2] == attn_mask.shape[1], (k0.shape, attn_mask.shape)
        sums = attn_mask.sum(1).tolist()
        for r, si in enumerate(active):
            s = seqs[si]
            assert sums[r] == s.n, f"mask count {sums[r]} != n {s.n}"
            if not s.finished:
                p = s.positions(self.L, self.H, self.device)
                assert p.shape[-1] == s.n
                assert bool((p[..., 1:] > p[..., :-1]).all()), "positions not strictly ascending"
                assert int(p.max()) == s.cur_len - 1, "last retained position must be newest token"
                if self.evictor.B_gen is not None:
                    assert s.n <= s.P + self.evictor.B_gen
