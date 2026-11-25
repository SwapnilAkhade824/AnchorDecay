"""Resumable, shardable sweep runner: one JSON line per (problem, gen seed, eviction seed)."""
from __future__ import annotations

import json
import os
import socket
import time
from typing import Dict, List, Optional

from tqdm.auto import tqdm

import torch

from .config import EvictCfg, GenCfg, model_geometry, stable_int
from .data import build_prompt_ids
from .engine import Engine
from .evictors import make_evictor
from .graders import grade, loop_flags


def load_jsonl(path) -> List[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass            # torn last line after a Colab disconnect
    return out


def result_path(root, dataset, model_tag, ecfg: EvictCfg, member: str) -> str:
    d = os.path.join(root, model_tag, dataset)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{ecfg.tag()}__{member}.jsonl")


def run_sweep(model, tok, problems: List[Dict], ecfg: EvictCfg, gcfg: GenCfg, out_root: str,
              n_gen_seeds: int = 3, n_evict_seeds: int = 1, global_seed: int = 1234,
              member: str = "m0", shard: Optional[tuple] = None, qcap=None, medians=None,
              model_tag: str = "model", max_items: Optional[int] = None, verbose: bool = True,
              keep_text: bool = True) -> str:
    """Run one (method, budget) cell over problems x seeds. Resumes from existing lines."""
    dataset = problems[0]["dataset"]
    path = result_path(out_root, dataset, model_tag, ecfg, member)
    # Resume: every (problem, gen seed, evict seed) already written to the JSONL is skipped.
    done = {(r["problem_id"], r["gen_seed_idx"], r["evict_seed_idx"]) for r in load_jsonl(path)}
    probe_ev = make_evictor(ecfg.method, ecfg.B_gen, ecfg.params, medians)
    n_ev = n_evict_seeds if probe_ev.stochastic else 1   # deterministic policies need one evict seed
    todo = []
    for p in problems:
        # Sharding lets several team members split one cell across Colab sessions (__m1, __m2 ...).
        if shard is not None and stable_int(p["problem_id"]) % shard[1] != shard[0]:
            continue
        for gi in range(n_gen_seeds):
            for ei in range(n_ev):
                if (p["problem_id"], gi, ei) not in done:
                    todo.append((p, gi, ei))
    if max_items is not None:
        todo = todo[:max_items]
    if verbose:
        print(f"[{ecfg.tag()}] {dataset}: {len(done)} done, {len(todo)} to run -> {path}")
    if not todo:
        return path
    cache_ids = {}
    for p, _, _ in todo:
        if p["problem_id"] not in cache_ids:
            cache_ids[p["problem_id"]] = build_prompt_ids(tok, p["question"])
    # Group similar prompt lengths in a batch to minimise left-padding waste.
    todo.sort(key=lambda t: len(cache_ids[t[0]["problem_id"]]))
    geo = model_geometry(model)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    n_batches = (len(todo) + gcfg.batch_size - 1) // gcfg.batch_size
    batch_iter = tqdm(
        range(0, len(todo), gcfg.batch_size),
        total=n_batches,
        desc=f"{dataset} | {ecfg.method} | B={ecfg.B_gen}",
        unit="batch",
        dynamic_ncols=True,
        leave=True,
    )
    for batch_idx, b0 in enumerate(batch_iter, start=1):
        chunk = todo[b0:b0 + gcfg.batch_size]
        ev = make_evictor(ecfg.method, ecfg.B_gen, ecfg.params, medians)
        eng = Engine(model, tok, gcfg, ev, qcap=qcap)
        items = [dict(prompt_ids=cache_ids[p["problem_id"]],
                      gen_seed=stable_int(global_seed, "gen", p["problem_id"], gi),
                      evict_seed=stable_int(global_seed, "ev", p["problem_id"], gi, ei),
                      meta=(p, gi, ei)) for p, gi, ei in chunk]
        t0 = time.time()
        seqs = eng.generate(items)
        with open(path, "a") as f:
            for s in seqs:
                p, gi, ei = s.item["meta"]
                text = tok.decode(s.gen_ids, skip_special_tokens=True)
                g = grade(p, text)
                rec = dict(problem_id=p["problem_id"], dataset=dataset, gen_seed_idx=gi, evict_seed_idx=ei,
                           method=ecfg.method, B_gen=ecfg.B_gen, params=ecfg.params, tag=ecfg.tag(),
                           evictor=ev.describe(), gold=p["gold"], **g,
                           **loop_flags(s.gen_ids, text, s.stop_reason),
                           stop_reason=s.stop_reason, gen_tokens=len(s.gen_ids), prompt_tokens=s.P,
                           max_retained_positions=s.max_n,
                           max_retained_gen_positions=s.max_n - s.P,
                           peak_kv_bytes=s.max_n * geo["bytes_per_position"],
                           n_flush=s.n_flush, flush_time_s=s.flush_time,
                           evict_log=dict(s.estate.get("log", {})),
                           gpu=gpu, host=socket.gethostname(), member=member,
                           **{k: v for k, v in s.batch_stats.items()})
                for k in ("info_type", "delay", "dependency", "repetition", "level", "subject"):
                    if k in p:
                        rec[k] = p[k]
                if keep_text:
                    rec["text"] = text
                if ecfg.method == "fullkv":
                    rec["gen_ids"] = s.gen_ids          # exact ids for fixed-trace replay / segmenter checks
                f.write(json.dumps(rec, default=str) + "\n")
            # flush + fsync after every batch so a Colab disconnect loses at most one batch.
            f.flush()
            os.fsync(f.fileno())
        acc = sum(grade(s.item["meta"][0], tok.decode(s.gen_ids, skip_special_tokens=True))["correct"] for s in seqs) / len(seqs)
        mean_len = sum(len(s.gen_ids) for s in seqs) / len(seqs)
        batch_s = time.time() - t0
        batch_iter.set_postfix(
            completed=min(b0 + len(chunk), len(todo)),
            total=len(todo),
            batch_acc=f"{acc:.3f}",
            mean_tokens=f"{mean_len:.0f}",
            batch_s=f"{batch_s:.0f}s",
        )
        if verbose:
            tqdm.write(
                f"    Batch {batch_idx}/{n_batches}: {len(seqs)} sequences | "
                f"accuracy={acc:.3f} | mean output={mean_len:.0f} tokens | {batch_s:.1f}s"
            )
        del eng, seqs
        torch.cuda.empty_cache()
    return path


# ------------------------------------------------------------------ calibration / probes
class ValueCalibrator:
    """Method A: per-(layer, KV head) median Value L2 norm from uncompressed FullKV traces.

    Also collects per-token A_i with token ids for the Value-norm probe (pilot):
    are high-A tokens numbers, or punctuation / special tokens?
    """

    def __init__(self, per_seq_sample: int = 512, seed: int = 0):
        self.samples = []
        self.tokens = []
        self.per_seq_sample = per_seq_sample
        self.g = torch.Generator().manual_seed(seed)

    def __call__(self, s, ks, vs, pos):
        vn = torch.stack([v.float().norm(dim=-1) for v in vs])         # [L,H,n]
        gen = vn[:, :, s.P:]
        if gen.shape[-1] == 0:
            return
        m = gen.shape[-1]
        idx = torch.randperm(m, generator=self.g)[: self.per_seq_sample].to(gen.device)
        self.samples.append(gen[:, :, idx].cpu())
        self.tokens.append(dict(problem_id=s.item["meta"][0]["problem_id"],
                                gen_ids=s.gen_ids[:m], vn=gen.cpu().half()))

    def medians(self) -> torch.Tensor:
        return torch.cat(self.samples, dim=-1).median(dim=-1).values   # [L,H]
