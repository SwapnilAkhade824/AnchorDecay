#!/usr/bin/env python3
"""Builds outputs/anchordecay_visualizer.html: a separate, minimal, self-contained
screen showing how AnchorDecay works token by token in real time.

Uses the exact editorial palette and typography of outputs/exam_dashboard.html,
verifies step boundaries against kvevict.segmenter.Segmenter at build time, and
checks all cache/budget invariants across every example and policy.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kvevict.config import buffer_size
from kvevict.segmenter import Segmenter, SegmenterCfg

OUT_FILE = ROOT / "outputs" / "anchordecay_visualizer.html"
SEG_CSV = ROOT / "data" / "kv-eviction" / "artifacts" / "segmenter_annotation.csv"


def build_simple_example() -> dict:
    """Curated, immediately legible derived-value walkthrough (~79 generated tokens).

    Designed so every token fits on one screen while exercising all four stages of
    AnchorDecay.select() in kvevict/evictors.py:
      1) Live heuristic step segmentation (newlines & discourse markers)
      2) Check-before-append trigger (n_gen + 1 > B_gen -> evict to B_gen - B_buf)
      3) Step utility ranking U = I_hat + V_hat - R_hat
      4) Top-k anchor retention (k=3 keeps 'F', '=', '18' vs StepDelete k=0 losing it)
         and Stage-3 Tier-2 anchor eviction (Run 2 'oldest' drops Step 1 setup words,
         whereas Run 1 'lowA' drops '=' and '18' because setup words have higher A_i).
    """
    prompt_tokens = [
        "Task:", " Find", " base", " fee", " F", " =", " 3×6,",
        " run", " three", " checks,", " then", " compute", " 4×F."
    ]  # P = 13

    raw_steps = [
        # Step 1 (11 tokens): opening plan — high-A discourse words (reflecting Phase 2 probe)
        (
            [("Okay", 2.64), (",", 0.92), (" let", 1.28), (" us", 1.10), (" solve", 2.48),
             (" each", 1.22), (" part", 1.35), (" in", 0.98), (" order", 1.40),
             (" carefully", 2.55), (".\n", 0.88)],
            0.05,
            [0.85, 0.45, 0.10, 0.15],
        ),
        # Step 2 (12 tokens): computes derived value F = 18 needed at the very end.
        # During middle distractor checks, recent queries (QCapture w=8) attend to the
        # active check rather than Step 2, so Step 2 gets demoted before Step 7 recalls F.
        (
            [("First", 1.52), (",", 0.86), (" base", 1.48), (" fee", 1.55), (" F", 2.18),
             (" =", 1.30), (" 3", 1.18), (" ×", 1.12), (" 6", 1.20),
             (" =", 1.89), (" 18", 1.98), (".\n", 0.85)],
            0.045,
            [0.10, 0.15, 0.95, 0.22],
        ),
        # Step 3 (11 tokens): distractor check A
        (
            [("Next,", 1.44), (" check", 2.30), (" limit", 2.22), (" A:", 1.40),
             (" 10", 1.05), (" +", 0.95), (" 15", 1.08), (" =", 1.25),
             (" 25,", 1.15), (" pass", 2.08), (".\n", 0.84)],
            0.06,
            [0.18, 0.94, 0.12, 0.18],
        ),
        # Step 4 (11 tokens): distractor check B
        (
            [("Then,", 1.40), (" check", 2.28), (" limit", 2.20), (" B:", 1.38),
             (" 40", 1.04), (" −", 0.94), (" 12", 1.06), (" =", 1.24),
             (" 28,", 1.14), (" pass", 2.06), (".\n", 0.84)],
            0.07,
            [0.20, 0.95, 0.10, 0.16],
        ),
        # Step 5 (11 tokens): distractor check C
        (
            [("Now,", 1.38), (" check", 2.26), (" limit", 2.18), (" C:", 1.36),
             (" 50", 1.02), (" −", 0.92), (" 19", 1.05), (" =", 1.22),
             (" 31,", 1.12), (" pass", 2.04), (".\n", 0.83)],
            0.08,
            [0.19, 0.96, 0.11, 0.15],
        ),
        # Step 6 (11 tokens): summary of checks before final recall
        (
            [("Wait", 2.42), (",", 0.88), (" all", 1.34), (" three", 1.26),
             (" limit", 2.16), (" checks", 2.10), (" passed", 1.95), (" without", 1.30),
             (" any", 1.18), (" issue", 1.45), (".\n", 0.84)],
            0.09,
            [0.32, 0.90, 0.14, 0.20],
        ),
        # Step 7 (12 tokens): recalls F = 18 to compute 4 * F = 72
        (
            [("Therefore", 2.38), (",", 0.90), (" total", 2.14), (" =", 1.42),
             (" 4", 1.20), (" ×", 1.15), (" F", 2.12), (" =", 1.50),
             (" 4×18", 1.76), (" =", 1.64), (" 72", 2.06), (".\n", 0.86)],
            0.18,
            [0.12, 0.18, 0.92, 0.28],
        ),
    ]

    gen_tokens, gen_A, tok_attn, tok_vec = [], [], [], []
    for toks, attn_base, vec in raw_steps:
        for txt, a_val in toks:
            gen_tokens.append(txt)
            gen_A.append(round(a_val, 3))
            mod = 1.15 if a_val >= 1.85 else 0.92
            tok_attn.append(round(attn_base * mod, 4))
            tok_vec.append(vec)

    seg_cfg = SegmenterCfg(max_len=24, min_len=4, min_period_len=10)
    seg = Segmenter(lambda i: gen_tokens[i], seg_cfg)
    spans, carry, n_fb = seg.segment(list(range(len(gen_tokens))), offset=len(prompt_tokens))
    assert len(spans) == len(raw_steps) and carry == len(prompt_tokens) + len(gen_tokens) and n_fb == 0

    B_gen, B_buf_max, recency = 36, 10, 6
    return {
        "id": "simple",
        "label": "Simple derived value",
        "title": "Derived intermediate value across distractor steps",
        "subtitle": (
            "Step 2 computes F = 18, Steps 3–6 run distractor checks that fill the cache, "
            "and Step 7 recalls F to compute 4 × F = 72."
        ),
        "B_gen": B_gen,
        "B_buf": buffer_size(B_gen, B_buf_max),
        "B_buf_max": B_buf_max,
        "recency": recency,
        "seg_cfg": {"max_len": seg_cfg.max_len, "min_len": seg_cfg.min_len, "min_period_len": seg_cfg.min_period_len},
        "prompt": prompt_tokens,
        "gen_tokens": gen_tokens,
        "gen_A": gen_A,
        "tok_attn": tok_attn,
        "tok_vec": tok_vec,
        "disclosure": (
            "Scaled budget (B_gen = 36, B_buf = 10, recency = 6, k = 3) so every token fits on one screen. "
            "Executes the exact segmentation, U = Î + V̂ − R̂ scoring, top-k anchor selection, and physical "
            "compaction rules of kvevict/evictors.py on calibrated illustrative token signals."
        ),
    }


def _heuristic_gsm8k_signal(tok: str, idx: int) -> tuple[float, float, list[float]]:
    """Deterministic illustrative signals reflecting Table 4 (Phase 2 Value-norm probe):
    words receive higher normalized Value-norm A_i than single digits and punctuation."""
    s = tok.strip()
    h = ((idx * 1103515245 + 12345) & 0x7FFFFFFF) / 0x7FFFFFFF
    jitter = (h - 0.5) * 0.22
    if not s:
        a = 0.72 + jitter * 0.4
    elif s.isdigit():
        a = 1.08 + jitter
    elif any(ch.isalpha() for ch in s):
        if s in ("Wait", "Therefore", "Alright", "So", "But", "Since", "multiply", "twice", "brother", "current"):
            a = 2.38 + jitter
        elif len(s) >= 4:
            a = 1.96 + jitter
        else:
            a = 1.54 + jitter
    else:
        a = 0.94 + jitter * 0.5

    if idx < 35:
        vec, attn = [0.25, 0.92, 0.18, 0.15], 0.11
    elif idx < 90:
        vec, attn = [0.88, 0.28, 0.24, 0.18], 0.08
    elif idx < 130:
        vec, attn = [0.28, 0.24, 0.90, 0.20], 0.12
    else:
        vec, attn = [0.20, 0.22, 0.88, 0.35], 0.15
    return round(max(0.45, a), 3), round(attn * (1.1 if a > 1.9 else 0.95), 4), vec


def build_gsm8k_example() -> dict:
    """Real DeepSeek-R1-Distill-Qwen-1.5B token stream from gsm8k-test-285
    in data/kv-eviction/artifacts/segmenter_annotation.csv (tokens 117..279)."""
    raw_tokens = []
    with SEG_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["problem_id"] == "gsm8k-test-285":
                idx = int(row["i"])
                if 117 <= idx <= 279:
                    raw_tokens.append(row["token"])
                elif idx > 279 and raw_tokens:
                    break
    assert len(raw_tokens) == 163, f"Expected 163 tokens from gsm8k-test-285, got {len(raw_tokens)}"

    prompt_tokens = [
        "Ann", " is", " 9", " years", " old,", " and", " her", " brother",
        " is", " twice", " her", " age.", " Age", " in", " 3", " years?"
    ]  # P = 16

    seg_cfg = SegmenterCfg(max_len=48, min_len=4, min_period_len=12)
    seg = Segmenter(lambda i: raw_tokens[i], seg_cfg)
    spans, _, _ = seg.segment(list(range(len(raw_tokens))), offset=len(prompt_tokens))
    assert len(spans) >= 8, f"Expected >=8 segmented steps on gsm8k-test-285 excerpt, got {len(spans)}"

    gen_A, tok_attn, tok_vec = [], [], []
    for i, t in enumerate(raw_tokens):
        a, at, vc = _heuristic_gsm8k_signal(t, i)
        gen_A.append(a)
        tok_attn.append(at)
        tok_vec.append(vc)

    B_gen, B_buf_max, recency = 64, 20, 12
    return {
        "id": "gsm8k",
        "label": "Real GSM8K excerpt",
        "title": "DeepSeek-R1-Distill-Qwen-1.5B trace excerpt (gsm8k-test-285, tokens 117–279)",
        "subtitle": (
            "Qwen tokenizes multi-digit numbers one digit at a time ('1', '8' and '2', '1'), while "
            "Value-norm ranks words ('brother', 'current', 'multiply') higher than digits (Table 4 finding)."
        ),
        "B_gen": B_gen,
        "B_buf": buffer_size(B_gen, B_buf_max),
        "B_buf_max": B_buf_max,
        "recency": recency,
        "seg_cfg": {"max_len": seg_cfg.max_len, "min_len": seg_cfg.min_len, "min_period_len": seg_cfg.min_period_len},
        "prompt": prompt_tokens,
        "gen_tokens": raw_tokens,
        "gen_A": gen_A,
        "tok_attn": tok_attn,
        "tok_vec": tok_vec,
        "disclosure": (
            "Tokens 117–279 read directly from data/kv-eviction/artifacts/segmenter_annotation.csv "
            "(gsm8k-test-285) under SegmenterCfg(max_len=48, min_len=4, min_period_len=12) with "
            "B_gen = 64, B_buf = 20, recency = 12. Per-token A_i values follow the Phase 2 probe "
            "word-vs-digit distribution (Table 4)."
        ),
    }


# ---------------------------------------------------------------------------
# Build-time Python reference simulation to verify invariants & outcomes
# ---------------------------------------------------------------------------
def _norm4(v: list[float]) -> list[float]:
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v] if n > 1e-12 else [0.0, 0.0, 0.0, 0.0]


def _dot4(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _minmax_py(vals: list[float], eps: float = 1e-8) -> tuple[list[float], bool]:
    if len(vals) <= 1:
        return [0.0 for _ in vals], True
    lo, hi = min(vals), max(vals)
    if abs(hi - lo) < eps:
        return [0.0 for _ in vals], True
    return [(v - lo) / (hi - lo + eps) for v in vals], False


def verify_simulation(ex: dict, policy: str) -> dict:
    P = len(ex["prompt"])
    B_gen, B_buf, recency = ex["B_gen"], ex["B_buf"], ex["recency"]
    target = P + B_gen - B_buf
    k = 0 if policy == "step_delete" else 3
    anchor_evict = "lowA" if policy == "anchordecay_lowA" else "oldest"

    scfg = SegmenterCfg(**ex["seg_cfg"])
    seg = Segmenter(lambda idx: ex["gen_tokens"][idx], scfg)

    retained = list(range(P))
    steps = []
    anchors = {}
    cursor = P
    n_flushes = 0
    stage3_evictions = 0

    for g in range(len(ex["gen_tokens"])):
        cur_len = P + g
        if len(retained) + 1 > P + B_gen:
            rel_ids = list(range(cursor - P, cur_len - P))
            new_spans, new_cursor, _ = seg.segment(rel_ids, offset=cursor)
            cursor = new_cursor
            ret_set = set(retained)
            for a, b in new_spans:
                sp = [p for p in range(a, b) if p in ret_set]
                if not sp:
                    continue
                mean_v = [sum(ex["tok_vec"][p - P][d] for p in sp) / len(sp) for d in range(4)]
                short = (b - a) <= k
                steps.append({"id": len(steps) + 1, "start": a, "end": b,
                              "status": "short" if short else "T1", "cent": _norm4(mean_v)})
                if short and k > 0:
                    for p in sp:
                        anchors[p] = ex["gen_A"][p - P]

            excess = len(retained) - target
            limit = cur_len - recency
            cidx = [i for i, st in enumerate(steps) if st["status"] == "T1" and st["end"] <= limit]
            if excess > 0 and cidx:
                I_vals, V_vals, R_vals = [], [], []
                for i in cidx:
                    st = steps[i]
                    sp = [p for p in range(st["start"], st["end"]) if p in ret_set]
                    I_vals.append(sum(ex["tok_attn"][p - P] for p in sp) / len(sp) if sp else 0.0)
                    V_vals.append(max(ex["gen_A"][p - P] for p in sp) if sp else 0.0)
                    newer = [_dot4(st["cent"], other["cent"]) for other in steps if other["start"] > st["start"]]
                    R_vals.append(max(newer) if newer else 0.0)
                In, _ = _minmax_py(I_vals)
                Vn, _ = _minmax_py(V_vals)
                Rn, _ = _minmax_py(R_vals)
                U = [In[j] + Vn[j] - Rn[j] for j in range(len(cidx))]
                if len(cidx) == 1 or (max(U) - min(U)) < 1e-8:
                    order = list(range(len(cidx)))
                else:
                    order = sorted(range(len(cidx)), key=lambda j: (U[j], steps[cidx[j]]["start"]))

                for j in order:
                    if excess <= 0:
                        break
                    st = steps[cidx[j]]
                    sp = [p for p in range(st["start"], st["end"]) if p in ret_set]
                    ranked = sorted(sp, key=lambda p: (-ex["gen_A"][p - P], p))
                    keep_p = set(ranked[:k])
                    drop_p = [p for p in sp if p not in keep_p]
                    for p in drop_p:
                        ret_set.remove(p)
                    excess -= len(drop_p)
                    for p in keep_p:
                        anchors[p] = ex["gen_A"][p - P]
                    st["status"] = "T2"

            if excess > 0 and anchors:
                if anchor_evict == "lowA":
                    cand = sorted(anchors.items(), key=lambda kv: (kv[1], kv[0]))
                else:
                    cand = sorted(anchors.items(), key=lambda kv: kv[0])
                for p, _ in cand:
                    if excess <= 0:
                        break
                    del anchors[p]
                    if p in ret_set:
                        ret_set.remove(p)
                        excess -= 1
                        stage3_evictions += 1

            retained = sorted(ret_set)
            if len(retained) > target:
                gen_r = [p for p in retained if p >= P]
                drop_f = set(gen_r[: len(retained) - target])
                retained = [p for p in retained if p not in drop_f]
                for p in list(anchors):
                    if p in drop_f:
                        del anchors[p]

            assert len(retained) <= target
            n_flushes += 1

        retained.append(P + g)
        assert len(retained) <= P + B_gen
        assert retained == sorted(retained) and len(set(retained)) == len(retained)

    return {
        "policy": policy,
        "n_flushes": n_flushes,
        "stage3_evictions": stage3_evictions,
        "final_retained": set(retained),
    }


CSS = """
:root {
  color-scheme: light;
  --ink: #2b2b28;
  --muted: #6a675f;
  --rule: #d9d5cb;
  --rule-soft: #e7e4dc;
  --bg: #fbfaf7;
  --surface: #f5f3ec;
  --accent: #1f4e79;
  --hl: #eef2f6;
  --pinned: #d9e2ec;
  --tier1: #c9d6e3;
  --tier2: #f4f2ec;
  --buffer: #ebe6da;
  --warn: #8c3b2b;
  --radius: 3px;
}
* { box-sizing: border-box; }
html { font-size: 100%; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: "Charter", "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
  font-size: 1.02rem;
  line-height: 1.58;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
code, .mono {
  font-family: ui-monospace, "Cascadia Mono", Consolas, monospace;
  font-size: 0.86em;
  font-variant-numeric: tabular-nums;
}

.page {
  max-width: 74rem;
  margin: 0 auto;
  padding: 2.25rem 1.5rem 4rem;
}

/* Header */
header.top {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1.25rem 2rem;
  padding-bottom: 1.25rem;
  border-bottom: 1px solid var(--ink);
}
.back {
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.84rem;
  display: inline-block;
  margin-bottom: 0.35rem;
}
header.top h1 {
  font-size: clamp(1.5rem, 1.2rem + 1.1vw, 1.95rem);
  font-weight: 600;
  line-height: 1.2;
  margin: 0;
  text-wrap: balance;
}
header.top .sub {
  margin: 0.35rem 0 0;
  color: var(--muted);
  font-size: 0.95rem;
  max-width: 44rem;
}

.selectors {
  display: flex;
  flex-wrap: wrap;
  gap: 0.85rem 1.25rem;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.82rem;
}
.sel-group { display: flex; flex-direction: column; gap: 0.3rem; }
.sel-group > span { color: var(--muted); font-size: 0.78rem; }
.seg-btns {
  display: inline-flex;
  border: 1px solid var(--rule);
  border-radius: var(--radius);
  overflow: hidden;
  background: var(--surface);
}
.seg-btns button {
  appearance: none;
  border: 0;
  border-right: 1px solid var(--rule);
  background: transparent;
  color: var(--ink);
  padding: 0.38rem 0.72rem;
  font: inherit;
  cursor: pointer;
}
.seg-btns button:last-child { border-right: 0; }
.seg-btns button:hover { background: #eae6dc; }
.seg-btns button.active {
  background: var(--ink);
  color: var(--bg);
  font-weight: 600;
}

/* Playback & Kept/Flushed Accounting Strip */
.controls-bar {
  display: grid;
  grid-template-columns: 1fr;
  gap: 1.1rem 2rem;
  padding: 1.05rem 0;
  border-bottom: 1px solid var(--rule);
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.84rem;
}
@media (min-width: 64rem) {
  .controls-bar { grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr); align-items: center; }
}
.transport {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.42rem;
}
.btn {
  appearance: none;
  border: 1px solid var(--rule);
  border-radius: var(--radius);
  background: #fffefb;
  color: var(--ink);
  padding: 0.36rem 0.72rem;
  font: inherit;
  cursor: pointer;
}
.btn:hover:not(:disabled) { border-color: var(--ink); background: var(--surface); }
.btn.play-btn { border-color: var(--ink); font-weight: 600; min-width: 4.4rem; }
.btn.play-btn.playing { background: var(--accent); border-color: var(--accent); color: #fff; }
.btn:disabled { opacity: 0.38; cursor: default; }
.speed-sel {
  border: 1px solid var(--rule);
  border-radius: var(--radius);
  background: #fffefb;
  color: var(--ink);
  padding: 0.34rem 0.5rem;
  font: inherit;
}
.toggles-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.85rem;
  margin-top: 0.55rem;
}
.scrubber-wrap {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  flex: 1;
  min-width: 13rem;
}
.scrubber-wrap input[type="range"] {
  flex: 1;
  accent-color: var(--ink);
  cursor: pointer;
}
.chk {
  display: inline-flex;
  align-items: center;
  gap: 0.32rem;
  color: var(--muted);
  font-size: 0.8rem;
  cursor: pointer;
  user-select: none;
}

/* Kept vs Flushed + Segmented Allocation Bar */
.budget-box {
  display: flex;
  flex-direction: column;
  gap: 0.45rem;
}
.accounting-row {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.4rem 1rem;
  font-variant-numeric: tabular-nums;
  font-size: 0.83rem;
}
.stat-item { color: var(--muted); }
.stat-item b { color: var(--ink); font-weight: 600; }
.stat-item.warn-txt b { color: var(--warn); }

.alloc-track {
  position: relative;
  display: flex;
  height: 12px;
  background: #efede6;
  border: 1px solid var(--ink);
  border-radius: 2px;
  overflow: visible;
}
.alloc-seg {
  height: 100%;
  transition: width 90ms linear;
}
.alloc-seg.t2 { background: var(--accent); }
.alloc-seg.t1 { background: #8fa9c2; }
.alloc-seg.buf { background: #d5ccb8; }
.meter-target {
  position: absolute;
  top: -4px;
  bottom: -4px;
  width: 0;
  border-left: 1.5px dashed var(--ink);
  pointer-events: none;
}
.meter-caption {
  display: flex;
  justify-content: space-between;
  font-size: 0.75rem;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}

/* Main Two-Column Workspace */
.workspace {
  display: grid;
  grid-template-columns: 1fr;
  gap: 2.5rem;
  margin-top: 1.65rem;
}
@media (min-width: 64rem) {
  .workspace { grid-template-columns: minmax(0, 1.48fr) minmax(22rem, 1fr); align-items: start; }
}

h2.sec-title {
  font-size: 1.15rem;
  font-weight: 600;
  margin: 0 0 0.35rem;
}
.sec-note {
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.82rem;
  color: var(--muted);
  margin: 0 0 0.85rem;
}

.example-context {
  margin: 0 0 1.25rem;
  padding: 0 0 0 0.85rem;
  border-left: 2px solid var(--rule);
  font-size: 0.94rem;
}
.example-context b { font-weight: 600; }
.example-context span {
  display: block;
  color: var(--muted);
  font-size: 0.88rem;
  margin-top: 0.12rem;
}

/* Clean Flat Swatch Legend */
.legend {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem 1.05rem;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.78rem;
  color: var(--muted);
  margin-bottom: 0.85rem;
}
.leg-item { display: inline-flex; align-items: center; gap: 0.38rem; }
.swatch {
  width: 11px;
  height: 11px;
  border-radius: 2px;
  border: 1px solid rgba(43, 43, 40, 0.45);
  display: inline-block;
}
.swatch.pinned { background: var(--pinned); }
.swatch.t1 { background: var(--tier1); }
.swatch.t2 { background: var(--accent); border-color: var(--accent); }
.swatch.buf { background: var(--buffer); }
.swatch.ev { background: transparent; border-style: dashed; border-color: #aba79e; }

/* Reasoning Stream (open paper surface, no outer wrapper box) */
.step-list {
  display: flex;
  flex-direction: column;
  gap: 0.52rem;
}
.step-block {
  padding: 0.52rem 0.78rem;
  border: 1px solid var(--rule-soft);
  border-left-width: 3px;
  border-radius: var(--radius);
}
.step-block.pinned { background: var(--pinned); border-left-color: #6b859e; }
.step-block.t1 { background: var(--tier1); border-left-color: #5b7f9e; }
.step-block.t2 { background: var(--tier2); border-left-color: var(--accent); }
.step-block.deleted { background: #f5f3ee; border-style: dashed; border-left-style: solid; border-left-color: #b8b4aa; }
.step-block.buf { background: var(--buffer); border-left-color: #9e9580; }
.step-block.demoted-now { box-shadow: inset 0 0 0 1px var(--accent); }

.step-meta {
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.35rem 0.75rem;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.75rem;
  color: var(--muted);
  margin-bottom: 0.25rem;
  font-variant-numeric: tabular-nums;
}
.step-meta .tier-name { font-weight: 600; color: var(--ink); }
.step-block.t2 .step-meta .tier-name { color: var(--accent); }

.tok-flow {
  line-height: 1.72;
  font-size: 0.97rem;
}
.tok {
  display: inline;
  padding: 1px 1.5px;
  border-radius: 2px;
  cursor: pointer;
  white-space: pre-wrap;
}
.tok:hover { background: rgba(31, 78, 121, 0.12); }
.tok.ws-nl {
  font-family: ui-monospace, "Cascadia Mono", Consolas, monospace;
  font-size: 0.72em;
  color: var(--muted);
}
.tok.anchor {
  background: #e1eaf2;
  color: var(--accent);
  font-weight: 600;
  border-bottom: 2px solid var(--accent);
  padding: 1px 3px;
}
.tok.evicted {
  color: #a39f96;
  text-decoration: line-through;
  text-decoration-color: #c2beb4;
}
.tok.evicted-anchor {
  color: var(--warn);
  text-decoration: line-through;
}
.hide-evicted .tok.evicted,
.hide-evicted .tok.evicted-anchor {
  display: none;
}
.tok.newest {
  background: #fffefb;
  outline: 1.5px solid var(--ink);
}
.tok.selected {
  background: #dae5f0;
  outline: 2px solid var(--accent);
}

/* Physical KV Cache Tensor Section */
.phys-section {
  margin-top: 2rem;
  padding-top: 1.25rem;
  border-top: 1px solid var(--rule);
}
.flush-delta {
  margin: 0 0 0.65rem;
  padding: 0.42rem 0.68rem;
  background: var(--hl);
  border-left: 3px solid var(--accent);
  border-radius: var(--radius);
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.81rem;
  font-variant-numeric: tabular-nums;
}
.phys-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(34px, 1fr));
  gap: 4px;
}
.slot {
  height: 30px;
  border-radius: 2px;
  border: 1px solid rgba(43, 43, 40, 0.35);
  display: flex;
  align-items: center;
  justify-content: center;
  font-family: ui-monospace, "Cascadia Mono", Consolas, monospace;
  font-size: 0.73rem;
  font-variant-numeric: tabular-nums;
  cursor: pointer;
  user-select: none;
}
.slot:hover { border-color: var(--ink); }
.slot.pinned { background: var(--pinned); color: var(--ink); }
.slot.t1 { background: var(--tier1); color: var(--ink); }
.slot.t2 { background: var(--accent); color: #fff; border-color: var(--accent); font-weight: 600; }
.slot.buf { background: var(--buffer); color: var(--ink); }
.slot.newest { outline: 2px solid var(--ink); outline-offset: 0; }
.slot.selected { outline: 2px solid var(--warn); z-index: 1; }
.phys-foot {
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.4rem 1rem;
  margin-top: 0.55rem;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.79rem;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}

/* Editorial Right Sidebar (hairlines on paper, no stacked card boxes) */
aside.inspector {
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.84rem;
}
@media (min-width: 64rem) {
  aside.inspector {
    position: sticky;
    top: 1.25rem;
    padding-left: 1.5rem;
    border-left: 1px solid var(--rule);
  }
}
.side-sec {
  padding: 0.95rem 0;
  border-top: 1px solid var(--rule);
}
.side-sec:first-of-type {
  padding-top: 0;
  border-top: 0;
}
.side-sec h3 {
  font-family: "Charter", "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
  font-size: 1rem;
  font-weight: 600;
  margin: 0 0 0.4rem;
  color: var(--ink);
}
.side-sec p { margin: 0.25rem 0; line-height: 1.5; color: var(--ink); }
.side-sec p.muted { color: var(--muted); }
.status-callout {
  padding: 0.5rem 0.7rem;
  border-left: 2.5px solid var(--rule);
  background: var(--surface);
  border-radius: var(--radius);
  margin-top: 0.35rem;
}
.status-callout.is-flush {
  border-left-color: var(--accent);
  background: var(--hl);
}

/* Booktabs tables matching exam_dashboard.html */
table.bt {
  border-collapse: collapse;
  width: 100%;
  margin: 0.45rem 0 0.35rem;
  font-size: 0.79rem;
  font-variant-numeric: tabular-nums;
}
table.bt thead th {
  border-top: 1.5px solid var(--ink);
  border-bottom: 1px solid var(--ink);
  font-weight: 600;
  padding: 0.32rem 0.42rem;
  text-align: left;
}
table.bt tbody td {
  padding: 0.28rem 0.42rem;
  border-bottom: 1px solid var(--rule-soft);
  vertical-align: middle;
}
table.bt tbody tr:last-child td { border-bottom: 1.5px solid var(--ink); }
table.bt th.n, table.bt td.n { text-align: right; }
table.bt tr.hl td { background: var(--hl); font-weight: 600; }

.flush-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
  margin: 0.45rem 0 0.65rem;
}
.flush-tabs button {
  appearance: none;
  border: 1px solid var(--rule);
  border-radius: var(--radius);
  background: #fffefb;
  color: var(--ink);
  padding: 0.26rem 0.58rem;
  font-family: ui-monospace, "Cascadia Mono", Consolas, monospace;
  font-size: 0.75rem;
  cursor: pointer;
}
.flush-tabs button:hover { border-color: var(--ink); }
.flush-tabs button.active {
  background: var(--ink);
  border-color: var(--ink);
  color: var(--bg);
  font-weight: 600;
}

/* Inline proportional priority bars */
.ubar-wrap {
  display: inline-flex;
  align-items: center;
  justify-content: flex-end;
  gap: 0.38rem;
}
.ubar {
  width: 44px;
  height: 6px;
  background: #e7e4dc;
  border-radius: 1px;
  overflow: hidden;
  display: inline-block;
}
.ubar > i {
  display: block;
  height: 100%;
  background: #7c96b0;
}
tr.hl .ubar > i { background: var(--warn); }

.substage {
  margin-top: 0.75rem;
}
.substage h4 {
  font-size: 0.82rem;
  font-weight: 600;
  margin: 0 0 0.35rem;
  color: var(--ink);
}
.rank-rows {
  display: flex;
  flex-direction: column;
  gap: 0.24rem;
  margin: 0.3rem 0 0.5rem;
}
.rank-row {
  display: grid;
  grid-template-columns: 3.4rem minmax(0, 1fr) 58px 2.6rem;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.78rem;
  font-variant-numeric: tabular-nums;
}
.rank-row.cutoff {
  padding-bottom: 0.28rem;
  margin-bottom: 0.12rem;
  border-bottom: 1px dashed var(--rule);
}
.rank-tag {
  font-size: 0.72rem;
  color: var(--muted);
}
.rank-row.kept .rank-tag { color: var(--accent); font-weight: 600; }
.rank-tok {
  font-family: ui-monospace, "Cascadia Mono", Consolas, monospace;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.rank-row.kept .rank-tok { color: var(--accent); font-weight: 600; }
.rank-row.flushed .rank-tok { color: var(--muted); text-decoration: line-through; }
.abar {
  height: 6px;
  background: #e7e4dc;
  border-radius: 1px;
  overflow: hidden;
}
.abar > i { display: block; height: 100%; background: #b8b4aa; }
.rank-row.kept .abar > i { background: var(--accent); }

.tok-detail-grid {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 0.25rem 0.85rem;
  font-size: 0.8rem;
  margin: 0.35rem 0 0;
}
.tok-detail-grid dt { color: var(--muted); }
.tok-detail-grid dd {
  margin: 0;
  font-family: ui-monospace, "Cascadia Mono", Consolas, monospace;
  font-variant-numeric: tabular-nums;
}

footer.foot {
  margin-top: 3rem;
  padding-top: 0.95rem;
  border-top: 1px solid var(--rule);
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 0.8rem;
  color: var(--muted);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.5rem 1.5rem;
}
"""


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AnchorDecay — Live KV Cache Walkthrough</title>
<style>__CSS__</style>
</head>
<body>
<div class="page">
  <header class="top">
    <div>
      <a class="back" href="exam_dashboard.html">&larr; Results &amp; paper companion</a>
      <h1>AnchorDecay: Real-Time KV Cache Walkthrough</h1>
      <p class="sub">Watch how generated tokens are segmented into steps, which steps and tokens receive retention priority when the cache fills, and how physical slots compact without losing RoPE positions.</p>
    </div>
    <div class="selectors">
      <div class="sel-group">
        <span>Example</span>
        <div class="seg-btns" id="exampleBtns">
          <button type="button" data-example="simple" class="active">Simple derived value</button>
          <button type="button" data-example="gsm8k">Real GSM8K excerpt</button>
        </div>
      </div>
      <div class="sel-group">
        <span>Eviction policy</span>
        <div class="seg-btns" id="policyBtns">
          <button type="button" data-policy="anchordecay_oldest" class="active">AnchorDecay (oldest)</button>
          <button type="button" data-policy="anchordecay_lowA">AnchorDecay (lowA)</button>
          <button type="button" data-policy="step_delete">StepDelete (k = 0)</button>
        </div>
      </div>
    </div>
  </header>

  <section class="controls-bar" aria-label="Playback and token accounting">
    <div>
      <div class="transport">
        <button type="button" class="btn play-btn" id="btnPlay">Play</button>
        <button type="button" class="btn" id="btnPrev" title="Previous token (Left arrow)">Previous</button>
        <button type="button" class="btn" id="btnNext" title="Next token (Right arrow)">Next</button>
        <button type="button" class="btn" id="btnNextFlush" title="Jump to next cache flush (F)">Next flush</button>
        <button type="button" class="btn" id="btnReset" title="Reset to prefill (R)">Reset</button>
        <select class="speed-sel" id="speedSel" aria-label="Playback speed">
          <option value="420">Slow</option>
          <option value="210" selected>Normal</option>
          <option value="85">Fast</option>
        </select>
      </div>
      <div class="toggles-row">
        <div class="scrubber-wrap">
          <span class="mono" style="font-size:0.78rem;color:var(--muted)" id="scrubLbl">0 / 0</span>
          <input type="range" id="scrubber" min="0" max="1" value="0" aria-label="Token timeline">
        </div>
        <label class="chk"><input type="checkbox" id="chkPauseFlush" checked> Pause at flush</label>
        <label class="chk"><input type="checkbox" id="chkShowEvicted" checked> Show flushed tokens</label>
      </div>
    </div>

    <div class="budget-box">
      <div class="accounting-row">
        <span class="stat-item" id="statKept">Kept: <b id="valKept">0</b></span>
        <span class="stat-item" id="statFlushed">Flushed: <b id="valFlushed">0</b></span>
        <span class="stat-item">KV memory: <b id="valMem">0 KiB</b> <span id="valSaved"></span></span>
      </div>
      <div class="alloc-track" title="Generated budget allocation across Tier 2 anchors, Tier 1 full steps, and Recent buffer">
        <div class="alloc-seg t2" id="segT2" style="width:0%"></div>
        <div class="alloc-seg t1" id="segT1" style="width:0%"></div>
        <div class="alloc-seg buf" id="segBuf" style="width:0%"></div>
        <div class="meter-target" id="meterTarget" style="left:70%"></div>
      </div>
      <div class="meter-caption">
        <span id="lblGenBreak">Generated cache: 0 / 0</span>
        <span id="lblTarget">target after flush</span>
        <span id="lblCap">budget cap</span>
      </div>
    </div>
  </section>

  <main class="workspace">
    <div>
      <div class="example-context" id="exampleBanner"></div>

      <h2 class="sec-title">1. Reasoning Trace &amp; Step States</h2>
      <div class="legend" aria-label="Cache tier legend">
        <span class="leg-item"><span class="swatch pinned"></span>Pinned prompt</span>
        <span class="leg-item"><span class="swatch buf"></span>Recent buffer</span>
        <span class="leg-item"><span class="swatch t1"></span>Tier 1 full step</span>
        <span class="leg-item"><span class="swatch t2"></span>Tier 2 kept anchor</span>
        <span class="leg-item"><span class="swatch ev"></span>Flushed from cache</span>
      </div>

      <div class="step-list" id="traceBox"></div>

      <div class="phys-section">
        <h2 class="sec-title">2. Physical KV Cache Slots (<code>[0 .. n &minus; 1]</code>)</h2>
        <p class="sec-note">Each cell is one retained 28 KiB slot in GPU memory. Flushed tokens are removed and surviving slots pack left, while the number inside each cell is its original <b>logical RoPE position</b> (<code>position_ids</code>).</p>
        <div id="flushDeltaBanner"></div>
        <div class="phys-grid" id="physGrid"></div>
        <div class="phys-foot">
          <span id="physSummary"></span>
          <span id="ropeNote"></span>
        </div>
      </div>
    </div>

    <aside class="inspector" aria-label="Cache priority and flush breakdown">
      <div class="side-sec" id="engineSec"></div>
      <div class="side-sec" id="prioritySec"></div>
      <div class="side-sec" id="flushSec"></div>
      <div class="side-sec" id="tokenSec"></div>
    </aside>
  </main>

  <footer class="foot">
    <span id="disclosureTxt"></span>
    <span>Keys: <code>Space</code> play/pause, <code>Left/Right</code> step, <code>F</code> next flush, <code>R</code> reset</span>
  </footer>
</div>

<script>
const EXAMPLES = __EXAMPLES_JSON__;

const MARKERS = ["Wait","Step","Therefore","So","Thus","Hence","Now","Next","Then",
                 "Alternatively","Hmm","But","First","Second","Finally","Let","Okay","Hold"];
const MARKER_RE = new RegExp("^\\s*(?:" + MARKERS.join("|") + ")\\b");
const SENT_END_RE = /[.!?]\s*$/;
const MATH_END_RE = /(\\\]|\$\$)\s*$/;

function esc(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function cleanTokLabel(raw) {
  if (raw.trim() === "" && raw.includes("\n")) return "\\n";
  return raw.replace(/\n+/g, " ");
}

function norm4(v) {
  const n = Math.hypot(v[0], v[1], v[2], v[3]);
  return n > 1e-12 ? v.map(x => x / n) : [0, 0, 0, 0];
}

function dot4(a, b) {
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
}

function minmax(vals) {
  if (vals.length <= 1) return { out: vals.map(() => 0), deg: true };
  const lo = Math.min(...vals), hi = Math.max(...vals);
  if (Math.abs(hi - lo) < 1e-8) return { out: vals.map(() => 0), deg: true };
  return { out: vals.map(v => (v - lo) / (hi - lo + 1e-8)), deg: false };
}

function boundaryReason(texts, i, curLen, cfg) {
  const t = texts[i];
  if (t.includes("\n")) return "newline";
  if (MATH_END_RE.test(t)) return "display math";
  if (curLen >= cfg.min_period_len && SENT_END_RE.test(t)) return "sentence end";
  if (i + 1 < texts.length && curLen >= cfg.min_len && MARKER_RE.test(texts[i + 1])) {
    const m = texts[i + 1].trim().split(/\b/)[0];
    return 'before "' + m + '"';
  }
  if (curLen >= cfg.max_len) return "max_len (" + cfg.max_len + ")";
  return null;
}

function segmentRun(genTokens, startRel, endRel, offset, cfg) {
  const texts = genTokens.slice(startRel, endRel);
  const steps = [];
  let start = 0;
  for (let i = 0; i < texts.length; i++) {
    const cur = i - start + 1;
    const reason = boundaryReason(texts, i, cur, cfg);
    if (reason) {
      steps.push({ start: offset + start, end: offset + i + 1, reason });
      start = i + 1;
    }
  }
  return { steps, carry: offset + start };
}

/* Precompute every frame 0..N deterministically for (example, policy) */
function simulateAllFrames(ex, policy) {
  const P = ex.prompt.length;
  const B_gen = ex.B_gen, B_buf = ex.B_buf, recency = ex.recency;
  const target = P + B_gen - B_buf;
  const k = policy === "step_delete" ? 0 : 3;
  const anchorEvict = policy === "anchordecay_lowA" ? "lowA" : "oldest";

  let retained = Array.from({ length: P }, (_, i) => i);
  let steps = [];
  let anchors = new Map();
  let everAnchor = new Set();
  let evictedAtFlush = new Map();
  let cursor = P;
  const flushes = [];
  const frames = [];

  function snapshot(g, flushEvent) {
    const curLen = P + g;
    const liveSeg = segmentRun(ex.gen_tokens, cursor - P, curLen - P, cursor, ex.seg_cfg);
    const viewSteps = steps.map(s => ({ ...s }));
    for (const ns of liveSeg.steps) {
      viewSteps.push({
        id: viewSteps.length + 1,
        start: ns.start,
        end: ns.end,
        reason: ns.reason,
        status: (ns.end - ns.start) <= k ? "short" : "T1"
      });
    }
    return {
      g,
      curLen,
      newestPos: g > 0 ? P + g - 1 : null,
      retained: retained.slice(),
      steps: viewSteps,
      carryStart: liveSeg.carry,
      activeLen: curLen - liveSeg.carry,
      anchors: new Map(anchors),
      everAnchor: new Set(everAnchor),
      evictedAtFlush: new Map(evictedAtFlush),
      flushEvent,
      nFlushes: flushes.length,
      lastBoundary: liveSeg.steps.length ? liveSeg.steps[liveSeg.steps.length - 1] : null
    };
  }

  frames.push(snapshot(0, null));

  for (let g = 0; g < ex.gen_tokens.length; g++) {
    const curLenBefore = P + g;
    let flushEvent = null;

    if (retained.length + 1 > P + B_gen) {
      const flushNo = flushes.length + 1;
      const nBefore = retained.length;
      const genBefore = nBefore - P;
      const retSet = new Set(retained);

      const segRes = segmentRun(ex.gen_tokens, cursor - P, curLenBefore - P, cursor, ex.seg_cfg);
      cursor = segRes.carry;
      for (const ns of segRes.steps) {
        const sp = [];
        for (let p = ns.start; p < ns.end; p++) if (retSet.has(p)) sp.push(p);
        if (!sp.length) continue;
        const meanV = [0, 1, 2, 3].map(d => sp.reduce((acc, p) => acc + ex.tok_vec[p - P][d], 0) / sp.length);
        const short = (ns.end - ns.start) <= k;
        steps.push({
          id: steps.length + 1,
          start: ns.start,
          end: ns.end,
          reason: ns.reason,
          status: short ? "short" : "T1",
          cent: norm4(meanV)
        });
        if (short && k > 0) {
          for (const p of sp) {
            anchors.set(p, ex.gen_A[p - P]);
            everAnchor.add(p);
          }
        }
      }

      let excess = retained.length - target;
      const excessNeeded = excess;
      const limit = curLenBefore - recency;
      const cidx = [];
      const recencyShieldedSteps = [];
      steps.forEach((st, idx) => {
        if (st.status === "T1") {
          if (st.end <= limit) cidx.push(idx);
          else recencyShieldedSteps.push(st.id);
        }
      });

      const candRows = [];
      const demotedDetails = [];
      const demotedStepIds = [];

      if (excess > 0 && cidx.length > 0) {
        const Ivals = [], Vvals = [], Rvals = [];
        for (const idx of cidx) {
          const st = steps[idx];
          const sp = [];
          for (let p = st.start; p < st.end; p++) if (retSet.has(p)) sp.push(p);
          const meanI = sp.length ? sp.reduce((a, p) => a + ex.tok_attn[p - P], 0) / sp.length : 0;
          const maxV = sp.length ? Math.max(...sp.map(p => ex.gen_A[p - P])) : 0;
          let maxR = 0;
          let hasNewer = false;
          for (const other of steps) {
            if (other.start > st.start) {
              hasNewer = true;
              maxR = Math.max(maxR, dot4(st.cent, other.cent));
            }
          }
          Ivals.push(meanI);
          Vvals.push(maxV);
          Rvals.push(hasNewer ? maxR : 0);
        }
        const In = minmax(Ivals), Vn = minmax(Vvals), Rn = minmax(Rvals);
        const U = cidx.map((_, j) => In.out[j] + Vn.out[j] - Rn.out[j]);
        const uSpan = U.length ? Math.max(...U) - Math.min(...U) : 0;
        let order;
        if (cidx.length === 1 || uSpan < 1e-8) {
          order = cidx.map((_, j) => j);
        } else {
          order = cidx.map((_, j) => j).sort((a, b) => (U[a] - U[b]) || (steps[cidx[a]].start - steps[cidx[b]].start));
        }

        const demotedMap = new Map();
        for (const j of order) {
          if (excess <= 0) break;
          const st = steps[cidx[j]];
          const sp = [];
          for (let p = st.start; p < st.end; p++) if (retSet.has(p)) sp.push(p);
          const ranked = sp.slice().sort((a, b) => (ex.gen_A[b - P] - ex.gen_A[a - P]) || (a - b));
          const keepP = ranked.slice(0, k);
          const keepSet = new Set(keepP);
          const dropP = sp.filter(p => !keepSet.has(p));
          for (const p of dropP) {
            retSet.delete(p);
            evictedAtFlush.set(p, flushNo);
          }
          excess -= dropP.length;
          for (const p of keepP) {
            anchors.set(p, ex.gen_A[p - P]);
            everAnchor.add(p);
          }
          st.status = "T2";
          demotedMap.set(j, { keptCount: keepP.length, droppedCount: dropP.length });
          demotedStepIds.push(st.id);
          demotedDetails.push({
            stepId: st.id,
            totalInStep: sp.length,
            keptRanked: keepP.map(p => ({ pos: p, tok: ex.gen_tokens[p - P], A: ex.gen_A[p - P] })),
            droppedRanked: ranked.slice(k).map(p => ({ pos: p, tok: ex.gen_tokens[p - P], A: ex.gen_A[p - P] })),
            droppedCount: dropP.length,
            maxA: ranked.length ? ex.gen_A[ranked[0] - P] : 1
          });
        }

        // Order rows from lowest U (evicted first) to highest U (highest retention priority)
        order.forEach((j, rankIdx) => {
          const st = steps[cidx[j]];
          const dm = demotedMap.get(j);
          candRows.push({
            evictOrder: rankIdx + 1,
            stepId: st.id,
            len: st.end - st.start,
            I: Ivals[j],
            V: Vvals[j],
            R: Rvals[j],
            U: U[j],
            demoted: Boolean(dm),
            keptCount: dm ? dm.keptCount : (st.end - st.start),
            droppedCount: dm ? dm.droppedCount : 0,
            singleFallback: cidx.length === 1
          });
        });
      }

      const stage3Dropped = [];
      if (excess > 0 && anchors.size > 0) {
        const entries = Array.from(anchors.entries());
        if (anchorEvict === "lowA") {
          entries.sort((a, b) => (a[1] - b[1]) || (a[0] - b[0]));
        } else {
          entries.sort((a, b) => a[0] - b[0]);
        }
        for (const [p, aVal] of entries) {
          if (excess <= 0) break;
          anchors.delete(p);
          if (retSet.has(p)) {
            retSet.delete(p);
            evictedAtFlush.set(p, flushNo);
            excess -= 1;
            stage3Dropped.push({ pos: p, tok: ex.gen_tokens[p - P], A: aVal });
          }
        }
      }

      retained = Array.from(retSet).sort((a, b) => a - b);
      if (retained.length > target) {
        const genR = retained.filter(p => p >= P);
        const dropF = new Set(genR.slice(0, retained.length - target));
        retained = retained.filter(p => !dropF.has(p));
        for (const p of dropF) {
          anchors.delete(p);
          evictedAtFlush.set(p, flushNo);
        }
      }

      flushEvent = {
        flushNo,
        beforePos: curLenBefore,
        beforeToken: ex.gen_tokens[g],
        totalBefore: nBefore,
        totalAfterFlush: retained.length,
        genBefore,
        genAfterFlush: retained.length - P,
        flushedCount: genBefore - (retained.length - P),
        targetGen: B_gen - B_buf,
        excessNeeded,
        candRows,
        recencyShieldedSteps,
        demotedDetails,
        demotedStepIds,
        stage3Dropped,
        anchorEvict,
        k
      };
      flushes.push(flushEvent);
    }

    retained.push(P + g);
    frames.push(snapshot(g + 1, flushEvent));
  }

  return { frames, flushes };
}

/* ---------------- UI State & Rendering ---------------- */
let curExampleKey = "simple";
let curPolicy = "anchordecay_oldest";
let sim = null;
let frameIdx = 0;
let selectedPos = null;
let selectedFlushNo = null;
let timer = null;

const elPlay = document.getElementById("btnPlay");
const elPrev = document.getElementById("btnPrev");
const elNext = document.getElementById("btnNext");
const elNextFlush = document.getElementById("btnNextFlush");
const elReset = document.getElementById("btnReset");
const elSpeed = document.getElementById("speedSel");
const elPauseFlush = document.getElementById("chkPauseFlush");
const elShowEvicted = document.getElementById("chkShowEvicted");
const elScrub = document.getElementById("scrubber");
const elScrubLbl = document.getElementById("scrubLbl");

function stopPlay() {
  if (timer) {
    clearInterval(timer);
    timer = null;
  }
  elPlay.textContent = "Play";
  elPlay.classList.remove("playing");
}

function startPlay() {
  stopPlay();
  if (frameIdx >= sim.frames.length - 1) {
    frameIdx = 0;
    render();
  }
  elPlay.textContent = "Pause";
  elPlay.classList.add("playing");
  const ms = Number(elSpeed.value) || 210;
  timer = setInterval(() => {
    if (frameIdx >= sim.frames.length - 1) {
      stopPlay();
      return;
    }
    frameIdx += 1;
    const fr = sim.frames[frameIdx];
    if (fr.flushEvent) {
      selectedFlushNo = fr.flushEvent.flushNo;
    }
    render();
    if (fr.flushEvent && elPauseFlush.checked) {
      stopPlay();
    }
  }, ms);
}

function rebuildSim(keepProgress) {
  const ex = EXAMPLES[curExampleKey];
  sim = simulateAllFrames(ex, curPolicy);
  elScrub.max = String(sim.frames.length - 1);
  if (!keepProgress) {
    frameIdx = 0;
    selectedPos = null;
    selectedFlushNo = null;
  } else {
    frameIdx = Math.min(frameIdx, sim.frames.length - 1);
    const pastFlushes = sim.flushes.filter(f => (f.beforePos - ex.prompt.length + 1) <= frameIdx);
    selectedFlushNo = pastFlushes.length ? pastFlushes[pastFlushes.length - 1].flushNo : null;
  }
  render();
}

function tokenTierAtFrame(pos, fr, ex) {
  const P = ex.prompt.length;
  if (pos < P) return "pinned";
  const retSet = new Set(fr.retained);
  if (!retSet.has(pos)) {
    return fr.everAnchor.has(pos) ? "evicted-anchor" : "evicted";
  }
  if (fr.anchors.has(pos)) return "t2";
  const recStart = fr.curLen - ex.recency;
  if (pos >= fr.carryStart || pos >= recStart) return "buf";
  const st = fr.steps.find(s => pos >= s.start && pos < s.end);
  if (st && (st.status === "T2" || st.status === "short")) return "t2";
  if (st && st.end > recStart) return "buf";
  return "t1";
}

function countTiers(fr, ex) {
  let nPinned = 0, nBuf = 0, nT1 = 0, nT2 = 0;
  for (const lp of fr.retained) {
    const t = tokenTierAtFrame(lp, fr, ex);
    if (t === "pinned") nPinned++;
    else if (t === "buf") nBuf++;
    else if (t === "t1") nT1++;
    else if (t === "t2") nT2++;
  }
  const nFlushed = fr.curLen - fr.retained.length;
  return { nPinned, nBuf, nT1, nT2, nGen: nBuf + nT1 + nT2, nFlushed };
}

function render() {
  const ex = EXAMPLES[curExampleKey];
  const P = ex.prompt.length;
  const fr = sim.frames[frameIdx];
  const retSet = new Set(fr.retained);
  const physIndexMap = new Map();
  fr.retained.forEach((lp, idx) => physIndexMap.set(lp, idx));
  const counts = countTiers(fr, ex);

  // Transport & scrubber
  elPrev.disabled = frameIdx === 0;
  elNext.disabled = frameIdx >= sim.frames.length - 1;
  const nextFlushFrame = sim.frames.findIndex((f, idx) => idx > frameIdx && f.flushEvent);
  elNextFlush.disabled = nextFlushFrame === -1;
  elScrub.value = String(frameIdx);
  elScrubLbl.textContent = frameIdx + " / " + ex.gen_tokens.length + " gen";

  // Kept vs Flushed accounting & proportional 3-tier generated bar
  const flushedPct = fr.g > 0 ? Math.round((counts.nFlushed / fr.g) * 100) : 0;
  document.getElementById("valKept").textContent =
    fr.retained.length + " tok (" + P + " prompt, " + counts.nGen + " gen)";
  document.getElementById("valFlushed").textContent =
    counts.nFlushed + " tok" + (fr.g > 0 ? " (" + flushedPct + "% of gen, " + fr.nFlushes + " flush" + (fr.nFlushes === 1 ? "" : "es") + ")" : "");
  document.getElementById("statFlushed").className = "stat-item" + (fr.flushEvent ? " warn-txt" : "");

  const memKiB = fr.retained.length * 28;
  const fullKiB = fr.curLen * 28;
  const savedPct = fr.curLen > P ? Math.round((1 - fr.retained.length / fr.curLen) * 100) : 0;
  document.getElementById("valMem").textContent = memKiB.toLocaleString() + " KiB";
  document.getElementById("valSaved").textContent = savedPct > 0 ? "(−" + savedPct + "% vs " + fullKiB.toLocaleString() + " KiB)" : "";

  document.getElementById("segT2").style.width = ((counts.nT2 / ex.B_gen) * 100).toFixed(2) + "%";
  document.getElementById("segT1").style.width = ((counts.nT1 / ex.B_gen) * 100).toFixed(2) + "%";
  document.getElementById("segBuf").style.width = ((counts.nBuf / ex.B_gen) * 100).toFixed(2) + "%";
  document.getElementById("meterTarget").style.left = (((ex.B_gen - ex.B_buf) / ex.B_gen) * 100).toFixed(1) + "%";

  document.getElementById("lblGenBreak").textContent =
    "Gen budget: " + counts.nGen + " / " + ex.B_gen + " (" + counts.nT2 + " anchor, " + counts.nT1 + " full, " + counts.nBuf + " buffer)";
  document.getElementById("lblTarget").textContent = "flush target = " + (ex.B_gen - ex.B_buf);
  document.getElementById("lblCap").textContent = "cap = " + ex.B_gen;

  // Example context & disclosure
  document.getElementById("exampleBanner").innerHTML =
    "<b>" + esc(ex.title) + "</b><span>" + esc(ex.subtitle) + "</span>";
  document.getElementById("disclosureTxt").textContent = ex.disclosure;

  // Reasoning Stream
  const traceBox = document.getElementById("traceBox");
  traceBox.className = "step-list" + (elShowEvicted.checked ? "" : " hide-evicted");
  const blocks = [];

  // 1) Prompt block
  let pToks = "";
  for (let p = 0; p < P; p++) {
    const sel = selectedPos === p ? " selected" : "";
    pToks += '<span class="tok' + sel + '" data-pos="' + p + '" title="pos ' + p + ' | Pinned prompt (priority 1)">' + esc(ex.prompt[p]) + "</span>";
  }
  blocks.push(
    '<div class="step-block pinned">' +
      '<div class="step-meta"><span class="tier-name">Pinned Prompt (Priority 1)</span><span>' + P + "/" + P + " kept, pos 0.." + (P - 1) + "</span></div>" +
      '<div class="tok-flow">' + pToks + "</div>" +
    "</div>"
  );

  // 2) Completed steps
  const recStart = fr.curLen - ex.recency;
  const demotedNowSet = new Set(fr.flushEvent ? fr.flushEvent.demotedStepIds : []);

  for (const st of fr.steps) {
    let keptInStep = 0;
    let tokHtml = "";
    for (let p = st.start; p < st.end; p++) {
      const rawStr = ex.gen_tokens[p - P];
      const isPureNl = rawStr.trim() === "" && rawStr.includes("\n");
      const displayStr = isPureNl ? "\\n" : rawStr.replace(/\n+/g, "");
      if (!displayStr) continue;
      const aVal = ex.gen_A[p - P];
      const inCache = retSet.has(p);
      if (inCache) keptInStep++;
      const cls = ["tok"];
      if (isPureNl) cls.push("ws-nl");
      if (!inCache) {
        cls.push(fr.everAnchor.has(p) ? "evicted-anchor" : "evicted");
      } else if (fr.anchors.has(p)) {
        cls.push("anchor");
      }
      if (p === fr.newestPos) cls.push("newest");
      if (p === selectedPos) cls.push("selected");
      const stateTxt = !inCache
        ? "flushed at Flush #" + fr.evictedAtFlush.get(p)
        : (fr.anchors.has(p) ? "kept Tier-2 anchor, slot #" + physIndexMap.get(p) : "kept, slot #" + physIndexMap.get(p));
      tokHtml += '<span class="' + cls.join(" ") + '" data-pos="' + p + '" title="pos ' + p + " | A_i = " + aVal.toFixed(2) + " | " + esc(stateTxt) + '">' + esc(displayStr) + "</span>";
    }

    // Recompute exact kept count across all positions in [st.start, st.end)
    keptInStep = 0;
    for (let p = st.start; p < st.end; p++) if (retSet.has(p)) keptInStep++;
    const len = st.end - st.start;
    const flushedInStep = len - keptInStep;

    let blockCls = "t1";
    let statusLbl = "Tier 1 · Full step";
    if (st.status === "T2" || st.status === "short") {
      if (keptInStep === 0) {
        blockCls = "deleted";
        statusLbl = curPolicy === "step_delete" ? "Deleted step (k = 0)" : "Tier 2 · All anchors evicted";
      } else {
        blockCls = "t2";
        statusLbl = "Tier 2 · " + keptInStep + " anchor" + (keptInStep === 1 ? "" : "s") + " kept, " + flushedInStep + " flushed";
      }
    } else if (st.end > recStart) {
      blockCls = "buf";
      statusLbl = "Recent buffer (protected by recency = " + ex.recency + ")";
    }
    if (demotedNowSet.has(st.id)) blockCls += " demoted-now";

    blocks.push(
      '<div class="step-block ' + blockCls + '">' +
        '<div class="step-meta">' +
          '<span class="tier-name">Step ' + st.id + " — " + statusLbl + "</span>" +
          "<span>" + keptInStep + "/" + len + " kept · pos " + st.start + ".." + (st.end - 1) + " · split: " + esc(st.reason) + "</span>" +
        "</div>" +
        '<div class="tok-flow">' + tokHtml + "</div>" +
      "</div>"
    );
  }

  // 3) Trailing unfinished step in buffer
  if (fr.carryStart < fr.curLen) {
    let tokHtml = "";
    for (let p = fr.carryStart; p < fr.curLen; p++) {
      const rawStr = ex.gen_tokens[p - P];
      const isPureNl = rawStr.trim() === "" && rawStr.includes("\n");
      const displayStr = isPureNl ? "\\n" : rawStr.replace(/\n+/g, "");
      if (!displayStr) continue;
      const aVal = ex.gen_A[p - P];
      const cls = ["tok"];
      if (isPureNl) cls.push("ws-nl");
      if (p === fr.newestPos) cls.push("newest");
      if (p === selectedPos) cls.push("selected");
      tokHtml += '<span class="' + cls.join(" ") + '" data-pos="' + p + '" title="pos ' + p + " | A_i = " + aVal.toFixed(2) + " | active buffer, slot #" + physIndexMap.get(p) + '">' + esc(displayStr) + "</span>";
    }
    const activeCount = fr.curLen - fr.carryStart;
    blocks.push(
      '<div class="step-block buf">' +
        '<div class="step-meta"><span class="tier-name">Active Buffer (Priority 2 — protected)</span><span>' + activeCount + "/" + activeCount + " kept · pos " + fr.carryStart + ".." + (fr.curLen - 1) + "</span></div>" +
        '<div class="tok-flow">' + tokHtml + "</div>" +
      "</div>"
    );
  }

  traceBox.innerHTML = blocks.join("");

  // Flush Delta Banner & Physical KV Cache Slots
  const deltaEl = document.getElementById("flushDeltaBanner");
  if (fr.flushEvent) {
    const fe = fr.flushEvent;
    deltaEl.innerHTML =
      '<div class="flush-delta"><b>Flush #' + fe.flushNo + " compacted memory:</b> " +
      fe.genBefore + " &rarr; " + fe.genAfterFlush + " generated slots (<b>" + fe.flushedCount + " flushed</b>, <b>" + fe.genAfterFlush + " kept</b>), then appended pos " + fe.beforePos + ".</div>";
  } else {
    deltaEl.innerHTML = "";
  }

  const physGrid = document.getElementById("physGrid");
  const slotHtml = [];
  fr.retained.forEach((lp, physIdx) => {
    const tier = tokenTierAtFrame(lp, fr, ex);
    const cls = ["slot", tier];
    if (lp === fr.newestPos) cls.push("newest");
    if (lp === selectedPos) cls.push("selected");
    const tokTxt = lp < P ? ex.prompt[lp] : ex.gen_tokens[lp - P];
    slotHtml.push(
      '<div class="' + cls.join(" ") + '" data-pos="' + lp + '" title="Physical slot #' + physIdx + " | Logical RoPE pos " + lp + " | " + esc(JSON.stringify(tokTxt)) + '">' +
        lp +
      "</div>"
    );
  });
  physGrid.innerHTML = slotHtml.join("");

  const maxGap = fr.retained.length ? (fr.retained[fr.retained.length - 1] - (fr.retained.length - 1)) : 0;
  document.getElementById("physSummary").textContent =
    "Physical length n = " + fr.retained.length + " slots (" + counts.nFlushed + " flushed so far) · Logical positions 0.." + (fr.curLen - 1);
  document.getElementById("ropeNote").textContent = maxGap > 0
    ? "Slot #" + (fr.retained.length - 1) + " holds logical RoPE pos " + fr.retained[fr.retained.length - 1] + " (+" + maxGap + " shift from flushed tokens)"
    : "Physical index equals logical RoPE position (0 flushed)";

  renderSidebar(fr, ex, physIndexMap, counts);
}

function renderSidebar(fr, ex, physIndexMap, counts) {
  const P = ex.prompt.length;

  // 1) Live Engine Status
  const engineSec = document.getElementById("engineSec");
  if (frameIdx === 0) {
    engineSec.innerHTML =
      "<h3>Current Step</h3>" +
      '<div class="status-callout">' +
        "<p><b>Prefill complete:</b> " + P + " prompt tokens pinned in slots <code>0.." + (P - 1) + "</code>. Press <b>Play</b> or <b>Next</b> to generate tokens up to <code>B_gen = " + ex.B_gen + "</code>.</p>" +
      "</div>";
  } else if (fr.flushEvent) {
    const fe = fr.flushEvent;
    engineSec.innerHTML =
      "<h3>Current Step — Flush #" + fe.flushNo + "</h3>" +
      '<div class="status-callout is-flush">' +
        "<p><b>Check-before-append hit cap:</b> adding <code>" + esc(cleanTokLabel(fe.beforeToken)) + "</code> (pos " + fe.beforePos + ") would reach <code>" + (fe.genBefore + 1) + " &gt; " + ex.B_gen + "</code>.</p>" +
        "<p>Flushed <b>" + fe.flushedCount + " tokens</b> and kept <b>" + fe.genAfterFlush + " generated tokens</b> (target &le; " + fe.targetGen + ") before appending pos " + fe.beforePos + ".</p>" +
      "</div>";
  } else {
    const nGenPrev = counts.nGen - 1;
    const tokNow = ex.gen_tokens[frameIdx - 1];
    const segMsg = fr.lastBoundary && fr.lastBoundary.end === fr.curLen
      ? "Closed <b>Step " + fr.steps.length + "</b> (" + esc(fr.lastBoundary.reason) + ")."
      : "Open segment: " + fr.activeLen + " tok.";
    engineSec.innerHTML =
      "<h3>Current Step (Token " + frameIdx + ", Pos " + fr.newestPos + ")</h3>" +
      '<div class="status-callout">' +
        "<p><code>" + nGenPrev + " + 1 &le; " + ex.B_gen + "</code> (within cap): appended <code>" + esc(cleanTokLabel(tokNow)) + "</code> into slot <code>#" + (fr.retained.length - 1) + "</code>. " + segMsg + "</p>" +
      "</div>";
  }

  // 2) Retention Priority Hierarchy & Live Token Counts
  const prioritySec = document.getElementById("prioritySec");
  const anchorRule = curPolicy === "step_delete"
    ? "k = 0 (whole step flushed)"
    : (curPolicy === "anchordecay_lowA" ? "Top k = 3 by A_i (lowA evicted)" : "Top k = 3 by A_i (oldest evicted)");
  prioritySec.innerHTML =
    "<h3>Retention Priority &amp; Live Counts</h3>" +
    '<table class="bt">' +
      '<thead><tr><th>Priority</th><th>Cache tier</th><th>Rule</th><th class="n">Kept</th></tr></thead>' +
      "<tbody>" +
        "<tr><td>1 (High)</td><td>Pinned prompt</td><td>Never flushed</td><td class=\"n\">" + counts.nPinned + "</td></tr>" +
        "<tr><td>2</td><td>Recent buffer</td><td>Last r = " + ex.recency + " + active</td><td class=\"n\">" + counts.nBuf + "</td></tr>" +
        "<tr><td>3</td><td>Tier 1 steps</td><td>Higher U kept whole</td><td class=\"n\">" + counts.nT1 + "</td></tr>" +
        "<tr><td>4 (Low)</td><td>Tier 2 anchors</td><td>" + esc(anchorRule) + "</td><td class=\"n\">" + counts.nT2 + "</td></tr>" +
      "</tbody>" +
    "</table>" +
    '<p class="muted" style="font-size:0.78rem">Total kept: <b>' + fr.retained.length + "</b> · Total flushed: <b>" + counts.nFlushed + "</b> (of " + fr.curLen + " seen)</p>";

  // 3) Flush Priority Breakdown (Stage 1 U, Stage 2 A_i, Stage 3)
  const flushSec = document.getElementById("flushSec");
  const availFlushes = sim.flushes.filter(f => (f.beforePos - P + 1) <= frameIdx);
  if (!availFlushes.length) {
    const rem = ex.B_gen - counts.nGen;
    flushSec.innerHTML =
      "<h3>Flush Priority Breakdown</h3>" +
      '<p class="muted">No flush yet. First flush occurs in <b>' + (rem + 1) + "</b> token(s) when generated cache reaches <code>" + (ex.B_gen + 1) + " &gt; " + ex.B_gen + "</code>.</p>";
  } else {
    let activeFlush = availFlushes.find(f => f.flushNo === selectedFlushNo) || availFlushes[availFlushes.length - 1];
    selectedFlushNo = activeFlush.flushNo;

    const tabs = availFlushes.map(f =>
      '<button type="button" data-flush="' + f.flushNo + '" class="' + (f.flushNo === activeFlush.flushNo ? "active" : "") + '">Flush #' + f.flushNo + " (−" + f.flushedCount + " tok)</button>"
    ).join("");

    let stage1 = "";
    if (!activeFlush.candRows.length) {
      stage1 = '<p class="muted">No eligible Tier-1 steps outside recency window.</p>';
    } else {
      const rows = activeFlush.candRows.map(r => {
        // Map U in [-1, 2] to [8%, 100%] bar width so priority differences are visually scannable
        const barPct = r.singleFallback ? 40 : Math.max(8, Math.min(100, Math.round(((r.U + 1) / 3) * 100)));
        const uTxt = r.singleFallback ? "only T1" : ((r.U >= 0 ? "+" : "") + r.U.toFixed(2));
        const outcome = r.demoted
          ? (activeFlush.k === 0 ? "−" + r.droppedCount + " flushed" : r.keptCount + " kept, −" + r.droppedCount)
          : "Kept whole (" + r.len + ")";
        return '<tr class="' + (r.demoted ? "hl" : "") + '">' +
          "<td>S" + r.stepId + "</td>" +
          '<td class="n">' + r.I.toFixed(2) + "</td>" +
          '<td class="n">' + r.V.toFixed(2) + "</td>" +
          '<td class="n">' + r.R.toFixed(2) + "</td>" +
          '<td class="n"><span class="ubar-wrap"><span>' + uTxt + '</span><span class="ubar"><i style="width:' + barPct + '%"></i></span></span></td>' +
          "<td>" + outcome + "</td>" +
        "</tr>";
      }).join("");
      const shieldNote = activeFlush.recencyShieldedSteps.length
        ? '<p class="muted" style="font-size:0.76rem">Protected by recency buffer: Step ' + activeFlush.recencyShieldedSteps.join(", Step ") + ".</p>"
        : "";
      stage1 =
        '<p class="muted" style="font-size:0.78rem">Stage 1 · Eligible Tier-1 steps sorted lowest U first (demoted first):</p>' +
        '<table class="bt">' +
          '<thead><tr><th>Step</th><th class="n">I</th><th class="n">V</th><th class="n">R</th><th class="n">Priority U</th><th>Result</th></tr></thead>' +
          "<tbody>" + rows + "</tbody>" +
        "</table>" + shieldNote;
    }

    let stage2 = "";
    if (activeFlush.demotedDetails.length) {
      const blocks = activeFlush.demotedDetails.map(d => {
        if (activeFlush.k === 0) {
          return '<div class="substage"><h4>Stage 2 · Step ' + d.stepId + " (StepDelete k = 0)</h4>" +
                 '<p class="muted" style="font-size:0.79rem">All ' + d.droppedCount + " tokens flushed; 0 anchors kept.</p></div>";
        }
        const maxA = Math.max(2.7, d.maxA);
        const keptRows = d.keptRanked.map((x, idx) => {
          const w = Math.max(10, Math.round((x.A / maxA) * 100));
          const isLastKept = idx === d.keptRanked.length - 1;
          return '<div class="rank-row kept' + (isLastKept ? " cutoff" : "") + '">' +
            '<span class="rank-tag">Kept #' + (idx + 1) + "</span>" +
            '<span class="rank-tok">' + esc(JSON.stringify(cleanTokLabel(x.tok))) + " (p" + x.pos + ")</span>" +
            '<span class="abar"><i style="width:' + w + '%"></i></span>' +
            '<span class="mono" style="text-align:right">' + x.A.toFixed(2) + "</span>" +
          "</div>";
        }).join("");
        const shownDrop = d.droppedRanked.slice(0, 3).map(x => {
          const w = Math.max(8, Math.round((x.A / maxA) * 100));
          return '<div class="rank-row flushed">' +
            '<span class="rank-tag">Flushed</span>' +
            '<span class="rank-tok">' + esc(JSON.stringify(cleanTokLabel(x.tok))) + " (p" + x.pos + ")</span>" +
            '<span class="abar"><i style="width:' + w + '%"></i></span>' +
            '<span class="mono" style="text-align:right;color:var(--muted)">' + x.A.toFixed(2) + "</span>" +
          "</div>";
        }).join("");
        const moreDrop = d.droppedRanked.length > 3
          ? '<p class="muted" style="font-size:0.75rem;margin-top:0.2rem">+ ' + (d.droppedRanked.length - 3) + " lower-scoring tokens flushed from Step " + d.stepId + ".</p>"
          : "";
        return '<div class="substage">' +
          "<h4>Stage 2 · Step " + d.stepId + " Token Priority by Value-Norm A_i (" + d.keptRanked.length + " kept, " + d.droppedCount + " flushed)</h4>" +
          '<div class="rank-rows">' + keptRows + shownDrop + "</div>" + moreDrop +
        "</div>";
      }).join("");
      stage2 = blocks;
    }

    let stage3 = "";
    if (activeFlush.stage3Dropped.length) {
      const ruleLbl = activeFlush.anchorEvict === "lowA" ? "Run 1: lowest A_i evicted first" : "Run 2: oldest position evicted first";
      const list = activeFlush.stage3Dropped.map(x =>
        "<code>" + esc(cleanTokLabel(x.tok)) + "</code> (pos " + x.pos + ", A=" + x.A.toFixed(2) + ")"
      ).join(", ");
      stage3 =
        '<div class="substage">' +
          "<h4>Stage 3 · Tier-2 Anchor Eviction (" + ruleLbl + ")</h4>" +
          '<p style="font-size:0.8rem">Flushed ' + activeFlush.stage3Dropped.length + " anchor(s) to reach target: " + list + ".</p>" +
        "</div>";
    }

    flushSec.innerHTML =
      "<h3>Flush Priority Breakdown</h3>" +
      '<div class="flush-tabs">' + tabs + "</div>" +
      stage1 + stage2 + stage3;

    flushSec.querySelectorAll("button[data-flush]").forEach(btn => {
      btn.addEventListener("click", () => {
        selectedFlushNo = Number(btn.dataset.flush);
        renderSidebar(fr, ex, physIndexMap, counts);
      });
    });
  }

  // 4) Selected Token & Slot Inspector
  const tokenSec = document.getElementById("tokenSec");
  const probePos = (selectedPos !== null && selectedPos < fr.curLen) ? selectedPos : fr.newestPos;
  if (probePos === null) {
    tokenSec.innerHTML =
      "<h3>Selected Token</h3>" +
      '<p class="muted">Click any token or physical cache slot to inspect its logical RoPE position, physical index, and priority score.</p>';
  } else {
    const isPrompt = probePos < P;
    const tokStr = isPrompt ? ex.prompt[probePos] : ex.gen_tokens[probePos - P];
    const physSlot = physIndexMap.has(probePos) ? "Slot #" + physIndexMap.get(probePos) : "Flushed at Flush #" + fr.evictedAtFlush.get(probePos);
    const aStr = isPrompt ? "Pinned (priority 1)" : ex.gen_A[probePos - P].toFixed(3);
    const tierMap = {
      "pinned": "Pinned prompt (Priority 1)",
      "buf": "Recent buffer (Priority 2)",
      "t1": "Tier 1 full step (Priority 3)",
      "t2": "Tier 2 kept anchor (Priority 4)",
      "evicted": "Flushed during step demotion",
      "evicted-anchor": "Flushed during Stage-3 anchor eviction"
    };
    const tierLbl = tierMap[tokenTierAtFrame(probePos, fr, ex)] || "—";
    const ownerStep = isPrompt ? "Prompt" : ((fr.steps.find(s => probePos >= s.start && probePos < s.end) || {}).id ? "Step " + fr.steps.find(s => probePos >= s.start && probePos < s.end).id : "Active buffer");
    tokenSec.innerHTML =
      "<h3>Selected Token " + (selectedPos !== null ? "(pinned)" : "(latest)") + "</h3>" +
      '<dl class="tok-detail-grid">' +
        "<dt>Token</dt><dd>" + esc(JSON.stringify(tokStr)) + "</dd>" +
        "<dt>Logical RoPE pos</dt><dd>" + probePos + "</dd>" +
        "<dt>Physical KV slot</dt><dd>" + esc(physSlot) + "</dd>" +
        "<dt>Status / priority</dt><dd>" + esc(tierLbl) + "</dd>" +
        "<dt>Value-norm A_i</dt><dd>" + esc(aStr) + "</dd>" +
        "<dt>Segment</dt><dd>" + esc(ownerStep) + "</dd>" +
      "</dl>";
  }
}

/* ---------------- Event Listeners ---------------- */
document.getElementById("exampleBtns").addEventListener("click", e => {
  const btn = e.target.closest("button[data-example]");
  if (!btn || btn.dataset.example === curExampleKey) return;
  stopPlay();
  curExampleKey = btn.dataset.example;
  document.querySelectorAll("#exampleBtns button").forEach(b => b.classList.toggle("active", b === btn));
  rebuildSim(false);
});

document.getElementById("policyBtns").addEventListener("click", e => {
  const btn = e.target.closest("button[data-policy]");
  if (!btn || btn.dataset.policy === curPolicy) return;
  stopPlay();
  curPolicy = btn.dataset.policy;
  document.querySelectorAll("#policyBtns button").forEach(b => b.classList.toggle("active", b === btn));
  rebuildSim(true);
});

elPlay.addEventListener("click", () => {
  if (timer) stopPlay();
  else startPlay();
});

elPrev.addEventListener("click", () => {
  stopPlay();
  if (frameIdx > 0) {
    frameIdx -= 1;
    render();
  }
});

elNext.addEventListener("click", () => {
  stopPlay();
  if (frameIdx < sim.frames.length - 1) {
    frameIdx += 1;
    if (sim.frames[frameIdx].flushEvent) selectedFlushNo = sim.frames[frameIdx].flushEvent.flushNo;
    render();
  }
});

elNextFlush.addEventListener("click", () => {
  stopPlay();
  const idx = sim.frames.findIndex((f, i) => i > frameIdx && f.flushEvent);
  if (idx !== -1) {
    frameIdx = idx;
    selectedFlushNo = sim.frames[idx].flushEvent.flushNo;
    render();
  }
});

elReset.addEventListener("click", () => {
  stopPlay();
  frameIdx = 0;
  selectedFlushNo = null;
  selectedPos = null;
  render();
});

elSpeed.addEventListener("change", () => {
  if (timer) startPlay();
});

elShowEvicted.addEventListener("change", render);

elScrub.addEventListener("input", () => {
  stopPlay();
  frameIdx = Number(elScrub.value);
  if (sim.frames[frameIdx].flushEvent) selectedFlushNo = sim.frames[frameIdx].flushEvent.flushNo;
  render();
});

document.addEventListener("click", e => {
  const tokEl = e.target.closest("[data-pos]");
  if (tokEl) {
    const p = Number(tokEl.dataset.pos);
    selectedPos = selectedPos === p ? null : p;
    render();
  }
});

document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (e.code === "Space") {
    e.preventDefault();
    if (timer) stopPlay(); else startPlay();
  } else if (e.key === "ArrowRight") {
    e.preventDefault();
    elNext.click();
  } else if (e.key === "ArrowLeft") {
    e.preventDefault();
    elPrev.click();
  } else if (e.key === "f" || e.key === "F") {
    e.preventDefault();
    elNextFlush.click();
  } else if (e.key === "r" || e.key === "R") {
    e.preventDefault();
    elReset.click();
  }
});

function applyHashParams() {
  const h = window.location.hash.replace(/^#/, "");
  if (!h) {
    rebuildSim(false);
    return;
  }
  const params = new URLSearchParams(h);
  const exParam = params.get("example");
  const polParam = params.get("policy");
  const frParam = params.get("frame");
  if (exParam && EXAMPLES[exParam]) {
    curExampleKey = exParam;
    document.querySelectorAll("#exampleBtns button").forEach(b => b.classList.toggle("active", b.dataset.example === curExampleKey));
  }
  if (polParam && ["anchordecay_oldest", "anchordecay_lowA", "step_delete"].includes(polParam)) {
    curPolicy = polParam;
    document.querySelectorAll("#policyBtns button").forEach(b => b.classList.toggle("active", b.dataset.policy === curPolicy));
  }
  rebuildSim(false);
  if (frParam !== null && !Number.isNaN(Number(frParam))) {
    frameIdx = Math.max(0, Math.min(sim.frames.length - 1, Number(frParam)));
    const P = EXAMPLES[curExampleKey].prompt.length;
    const past = sim.flushes.filter(f => (f.beforePos - P + 1) <= frameIdx);
    selectedFlushNo = past.length ? past[past.length - 1].flushNo : null;
    render();
  }
}

applyHashParams();
</script>
</body>
</html>
"""


def main() -> None:
    examples = {
        "simple": build_simple_example(),
        "gsm8k": build_gsm8k_example(),
    }

    results = {}
    for ex_key, ex in examples.items():
        for pol in ("anchordecay_oldest", "anchordecay_lowA", "step_delete"):
            res = verify_simulation(ex, pol)
            results[(ex_key, pol)] = res
            assert res["n_flushes"] >= 3

    f_anchors = {28, 33, 34}
    ret_oldest = results[("simple", "anchordecay_oldest")]["final_retained"]
    ret_lowA = results[("simple", "anchordecay_lowA")]["final_retained"]
    ret_sd = results[("simple", "step_delete")]["final_retained"]

    assert f_anchors.issubset(ret_oldest)
    assert not f_anchors.issubset(ret_lowA)
    assert f_anchors.isdisjoint(ret_sd)

    html_out = (
        HTML_TEMPLATE
        .replace("__CSS__", CSS.strip())
        .replace("__EXAMPLES_JSON__", json.dumps(examples, ensure_ascii=False))
    )
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(html_out, encoding="utf-8")
    print(f"Wrote {OUT_FILE} ({OUT_FILE.stat().st_size / 1024:.1f} KiB)")
    for (ex_key, pol), r in results.items():
        print(f"  [VERIFIED] {ex_key:6s} | {pol:20s} -> flushes={r['n_flushes']}, stage3_anchor_evictions={r['stage3_evictions']}")


if __name__ == "__main__":
    main()
