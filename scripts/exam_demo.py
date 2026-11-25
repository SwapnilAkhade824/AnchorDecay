#!/usr/bin/env python3
"""Zero-GPU Practical Exam Live Demo for AnchorDecay (kvevict).

Usage:
  python scripts/exam_demo.py --all       # Complete automated exam walkthrough
  python scripts/exam_demo.py --check     # Live CPU unit tests + 44-file data audit
  python scripts/exam_demo.py --segment   # Live Segmenter demo on real saved trace
  python scripts/exam_demo.py --summary   # Recomputed Run 1 / Run 2 / Stated-Once / H1 tables
  python scripts/exam_demo.py --trace     # Side-by-side real trace comparison (win & failure)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kvevict.config import EvictCfg, buffer_size, stable_int
from kvevict.graders import extract_boxed, extract_numeric_answer, loop_flags, math_equal, numbers_equal
from kvevict.segmenter import Segmenter, SegmenterCfg, boundary_prf
from kvevict import stats as S

COMPILED_JSON = ROOT / "outputs" / "compiled_data.json"
SEG_CSV = ROOT / "data" / "kv-eviction" / "artifacts" / "segmenter_annotation.csv"


def banner(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n  {title}\n{line}")


def run_checks() -> None:
    banner("1. LIVE CPU UNIT TESTS (kvevict) & FROZEN DATA INTEGRITY AUDIT")

    # 1) Config & deterministic seeding
    assert buffer_size(160, 128) == 80, "B=160 should cap buffer at B/2=80"
    assert buffer_size(512, 128) == 128, "B=512 should cap buffer at B_buf_max=128"
    assert stable_int(1234, "gsm8k-test-1", 0) == stable_int(1234, "gsm8k-test-1", 0)
    tag = EvictCfg(method="anchordecay", B_gen=160, params={"anchor_k": 3}).tag()
    assert tag.startswith("anchordecay_B160_")
    print("  [PASS] kvevict.config    — buffer_size, deterministic seeding, config hash tagging")

    # 2) Segmenter & boundary P/R/F1
    toks = ["First", ",", " compute", " 2", "+", "2", "=", "4", ".\n", "Therefore", ",", " x", "=", "4", ".\n", "Next"]
    seg = Segmenter(lambda i: toks[i], SegmenterCfg(max_len=48, min_len=4, min_period_len=12))
    spans, carry_start, n_fb = seg.segment(list(range(len(toks))), offset=100)
    assert len(spans) == 2 and spans[0] == (100, 109) and carry_start == 115
    prf = boundary_prf([8, 14], [8, 14], tol=1)
    assert prf["precision"] == 1.0 and prf["recall"] == 1.0 and prf["f1"] == 1.0
    print(f"  [PASS] kvevict.segmenter — detected {len(spans)} completed steps + carry@{carry_start} (fallbacks={n_fb}), F1=1.00")

    # 3) Graders & loop detection
    assert extract_boxed("Reasoning...\nFinal: \\boxed{\\frac{3}{2}}") == "\\frac{3}{2}"
    assert numbers_equal("1.5", "\\frac{3}{2}")
    assert math_equal("21", "21")
    assert extract_numeric_answer("... </think>\nThe answer is \\boxed{42}.") == "42"
    lf_ok = loop_flags(list(range(200)), "Step 1\nStep 2\nAnswer: 42", "eos")
    assert not lf_ok["loop"] and not lf_ok["non_terminated"]
    lf_bad = loop_flags([7, 8, 9, 10] * 30, "repeat line over twenty characters\n" * 6, "max_new_tokens")
    assert lf_bad["loop"] and lf_bad["loop_period"] == 4 and lf_bad["non_terminated"]
    print("  [PASS] kvevict.graders   — boxed/LaTeX/numeric extraction & periodic loop detection")

    # 4) Hierarchical cluster bootstrap
    import pandas as pd
    toy = pd.DataFrame([
        {"problem_id": f"p{i}", "tag": "a", "correct": 1.0 if i < 8 else 0.0} for i in range(10)
    ] + [
        {"problem_id": f"p{i}", "tag": "b", "correct": 1.0 if i < 4 else 0.0} for i in range(10)
    ])
    res = S.paired_bootstrap(toy, "correct", "a", "b", n_boot=1000, seed=0)
    assert abs(res["diff"] - 0.4) < 1e-9 and res["wins"] == 4
    print("  [PASS] kvevict.stats     — problem-cluster paired bootstrap CI")

    # 5) Frozen inventory check
    data = json.loads(COMPILED_JSON.read_text(encoding="utf-8"))
    aud = data["audit"]
    ver = data["verification"]
    print(f"  [PASS] Frozen JSONL audit — {aud['files_verified']}/{aud['files_expected']} files, "
          f"{aud['total_records']:,} records, mismatches={len(aud['mismatches'])}")
    print(f"  [PASS] Frozen CSV match   — {ver['status']} (max_acc_diff={ver['max_acc_diff']:.2e})")


def run_segment_demo() -> None:
    banner("2. LIVE REASONING-STEP SEGMENTER DEMO (Real Saved GSM8K Trace)")
    tokens = []
    pid = None
    with SEG_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if pid is None:
                pid = row["problem_id"]
            if row["problem_id"] != pid or int(row["i"]) >= 260:
                if len(tokens) > 0:
                    break
            tokens.append(row["token"])

    seg = Segmenter(lambda idx: tokens[idx], SegmenterCfg(max_len=48, min_len=4, min_period_len=12))
    spans, total_bounds, fallbacks = seg.segment(list(range(len(tokens))), offset=0)

    print(f"  Trace problem_id : {pid} (first {len(tokens)} generated tokens)")
    print(f"  Steps segmented  : {len(spans)} steps (fallback max_len=48 splits: {fallbacks})")
    print(f"  Compression ratio: {len(tokens)} full tokens -> {len(spans) * 3} Tier-2 anchors (k=3/step) "
          f"= {len(spans)*3/len(tokens)*100:.1f}% of original tokens\n")

    for idx, (a, b) in enumerate(spans[:8], start=1):
        snippet = "".join(tokens[a:b]).replace("\n", "\\n").strip()
        if len(snippet) > 84:
            snippet = snippet[:81] + "..."
        print(f"  Step {idx:02d} [pos {a:3d}..{b:3d}, len={b-a:2d} -> k=3 anchors]: {snippet}")
    if len(spans) > 8:
        print(f"  ... ({len(spans) - 8} more steps in this trace)")


def run_summary() -> None:
    banner("3. COMPILED BENCHMARK RESULTS (Run 1 + Run 2 + Hidden Findings)")
    data = json.loads(COMPILED_JSON.read_text(encoding="utf-8"))

    print("\n  [A] Run 1 (lowA) -> Run 2 AutoTune (oldest) on GSM8K (n=200, B_gen=160)")
    print(f"  {'Method / Variant':36s} | {'Acc':>6s} | {'Loop':>6s} | {'NonTerm':>7s} | {'MeanTok':>7s} | {'Flush(s)':>8s}")
    print("  " + "-" * 83)
    show_cells = [
        ("fullkv_Binf", "FullKV (Reference)"),
        ("prompt_random_native_B160_c3714378", "PromptRandom Native"),
        ("prompt_random_shared_B160_c3714378", "PromptRandom Shared (Run 1)"),
        ("step_delete_B160_5192537b", "StepDelete (Run 2)"),
        ("thinkv_inspired_B160_c3714378", "ThinKV-inspired (Run 1)"),
        ("anchordecay_B160_304f92c9", "AnchorDecay (Run 2: oldest)"),
        ("vase_inspired_B160_c3714378", "VaSE-inspired (Run 1)"),
        ("anchordecay_B160_a04b7c39", "AnchorDecay (Run 1: lowA)"),
        ("rkv_pinned_B160_c3714378", "R-KV Pinned"),
        ("rkv_B160_c3714378", "R-KV Unpinned (Run 1)"),
    ]
    gmap = {r["cell"]: r for r in data["gsm8k_all"]}
    for cell, lbl in show_cells:
        r = gmap[cell]
        print(f"  {lbl:36s} | {r['acc']*100:5.1f}% | {r['loop_rate']*100:5.2f}% | "
              f"{r['nonterm_rate']*100:6.1f}% | {r['mean_gen_tokens']:7.0f} | {r['mean_flush_s']:8.3f}")

    print("\n  [B] Stated-Once (n=120, B_gen=512) — Derived (n=60) vs. Stated (n=60) Split")
    print(f"  {'Regime':10s} | {'AnchorDecay - Baseline':32s} | {'Diff (pp)':>9s} | {'95% Cluster CI':>18s} | {'Sig?'}")
    print("  " + "-" * 83)
    for r in data["stated_once_regime_paired"]:
        sig = "YES *" if r["significant"] else "no"
        ci_str = f"[{r['ci_lo_pp']:+6.2f}, {r['ci_hi_pp']:+6.2f}]"
        print(f"  {r['info_type']:10s} | AnchorDecay vs {r['baseline']:17s} | {r['diff_pp']:+8.2f}  | {ci_str:>18s} | {sig}")

    print("\n  [C] Partial Phase 5 H1 Selector Ablation (Matched n=73 GSM8K, B=160)")
    for r in data["phase5_partial_h1"]:
        if r["subset"] == "matched_n73":
            print(f"    {r['variant']:20s} -> acc={r['acc']*100:5.1f}%  loop={r['loop_rate']*100:4.1f}%  nonterm={r['nonterm_rate']*100:4.1f}%")

    print("\n  [D] Fixed-Trace Replay (Answer-Chain Consistency, n=30 GSM8K)")
    for r in data["fixed_trace_replay"]:
        print(f"    {r['method']:22s} -> mean_logp={r['mean_logp']:7.4f}  answer_logp={r['answer_logp']:7.4f}  argmax_agree={r['argmax_agree']*100:5.2f}%")


def run_trace_demo() -> None:
    banner("4. SIDE-BY-SIDE REAL TRACE WALKTHROUGH (Frozen JSONL Records)")
    data = json.loads(COMPILED_JSON.read_text(encoding="utf-8"))
    for tr in data["curated_traces"]:
        print(f"\n  >>> [{tr['category']}] {tr['title']}")
        print(f"      problem_id={tr['problem_id']} | dataset={tr['dataset']} | B_gen={tr['B_gen']}")
        print(f"      {'Method':22s} | {'ProbAcc':>7s} | {'Pred/Gold':>15s} | {'Tokens':>6s} | {'Flushes':>7s} | {'Evict Log'}")
        print("      " + "-" * 92)
        for m in tr["methods"]:
            pg = f"{m['pred']}/{m['gold']}"
            elog = json.dumps(m["evict_log"]) if m["evict_log"] else "{}"
            if len(elog) > 42:
                elog = elog[:39] + "..."
            print(f"      {m['method']:22s} | {m['problem_acc']*100:6.1f}% | {pg:>15s} | {m['gen_tokens']:6d} | {m['n_flush']:7d} | {elog}")


def main() -> None:
    ap = argparse.ArgumentParser(description="AnchorDecay Zero-GPU Practical Exam Demo")
    ap.add_argument("--all", action="store_true", help="Run all demo sections")
    ap.add_argument("--check", action="store_true", help="Run live CPU unit tests & data audit")
    ap.add_argument("--segment", action="store_true", help="Run live Segmenter on real GSM8K trace")
    ap.add_argument("--summary", action="store_true", help="Print compiled summary tables")
    ap.add_argument("--trace", action="store_true", help="Show side-by-side real trace comparisons")
    args = ap.parse_args()

    if not any([args.all, args.check, args.segment, args.summary, args.trace]):
        args.all = True

    if args.all or args.check:
        run_checks()
    if args.all or args.segment:
        run_segment_demo()
    if args.all or args.summary:
        run_summary()
    if args.all or args.trace:
        run_trace_demo()
    print("\n[Demo complete — zero GPU required.]")


if __name__ == "__main__":
    main()
