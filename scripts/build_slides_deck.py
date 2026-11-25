#!/usr/bin/env python3
"""Populates the 12-slide Google Slides presentation for AnchorDecay via `gslides`,
inserts the verified matplotlib figures and live-demo screenshots, and exports both
PDF and PPTX copies plus slide thumbnails for visual QA.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PRES_DIR = ROOT / "submission" / "presentation"
THUMBS_DIR = PRES_DIR / "thumbnails"
PRES_DIR.mkdir(parents=True, exist_ok=True)
THUMBS_DIR.mkdir(parents=True, exist_ok=True)

PRES_ID = sys.argv[1] if len(sys.argv) > 1 else "1rrWLcyuQ0Hx42okOlmeL982DYKz5f33jyT8ZDzdtD_M"
GSLIDES = shutil.which("gslides") or "gslides"

NAVY = "#16324F"
NAVY_CARD = "#1E3F63"
ACCENT = "#1F4E79"
GOLD = "#E09F3E"
PAPER = "#FBFAF7"
INK = "#1F2933"
MUTED = "#52606D"
CARD = "#EEF2F6"
RULE = "#CBD5E1"
GREEN_BG = "#EBF5F0"
GREEN_HDR = "#1B6B4A"
AMBER_BG = "#FEF6E7"
AMBER_HDR = "#B45309"
RED_BG = "#FDF2F2"
RED_HDR = "#9B2C2C"


def run_gslides(args: list[str], parse_json: bool = False):
    cmd = ["cmd", "/c", GSLIDES, *args] if sys.platform == "win32" else [GSLIDES, *args]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"gslides failed ({r.returncode}): {r.stderr or r.stdout}")
    if parse_json:
        return json.loads(r.stdout)
    return r.stdout


def prepare_visualizer_crop() -> Path:
    src = ROOT / "submission" / "screenshots" / "05_visualizer_anchordecay_oldest.png"
    dst = PRES_DIR / "visualizer_slide_crop.png"
    im = Image.open(src)
    w, h = im.size
    # Keep top 1160 px (header, controls, 4-state cache bar, step utility bars, token stream)
    cropped = im.crop((0, 0, w, min(h, 1160)))
    cropped.save(dst)
    return dst


def header_ops(sid: str, num: int, section: str, title: str, takeaway: str | None = None) -> list[dict]:
    ops = [
        {"op": "add-slide", "layout": "BLANK", "id": sid},
        {"op": "set-background", "slide": sid, "color": PAPER},
        {
            "op": "add-textbox", "slide": sid, "text": section.upper(),
            "x": 28, "y": 12, "width": 520, "height": 18,
            "font_size": 9, "bold": True, "color": ACCENT, "font_family": "Roboto",
        },
        {
            "op": "add-textbox", "slide": sid, "text": f"{num} / 12",
            "x": 620, "y": 12, "width": 72, "height": 18,
            "font_size": 9, "bold": True, "color": MUTED, "font_family": "Roboto", "alignment": "END",
        },
        {
            "op": "add-textbox", "slide": sid, "text": title,
            "x": 28, "y": 28, "width": 664, "height": 34,
            "font_size": 20, "bold": True, "color": NAVY, "font_family": "Roboto",
        },
        {
            "op": "add-shape", "slide": sid, "shape_type": "RECTANGLE",
            "x": 28, "y": 64, "width": 664, "height": 2, "background_color": RULE,
        },
    ]
    if takeaway:
        ops.append({
            "op": "add-textbox", "slide": sid, "text": takeaway,
            "x": 28, "y": 366, "width": 664, "height": 27,
            "font_size": 10, "bold": True, "color": NAVY, "background_color": CARD,
            "font_family": "Roboto", "content_alignment": "MIDDLE",
        })
    return ops


def build_batch() -> list[dict]:
    ops: list[dict] = []

    # ---------------- SLIDE 1: Title Slide (p) ----------------
    ops += [
        {"op": "delete-element", "element": "i0"},
        {"op": "delete-element", "element": "i1"},
        {"op": "set-background", "slide": "p", "color": NAVY},
        {
            "op": "add-textbox", "slide": "p",
            "text": "MIT ACADEMY OF ENGINEERING, PUNE  ·  DEPT. OF CSE (AI & ML)  ·  GEN-AI PRACTICAL EXAM",
            "x": 40, "y": 28, "width": 640, "height": 22,
            "font_size": 10, "bold": True, "color": GOLD, "font_family": "Roboto", "alignment": "CENTER",
        },
        {
            "op": "add-textbox", "slide": "p",
            "text": "AnchorDecay",
            "x": 40, "y": 62, "width": 640, "height": 62,
            "font_size": 44, "bold": True, "color": "#FFFFFF", "font_family": "Roboto", "alignment": "CENTER",
        },
        {
            "op": "add-textbox", "slide": "p",
            "text": "Context-Aware Progressive KV-Cache Eviction for Multi-Step Reasoning Models",
            "x": 50, "y": 126, "width": 620, "height": 48,
            "font_size": 18, "color": "#D9E2EC", "font_family": "Roboto", "alignment": "CENTER",
        },
        {
            "op": "add-shape", "slide": "p", "shape_type": "RECTANGLE",
            "x": 270, "y": 184, "width": 180, "height": 3, "background_color": GOLD,
        },
        {
            "op": "add-textbox", "slide": "p",
            "text": (
                "Team Members:  Singh Vivek Sunilkumar  ·  Swapnil Santosh Akhade  ·  Mansi Harish Somani\n"
                "Project Guide:  Mrs. Anita Shingade\n"
                "Group Sr. No.:  XX (update before submission)   |   Pathway:  Exam Reform Project — Generative AI"
            ),
            "x": 55, "y": 206, "width": 610, "height": 112,
            "font_size": 13, "color": "#FFFFFF", "background_color": NAVY_CARD,
            "font_family": "Roboto", "alignment": "CENTER", "content_alignment": "MIDDLE", "line_spacing": 145,
        },
        {
            "op": "add-textbox", "slide": "p",
            "text": "Model: DeepSeek-R1-Distill-Qwen-1.5B (BF16)   ·   44 Frozen Result Logs   ·   17,469 Verified Runs",
            "x": 40, "y": 348, "width": 640, "height": 28,
            "font_size": 11, "color": "#BCCCDC", "font_family": "Roboto", "alignment": "CENTER",
        },
        {
            "op": "set-notes", "slide": "p",
            "text": (
                "Speaker 1 (Opening — 45s): Introduce AnchorDecay, our Exam Reform project on memory-bounded inference "
                "for reasoning LLMs using DeepSeek-R1-Distill-Qwen-1.5B, evaluated across 17,469 verified runs."
            ),
        },
    ]

    # ---------------- SLIDE 2: Problem Statement & Objectives ----------------
    ops += header_ops(
        "S2", 2, "1. Problem Statement & Objectives",
        "Why Multi-Step Reasoning Blows Up the KV Cache",
        "Key Goal: Compress KV memory strictly within B_gen token positions without losing mid-trace derived values.",
    )
    ops += [
        {
            "op": "add-textbox", "slide": "S2", "text": "Problem Statement",
            "x": 28, "y": 74, "width": 330, "height": 26,
            "font_size": 14, "bold": True, "color": "#FFFFFF", "background_color": ACCENT,
            "font_family": "Roboto", "content_alignment": "MIDDLE",
        },
        {
            "op": "add-textbox", "slide": "S2",
            "text": (
                "• Reasoning LLMs emit 1,366–2,499+ Chain-of-Thought (CoT) tokens before answering.\n"
                "• KV cache grows linearly with sequence length T:\n"
                "   2 × L × H_kv × d × b = 28.0 KiB / token position\n"
                "   (L=28, H_kv=2, d=128, BF16 on R1-Distill-1.5B).\n"
                "• Under tight memory caps (B_gen), naive token eviction breaks arithmetic chains, while whole-step deletion erases intermediate variables needed later."
            ),
            "x": 28, "y": 100, "width": 330, "height": 172,
            "font_size": 11, "color": INK, "background_color": CARD,
            "font_family": "Roboto", "line_spacing": 130,
        },
        # 3 KPI stat boxes on bottom-left
        {
            "op": "add-textbox", "slide": "S2", "text": "28.0 KiB\nper token pos",
            "x": 28, "y": 282, "width": 104, "height": 72,
            "font_size": 13, "bold": True, "color": NAVY, "background_color": "#DCEEFB",
            "font_family": "Roboto", "alignment": "CENTER", "content_alignment": "MIDDLE",
        },
        {
            "op": "add-textbox", "slide": "S2", "text": "2,499 tok\nMATH-500 med.",
            "x": 141, "y": 282, "width": 104, "height": 72,
            "font_size": 13, "bold": True, "color": NAVY, "background_color": "#DCEEFB",
            "font_family": "Roboto", "alignment": "CENTER", "content_alignment": "MIDDLE",
        },
        {
            "op": "add-textbox", "slide": "S2", "text": "17,469\nfrozen runs",
            "x": 254, "y": 282, "width": 104, "height": 72,
            "font_size": 13, "bold": True, "color": NAVY, "background_color": "#DCEEFB",
            "font_family": "Roboto", "alignment": "CENTER", "content_alignment": "MIDDLE",
        },
        # Right column: Objectives
        {
            "op": "add-textbox", "slide": "S2", "text": "Project Objectives",
            "x": 374, "y": 74, "width": 318, "height": 26,
            "font_size": 14, "bold": True, "color": "#FFFFFF", "background_color": NAVY,
            "font_family": "Roboto", "content_alignment": "MIDDLE",
        },
        {
            "op": "add-textbox", "slide": "S2",
            "text": (
                "1. RoPE-Safe Batched Engine (kvevict):\n"
                "   Enforce strict check-before-append generated-cache caps (B_gen) over HuggingFace DynamicCache.\n\n"
                "2. Four-State Progressive Demotion:\n"
                "   Compress low-utility completed steps to top-k=3 anchors instead of deleting them outright.\n\n"
                "3. Controlled Benchmark & Regime Study:\n"
                "   Evaluate against 8 baselines on GSM8K (n=200) and a 2×3×2×2 delayed-dependency suite (Stated-Once, n=120).\n\n"
                "4. Rigorous Statistical Diagnostics:\n"
                "   Report problem-cluster bootstrap 95% CIs, Value-norm token probes, and fixed-trace replay."
            ),
            "x": 374, "y": 100, "width": 318, "height": 254,
            "font_size": 10.5, "color": INK, "background_color": CARD,
            "font_family": "Roboto", "line_spacing": 122,
        },
        {
            "op": "set-notes", "slide": "S2",
            "text": "Speaker 1: Explain the linear KV cache bottleneck (28 KiB/token even with 6x GQA compression) and state our 4 engineering & scientific objectives.",
        },
    ]

    # ---------------- SLIDE 3: Eviction Trade-Off ----------------
    ops += header_ops(
        "S3", 3, "2. Proposed Solution — Motivation",
        "The Reasoning KV-Eviction Trade-Off: Tokens vs. Steps vs. Anchors",
        "Insight: Old steps rarely need full prose, but their computed bindings (e.g., F = 18) must remain addressable.",
    )
    cards_s3 = [
        (
            28, RED_HDR, RED_BG, "Token-Level Pruning\n(R-KV, VaSE, ThinKV)",
            "• Scores individual tokens independently.\n\n"
            "• Failure mode: Punches holes inside active equations ('3 × 6 = [?]'), breaking local syntax.\n\n"
            "• Unpinned R-KV drops prompt tokens → 8.5% GSM8K accuracy & 88.2% non-termination.",
        ),
        (
            254, AMBER_HDR, AMBER_BG, "Whole-Step Deletion\n(StepDelete Baseline)",
            "• Segments CoT into heuristic steps and deletes lowest-utility steps completely (k = 0).\n\n"
            "• Preserves local step coherence.\n\n"
            "• Failure mode: Permanently erases mid-trace derived variables ('F = 18') needed 6 steps later (40.0% Derived acc).",
        ),
        (
            480, GREEN_HDR, GREEN_BG, "Progressive Demotion\n(AnchorDecay — Ours)",
            "• Keeps recent steps whole in TIER 1.\n\n"
            "• Demotes older low-utility steps to TIER 2 by keeping top k = 3 anchor tokens (~80–85% step compression).\n\n"
            "• Preserves derived bindings across long distractors (53.3% Derived acc, +13.33 pp over StepDelete).",
        ),
    ]
    for x, hdr_c, bg_c, h_txt, b_txt in cards_s3:
        ops += [
            {
                "op": "add-textbox", "slide": "S3", "text": h_txt,
                "x": x, "y": 76, "width": 212, "height": 44,
                "font_size": 12.5, "bold": True, "color": "#FFFFFF", "background_color": hdr_c,
                "font_family": "Roboto", "alignment": "CENTER", "content_alignment": "MIDDLE",
            },
            {
                "op": "add-textbox", "slide": "S3", "text": b_txt,
                "x": x, "y": 120, "width": 212, "height": 234,
                "font_size": 11, "color": INK, "background_color": bg_c,
                "font_family": "Roboto", "line_spacing": 128,
            },
        ]
    ops.append({
        "op": "set-notes", "slide": "S3",
        "text": "Speaker 1: Contrast token-level pruning, whole-step deletion, and AnchorDecay's whiteboard analogy: erase the derivation, keep the boxed intermediate equation.",
    })

    # ---------------- SLIDE 4: 4-State Methodology & Equations ----------------
    ops += header_ops(
        "S4", 4, "2. Proposed Solution & Methodology",
        "AnchorDecay: Four-State Progressive Cache Policy & Scoring",
        "Frozen Run 2 Settings: k = 3 anchors/step · recency = 32 · B_buf = min(128, B_gen/2) · anchor_evict = 'oldest'.",
    )
    states = [
        (28, "#16324F", "1. PINNED\nPrompt", "Original user prompt tokens (< P).\nNever evicted under any budget."),
        (196, "#2B6CB0", "2. BUFFER\nRecent Tail", "Newest generated tokens + unfinished carry step (recency = 32)."),
        (364, "#1F4E79", "3. TIER 1\nFull Steps", "Completed heuristic reasoning segments kept 100% intact while space allows."),
        (532, "#1B6B4A", "4. TIER 2\nTop-3 Anchors", "Demoted steps compressed to k = 3 anchors; evicted oldest-first if still full."),
    ]
    for x, col, st_title, st_body in states:
        ops += [
            {
                "op": "add-textbox", "slide": "S4", "text": st_title,
                "x": x, "y": 74, "width": 160, "height": 38,
                "font_size": 11.5, "bold": True, "color": "#FFFFFF", "background_color": col,
                "font_family": "Roboto", "alignment": "CENTER", "content_alignment": "MIDDLE",
            },
            {
                "op": "add-textbox", "slide": "S4", "text": st_body,
                "x": x, "y": 112, "width": 160, "height": 72,
                "font_size": 10, "color": INK, "background_color": CARD,
                "font_family": "Roboto", "line_spacing": 122,
            },
        ]
    ops += [
        {
            "op": "add-textbox", "slide": "S4",
            "text": "Stage 1 — Which TIER-1 Step to Demote? (Step Utility U_s)",
            "x": 28, "y": 196, "width": 324, "height": 26,
            "font_size": 11.5, "bold": True, "color": "#FFFFFF", "background_color": NAVY,
            "font_family": "Roboto", "content_alignment": "MIDDLE",
        },
        {
            "op": "add-textbox", "slide": "S4",
            "text": (
                "U_s  =  λ_a · Î_s  +  λ_v · V̂_s  −  λ_r · R̂_s     (λ = 1, 1, 1)\n\n"
                "• Î_s : Observation attention from last w = 8 post-RoPE queries to step s.\n"
                "• V̂_s : Mean calibrated Value-norm across tokens in step s.\n"
                "• R̂_s : Max cosine similarity between step s's Key centroid and any newer completed step.\n"
                "→ Lowest-U_s completed step is demoted first."
            ),
            "x": 28, "y": 222, "width": 324, "height": 134,
            "font_size": 10, "color": INK, "background_color": CARD,
            "font_family": "Roboto", "line_spacing": 122,
        },
        {
            "op": "add-textbox", "slide": "S4",
            "text": "Stage 2 — Which k = 3 Tokens Survive? (Anchor Score A_i)",
            "x": 368, "y": 196, "width": 324, "height": 26,
            "font_size": 11.5, "bold": True, "color": "#FFFFFF", "background_color": ACCENT,
            "font_family": "Roboto", "content_alignment": "MIDDLE",
        },
        {
            "op": "add-textbox", "slide": "S4",
            "text": (
                "A_i  =  (1 / L·H_kv)  Σ_{l,h}  ( ||V_{l,h,i}||_2  /  max(m_{l,h}, ε) )\n\n"
                "• Raw Value norms vary 8.7× across heads (m_{l,h} ∈ [2.97, 25.83]).\n"
                "• Fixed medians m_{l,h} calibrated offline on 60 uncompressed GSM8K train traces.\n"
                "• Top k = 3 positions survive in TIER 2; Stage 3 drops oldest anchors if Tier 1 is empty."
            ),
            "x": 368, "y": 222, "width": 324, "height": 134,
            "font_size": 10, "color": INK, "background_color": CARD,
            "font_family": "Roboto", "line_spacing": 122,
        },
        {
            "op": "set-notes", "slide": "S4",
            "text": "Speaker 1: Walk through the 4 states and emphasize the two-stage decision: step utility U_s selects WHICH step to demote; calibrated Value-norm A_i selects WHICH 3 tokens survive.",
        },
    ]

    # ---------------- SLIDE 5: System Design / Model Architecture ----------------
    ops += header_ops(
        "S5", 5, "3. System Design / Model Architecture",
        "Custom 12-Module kvevict Decoding & Compaction Engine",
        "Key Invariant: Logical RoPE position_ids and physical DynamicCache indices are tracked independently.",
    )
    arch_boxes = [
        (
            28, 76, "1. Online Heuristic Segmenter (segmenter.py)",
            "• Splits generated token stream online without extra LLM calls.\n"
            "• Rules: newline (\\n), math end (\\], $$), sentence end (len ≥ 12), or lookahead discourse marker ('Wait', 'Therefore', 'So', ...).\n"
            "• Hard fallback split at max_len = 48 (logged per sequence).",
        ),
        (
            368, 76, "2. QCapture Post-RoPE Hook (cache_utils.py)",
            "• PyTorch SDPA fast path does not materialize attention weights.\n"
            "• Forward-pre-hook captures last w = 8 post-RoPE Queries per layer.\n"
            "• Reconstructs causal GQA observation attention (12 Q → 2 KV heads) only on flush steps.",
        ),
        (
            28, 218, "3. Check-Before-Append & RoPE Rebuild (engine.py)",
            "• Before feeding next token, if retained_gen + 1 > B_gen, flushes cache down to B_gen − B_buf.\n"
            "• Surviving Keys already store post-RoPE angles; engine passes true logical cur_len as position_ids during generation.",
        ),
        (
            368, 218, "4. Resumable Runner & Cluster Stats (runner.py, stats.py)",
            "• SHA-256 deterministic seeding (stable_int) for exact batch-independent replay and multi-member sharding (__m0..__m3).\n"
            "• Per-batch fsync JSONL checkpointing to Google Drive + problem-cluster bootstrap CIs.",
        ),
    ]
    for x, y, bt, bb in arch_boxes:
        ops += [
            {
                "op": "add-textbox", "slide": "S5", "text": bt,
                "x": x, "y": y, "width": 324, "height": 26,
                "font_size": 11.5, "bold": True, "color": "#FFFFFF", "background_color": ACCENT,
                "font_family": "Roboto", "content_alignment": "MIDDLE",
            },
            {
                "op": "add-textbox", "slide": "S5", "text": bb,
                "x": x, "y": y + 26, "width": 324, "height": 106,
                "font_size": 10, "color": INK, "background_color": CARD,
                "font_family": "Roboto", "line_spacing": 122,
            },
        ]
    ops.append({
        "op": "set-notes", "slide": "S5",
        "text": "Speaker 2: Explain how kvevict wraps DeepSeek-R1-Distill-Qwen-1.5B: QCapture solves SDPA attention unavailability, and logical-vs-physical separation preserves RoPE geometry after compaction.",
    })

    # ---------------- SLIDE 6: Gate 1/3 Engineering Verification ----------------
    ops += header_ops(
        "S6", 6, "5. Results, Testing & Evaluation — Engineering Gate 1/3",
        "Pre-Benchmark Correctness, Numerical & Invariant Verification",
        "Every engine invariant passed on GPU (Run 1 & Run 2) and re-verifies locally on CPU in < 5 seconds.",
    )
    ops.append({
        "op": "add-table", "slide": "S6", "rows": 8, "cols": 3, "id": "TBL_VER",
        "x": 28, "y": 76, "width": 664, "height": 276,
    })
    ver_rows = [
        ("Verification Test", "Target / Tolerance", "Measured Result"),
        ("HF generate() greedy identity", "Exact token match (64 steps)", "PASS — 64 / 64 identical tokens"),
        ("No-op cache rebuild (5 flushes)", "Exact token match (96 steps)", "PASS — 96 / 96 identical tokens"),
        ("Batched vs. single-row equivalence", "Batch=4 vs Batch=1 (48 steps)", "PASS — 48 / 48 identical on all 4 prompts"),
        ("FP32 cache compaction equivalence", "max |Δ log p| < 2.0e-3", "PASS — max |Δ log p| = 6.12e-5"),
        ("QCapture vs. Eager attention", "max abs diff < 1.0e-3", "PASS — max abs diff = 8.44e-4"),
        ("Per-step strict B_gen cap (12 policies)", "retained_gen ≤ B_gen=96 (320 steps)", "PASS — max retained = 96 everywhere"),
        ("Offline JSONL archive & CSV audit", "44 files / 17,469 runs", "PASS — 0 mismatches (diff = 5.55e-17)"),
    ]
    for r_i, row in enumerate(ver_rows):
        for c_i, val in enumerate(row):
            cell_op = {
                "op": "set-table-cell", "table": "TBL_VER", "row": r_i, "col": c_i,
                "text": val, "font_size": 10 if r_i > 0 else 10.5,
                "bold": r_i == 0 or c_i == 2,
                "font_family": "Roboto",
                "color": "#FFFFFF" if r_i == 0 else (GREEN_HDR if c_i == 2 else INK),
                "background_color": NAVY if r_i == 0 else ("#F8FAFC" if r_i % 2 == 1 else "#EEF2F6"),
            }
            ops.append(cell_op)
    ops.append({
        "op": "set-notes", "slide": "S6",
        "text": "Speaker 2: Highlight that before running a single benchmark, we proved numerical equivalence to HuggingFace generate() and verified strict budget caps across all 12 policies.",
    })

    # ---------------- SLIDE 7: Working Project Demonstration ----------------
    ops += header_ops(
        "S7", 7, "4. Working Project Demonstration",
        "Zero-GPU Live Demo: Interactive KV Visualizer + CLI Verification",
        "Live Commands:  start outputs/anchordecay_visualizer.html   |   python scripts/exam_demo.py --all",
    )
    ops += [
        {
            "op": "add-textbox", "slide": "S7",
            "text": "A. Live KV Walkthrough (anchordecay_visualizer.html)",
            "x": 28, "y": 72, "width": 328, "height": 20,
            "font_size": 10, "bold": True, "color": ACCENT, "font_family": "Roboto",
        },
        # Image inserted at x=28, y=94, width=328, height=254 in pass 2
        {
            "op": "add-textbox", "slide": "S7",
            "text": "B. Live CPU Unit Tests, Segmenter & Audit (exam_demo.py)",
            "x": 368, "y": 72, "width": 324, "height": 20,
            "font_size": 10, "bold": True, "color": ACCENT, "font_family": "Roboto",
        },
        # Image inserted at x=368, y=94, width=324, height=200 in pass 2
        {
            "op": "add-textbox", "slide": "S7",
            "text": (
                "• Interactive browser walkthrough proves how AnchorDecay (oldest) retains F = 18 while StepDelete & lowA lose it.\n"
                "• Offline paper companion (exam_dashboard.html) & 12-second full pipeline recompilation (compile_all_results.py)."
            ),
            "x": 368, "y": 300, "width": 324, "height": 58,
            "font_size": 9.5, "color": INK, "background_color": CARD,
            "font_family": "Roboto", "line_spacing": 120,
        },
        {
            "op": "set-notes", "slide": "S7",
            "text": "Speaker 2 (Live Demo transition): Switch to the browser to show anchordecay_visualizer.html stepping through flushes in real time, then run python scripts/exam_demo.py --all in PowerShell.",
        },
    ]

    # ---------------- SLIDE 8: Run 1 -> Run 2 AutoTune Pivot ----------------
    ops += header_ops(
        "S8", 8, "5. Results & Evaluation — Run 1 → Run 2 Evolution",
        "Train-Split AutoTune: Fixing Non-Termination (lowA → oldest)",
        "Held-out GSM8K (n=200, B=160): Accuracy 58.0% → 60.2%, Loops cut 4.4× (8.83% → 2.00%), NonTerm 53.3% → 23.2%.",
    )
    ops += [
        {
            "op": "add-textbox", "slide": "S8",
            "text": "9 configs screened on 60 GSM8K train problems via Score = Acc − 0.25·NonTerm − 0.10·Loop → winner: anchor_evict = 'oldest' (0.5153 vs 0.4206).",
            "x": 28, "y": 72, "width": 664, "height": 24,
            "font_size": 10.5, "color": INK, "font_family": "Roboto",
        },
        # Image fig3 inserted at x=30, y=100, width=660, height=248 in pass 2
        {
            "op": "set-notes", "slide": "S8",
            "text": "Speaker 2: Explain why Run 1's lowA kept ancient high-norm filler words forever (53.3% non-termination), and how train-only AutoTune cleanly selected oldest-first Tier-2 eviction.",
        },
    ]

    # ---------------- SLIDE 9: GSM8K Headline Results ----------------
    ops += header_ops(
        "S9", 9, "5. Results & Evaluation — Math Reasoning Benchmark",
        "GSM8K Headline Comparison (n = 200 Test Problems, B_gen = 160)",
        "Honest Result: AnchorDecay (60.2%) beats R-KV Pinned (+22.0 pp) & R-KV (+51.7 pp), but trails per-head PromptRandom (70.0%).",
    )
    ops += [
        {
            "op": "add-textbox", "slide": "S9",
            "text": "FullKV: 84.2%  |  PromptRandom (per-head): 70.0%  |  StepDelete: 63.0%  |  AnchorDecay: 60.2%  |  R-KV Pinned: 38.2%  |  R-KV: 8.5%",
            "x": 28, "y": 72, "width": 664, "height": 22,
            "font_size": 10.5, "bold": True, "color": ACCENT, "font_family": "Roboto",
        },
        # Image fig1 inserted at x=36, y=98, width=648, height=262 in pass 2
        {
            "op": "set-notes", "slide": "S9",
            "text": "Speaker 3: Present GSM8K results transparently with 95% cluster-bootstrap CIs. Note two reasons PromptRandom leads here: 56 independent per-head masks and GSM8K numbers already sitting in the pinned prompt.",
        },
    ]

    # ---------------- SLIDE 10: Stated-Once Regime Split ----------------
    ops += header_ops(
        "S10", 10, "5. Results & Evaluation — Delayed-Dependency Discovery",
        "Stated-Once (n = 120, B_gen = 512): Derived vs. Stated Regime Split",
        "Breakthrough: On Derived tasks (n=60), AnchorDecay is #1 (53.3%), beating StepDelete by +13.33 pp (95% CI [+5.0, +21.7], sig.)!",
    )
    ops += [
        {
            "op": "add-textbox", "slide": "S10",
            "text": "Left (Derived — computed mid-trace): AnchorDecay leads at long delay (36.7% vs 25.0% PromptRandom, +11.7 pp).  Right (Stated — already in pinned prompt): distractor anchors hurt.",
            "x": 28, "y": 72, "width": 664, "height": 26,
            "font_size": 9.8, "color": INK, "font_family": "Roboto",
        },
        # Image fig2 inserted at x=30, y=102, width=660, height=254 in pass 2
        {
            "op": "set-notes", "slide": "S10",
            "text": "Speaker 3: Highlight our central scientific finding. Aggregate Stated-Once hides two opposite regimes: when X is computed mid-reasoning and needed after 6 distractors, AnchorDecay wins significantly.",
        },
    ]

    # ---------------- SLIDE 11: Diagnostics & Fixed-Trace Replay ----------------
    ops += header_ops(
        "S11", 11, "5. Results & Evaluation — Root-Cause Diagnostics",
        "Why Value-Norm Missed Digits & Partial Phase 5 Selector Ablation",
        "Probe: Top-5% Value-norm picks 93.5% words vs 3.7% digits  →  Attention anchors reach 69.9% vs 64.8% (matched n=73).",
    )
    ops += [
        {
            "op": "add-textbox", "slide": "S11",
            "text": "Fixed-Trace Replay (n=30 GSM8K): FullKV 90.64% argmax agreement > PromptRandom 85.79% > AnchorDecay 85.39% > StepDelete 84.91% > R-KV Pinned 84.54%.",
            "x": 28, "y": 72, "width": 664, "height": 24,
            "font_size": 10, "color": INK, "font_family": "Roboto",
        },
        # Image fig4 inserted at x=30, y=100, width=660, height=248 in pass 2
        {
            "op": "set-notes", "slide": "S11",
            "text": "Speaker 3: Show how our Phase 2 token-type probe predicted the exact GSM8K bottleneck—Value-norm favors discourse words over digits—and partial Phase 5 H1 confirmed Attention anchors recover +5.1 pp.",
        },
    ]

    # ---------------- SLIDE 12: Outcomes, Challenges, Future Scope & Team ----------------
    ops += [
        {"op": "add-slide", "layout": "BLANK", "id": "S12"},
        {"op": "set-background", "slide": "S12", "color": NAVY},
        {
            "op": "add-textbox", "slide": "S12", "text": "6. KEY OUTCOMES, CHALLENGES, FUTURE SCOPE & CONTRIBUTIONS",
            "x": 28, "y": 12, "width": 580, "height": 18,
            "font_size": 9, "bold": True, "color": GOLD, "font_family": "Roboto",
        },
        {
            "op": "add-textbox", "slide": "S12", "text": "12 / 12",
            "x": 620, "y": 12, "width": 72, "height": 18,
            "font_size": 9, "bold": True, "color": "#BCCCDC", "font_family": "Roboto", "alignment": "END",
        },
        {
            "op": "add-textbox", "slide": "S12", "text": "Summary, Limitations & Next Steps",
            "x": 28, "y": 28, "width": 664, "height": 32,
            "font_size": 20, "bold": True, "color": "#FFFFFF", "font_family": "Roboto",
        },
        # 3 top cards
        {
            "op": "add-textbox", "slide": "S12",
            "text": (
                "Key Outcomes\n"
                "• RoPE-safe 4-state kvevict engine (all Gate 1/3 tests PASS).\n"
                "• #1 on Derived delayed recall (+13.33 pp sig. over StepDelete).\n"
                "• Train AutoTune cut loops 4.4× & non-termination by 30.1 pp."
            ),
            "x": 28, "y": 68, "width": 212, "height": 168,
            "font_size": 10, "color": "#FFFFFF", "background_color": NAVY_CARD,
            "font_family": "Roboto", "line_spacing": 125,
        },
        {
            "op": "add-textbox", "slide": "S12",
            "text": (
                "Challenges & Limitations\n"
                "• Value-norm over-selects words (93.5%) vs digits (3.7%).\n"
                "• Python flush overhead: 0.72s vs 0.02s random eviction.\n"
                "• Single 1.5B model & heuristic unlabelled step boundaries."
            ),
            "x": 254, "y": 68, "width": 212, "height": 168,
            "font_size": 10, "color": "#FFFFFF", "background_color": NAVY_CARD,
            "font_family": "Roboto", "line_spacing": 125,
        },
        {
            "op": "add-textbox", "slide": "S12",
            "text": (
                "Future Scope\n"
                "• Pair Run 2 'oldest' eviction with Attention + digit-aware anchors.\n"
                "• Custom Triton/CUDA fused gather kernel for sub-20ms flushes.\n"
                "• Scale to 7B–14B models & per-KV-head anchor masks."
            ),
            "x": 480, "y": 68, "width": 212, "height": 168,
            "font_size": 10, "color": "#FFFFFF", "background_color": NAVY_CARD,
            "font_family": "Roboto", "line_spacing": 125,
        },
        # Team Contributions card
        {
            "op": "add-textbox", "slide": "S12",
            "text": (
                "Individual Team Contributions (edit/confirm roles as needed):\n"
                "• Singh Vivek Sunilkumar: Problem formulation, 4-state policy design, heuristic segmenter & retention signal formulation.\n"
                "• Swapnil Santosh Akhade: Batched RoPE-safe DynamicCache engine, QCapture SDPA hook, Colab A100 sweeps & AutoTune.\n"
                "• Mansi Harish Somani: Stated-Once benchmark, cluster-bootstrap statistical audit, interactive visualizers & documentation."
            ),
            "x": 28, "y": 248, "width": 664, "height": 108,
            "font_size": 10, "color": "#F0F4F8", "background_color": "#244B75",
            "font_family": "Roboto", "line_spacing": 128,
        },
        {
            "op": "add-textbox", "slide": "S12",
            "text": "Thank You!   ·   Ready for Live Demonstration & Viva Questions",
            "x": 28, "y": 364, "width": 664, "height": 26,
            "font_size": 12, "bold": True, "color": GOLD, "font_family": "Roboto", "alignment": "CENTER",
        },
        {
            "op": "set-notes", "slide": "S12",
            "text": "Speaker 3 (Closing — 45s): Summarize outcomes, state limitations transparently, propose combining Attention/digit anchors with oldest eviction next, and invite viva questions.",
        },
    ]
    return ops


def main() -> None:
    vis_crop = prepare_visualizer_crop()
    batch_ops = build_batch()
    batch_file = PRES_DIR / "slides_batch.json"
    batch_file.write_text(json.dumps(batch_ops, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {batch_file} ({len(batch_ops)} ops)")

    res = run_gslides(["mutate", "batch", PRES_ID, "-f", str(batch_file), "--json"], parse_json=True)
    resolved = res.get("resolved_ids", {})
    print("Batch applied:", json.dumps(resolved, indent=2))

    figs = ROOT / "outputs" / "figures"
    shots = ROOT / "submission" / "screenshots"
    images_to_insert = [
        ("S7", vis_crop, 28, 94, 328, 254),
        ("S7", shots / "01_terminal_unit_tests_and_audit.png", 368, 94, 324, 200),
        ("S8", figs / "fig3_failure_modes_and_autotune.png", 30, 102, 660, 248),
        ("S9", figs / "fig1_gsm8k_all_methods.png", 36, 98, 648, 262),
        ("S10", figs / "fig2_stated_once_regime_split.png", 30, 102, 660, 254),
        ("S11", figs / "fig4_vnorm_probe_and_h1_ablation.png", 30, 100, 660, 248),
    ]
    for placeholder_id, img_path, x, y, w, h in images_to_insert:
        slide_id = resolved[placeholder_id]
        run_gslides([
            "mutate", "insert-image-from-file", PRES_ID,
            "--slide", slide_id,
            "--file", str(img_path),
            "--x", str(x), "--y", str(y),
            "--width", str(w), "--height", str(h),
        ])
        print(f"  Inserted {img_path.name} onto {placeholder_id} ({slide_id})")

    pdf_out = PRES_DIR / "AnchorDecay_Presentation.pdf"
    pptx_out = PRES_DIR / "AnchorDecay_Presentation.pptx"
    run_gslides(["readonly", "export", PRES_ID, str(pdf_out), "--format", "pdf"])
    run_gslides(["readonly", "export", PRES_ID, str(pptx_out), "--format", "pptx"])
    print(f"Exported PDF ({pdf_out.stat().st_size / 1024:.1f} KiB) & PPTX ({pptx_out.stat().st_size / 1024:.1f} KiB)")

    # Export key slide thumbnails for visual QA
    for label, sid in [("01_title", "p"), ("04_method", resolved["S4"]), ("06_tests", resolved["S6"]),
                       ("07_demo", resolved["S7"]), ("10_stated_once", resolved["S10"]), ("12_summary", resolved["S12"])]:
        thumb_path = THUMBS_DIR / f"{label}.png"
        run_gslides(["readonly", "export-thumbnail", PRES_ID, str(thumb_path), "--slide", sid])
        print(f"  Thumbnail {thumb_path.name}")


if __name__ == "__main__":
    main()
