#!/usr/bin/env python3
"""Builds a clean, minimal 5-slide Google Slides presentation for AnchorDecay,
inserts visuals, and exports both PDF and PPTX copies plus PNG previews.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import fitz
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PRES_DIR = ROOT / "submission" / "presentation"
THUMBS_DIR = PRES_DIR / "thumbnails"
PRES_DIR.mkdir(parents=True, exist_ok=True)
THUMBS_DIR.mkdir(parents=True, exist_ok=True)

GSLIDES = shutil.which("gslides") or "gslides"

NAVY = "#16324F"
NAVY_CARD = "#1E3F63"
ACCENT = "#1F4E79"
GOLD = "#E09F3E"
PAPER = "#FBFAF7"
INK = "#1F2933"
MUTED = "#64748B"
CARD = "#EEF2F6"
RULE = "#CBD5E1"
GREEN = "#1B6B4A"


def run_gslides(args: list[str], parse_json: bool = False) -> str | dict:
    # Invoke gslides binary directly if present in Antigravity bin, else via cmd
    bin_exe = Path.home() / ".gemini" / "antigravity" / "bin" / "gslides.exe"
    if bin_exe.exists():
        cmd = [str(bin_exe), *args]
    elif sys.platform == "win32":
        cmd = ["cmd", "/c", GSLIDES, *args]
    else:
        cmd = [GSLIDES, *args]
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
    im.crop((0, 0, w, min(h, 1160))).save(dst)
    return dst


def slide_header(sid: str, num: int, title: str) -> list[dict]:
    return [
        {"op": "add-slide", "layout": "BLANK", "id": sid},
        {"op": "set-background", "slide": sid, "color": PAPER},
        {
            "op": "add-textbox", "slide": sid, "text": title,
            "x": 36, "y": 22, "width": 590, "height": 36,
            "font_size": 24, "bold": True, "color": NAVY, "font_family": "Roboto",
        },
        {
            "op": "add-textbox", "slide": sid, "text": f"{num} / 5",
            "x": 630, "y": 28, "width": 54, "height": 22,
            "font_size": 11, "bold": True, "color": MUTED, "font_family": "Roboto", "alignment": "END",
        },
        {
            "op": "add-shape", "slide": sid, "shape_type": "RECTANGLE",
            "x": 36, "y": 62, "width": 648, "height": 2, "background_color": RULE,
        },
    ]


def build_batch() -> list[dict]:
    ops: list[dict] = []

    # ---------------- SLIDE 1: Title ----------------
    ops += [
        {"op": "delete-element", "element": "i0"},
        {"op": "delete-element", "element": "i1"},
        {"op": "set-background", "slide": "p", "color": NAVY},
        {
            "op": "add-textbox", "slide": "p",
            "text": "MIT ACADEMY OF ENGINEERING, PUNE  ·  CSE (AI & ML)",
            "x": 60, "y": 48, "width": 600, "height": 22,
            "font_size": 11, "bold": True, "color": GOLD, "font_family": "Roboto", "alignment": "CENTER",
        },
        {
            "op": "add-textbox", "slide": "p",
            "text": "AnchorDecay",
            "x": 60, "y": 88, "width": 600, "height": 64,
            "font_size": 46, "bold": True, "color": "#FFFFFF", "font_family": "Roboto", "alignment": "CENTER",
        },
        {
            "op": "add-textbox", "slide": "p",
            "text": "Progressive KV-Cache Eviction for Multi-Step Reasoning Models",
            "x": 70, "y": 156, "width": 580, "height": 36,
            "font_size": 18, "color": "#D9E2EC", "font_family": "Roboto", "alignment": "CENTER",
        },
        {
            "op": "add-shape", "slide": "p", "shape_type": "RECTANGLE",
            "x": 280, "y": 206, "width": 160, "height": 3, "background_color": GOLD,
        },
        {
            "op": "add-textbox", "slide": "p",
            "text": (
                "Singh Vivek Sunilkumar  ·  Swapnil Santosh Akhade  ·  Mansi Harish Somani\n"
                "Guide: Mrs. Anita Shingade   |   Group: XX"
            ),
            "x": 80, "y": 232, "width": 560, "height": 86,
            "font_size": 14, "color": "#FFFFFF", "background_color": NAVY_CARD,
            "font_family": "Roboto", "alignment": "CENTER", "content_alignment": "MIDDLE", "line_spacing": 150,
        },
        {
            "op": "set-notes", "slide": "p",
            "text": "Introduce AnchorDecay: training-free KV-cache compression for reasoning LLMs (DeepSeek-R1-Distill-Qwen-1.5B).",
        },
    ]

    # ---------------- SLIDE 2: Problem & 4-State Solution ----------------
    ops += slide_header("S2", 2, "Problem & Proposed Solution")
    ops += [
        {
            "op": "add-textbox", "slide": "S2", "text": "The Problem",
            "x": 36, "y": 82, "width": 308, "height": 32,
            "font_size": 15, "bold": True, "color": "#FFFFFF", "background_color": ACCENT,
            "font_family": "Roboto", "content_alignment": "MIDDLE",
        },
        {
            "op": "add-textbox", "slide": "S2",
            "text": (
                "• Reasoning LLMs generate 1,500–2,500+ thinking tokens.\n\n"
                "• KV cache grows linearly (28 KiB / token).\n\n"
                "• Token pruning breaks active math.\n\n"
                "• Deleting whole steps erases intermediate values needed later."
            ),
            "x": 36, "y": 114, "width": 308, "height": 254,
            "font_size": 13.5, "color": INK, "background_color": CARD,
            "font_family": "Roboto", "line_spacing": 125,
        },
        {
            "op": "add-textbox", "slide": "S2", "text": "AnchorDecay (4-State Policy)",
            "x": 376, "y": 82, "width": 308, "height": 32,
            "font_size": 15, "bold": True, "color": "#FFFFFF", "background_color": GREEN,
            "font_family": "Roboto", "content_alignment": "MIDDLE",
        },
        {
            "op": "add-textbox", "slide": "S2",
            "text": (
                "1. PINNED: Keep prompt tokens forever.\n\n"
                "2. BUFFER: Keep newest 32 tokens intact.\n\n"
                "3. TIER 1: Keep completed steps whole.\n\n"
                "4. TIER 2: Demote old steps to top-3 anchor tokens; evict oldest first."
            ),
            "x": 376, "y": 114, "width": 308, "height": 254,
            "font_size": 13.5, "color": INK, "background_color": "#EBF5F0",
            "font_family": "Roboto", "line_spacing": 125,
        },
        {
            "op": "set-notes", "slide": "S2",
            "text": "Explain why KV cache grows during Chain-of-Thought and how AnchorDecay keeps top-3 anchors from old steps instead of deleting them.",
        },
    ]

    # ---------------- SLIDE 3: Literature Review & Our Approach ----------------
    ops += slide_header("S3", 3, "Literature Review & Our Approach")
    cards_s3 = [
        (
            36, "#9B2C2C", "#FDF2F2",
            "R-KV (2025)\nToken-Level Eviction",
            "• Scores and drops single tokens using attention and redundancy.\n\n"
            "• Gap: Breaks active equations mid-step, causing loops and low accuracy.",
        ),
        (
            258, "#B45309", "#FEF6E7",
            "ChunkKV (NeurIPS 2025)\nWhole-Chunk Eviction",
            "• Groups tokens into chunks and keeps or drops entire chunks together.\n\n"
            "• Gap: Dropping a full step erases intermediate numbers needed later.",
        ),
        (
            480, GREEN, "#EBF5F0",
            "AnchorDecay (Ours)\nProgressive Step Demotion",
            "• Keeps recent steps whole, but shrinks old steps to top-3 anchor tokens.\n\n"
            "• Benefit: Saves memory while keeping earlier results alive.",
        ),
    ]
    for x, hdr_c, bg_c, h_txt, b_txt in cards_s3:
        ops += [
            {
                "op": "add-textbox", "slide": "S3", "text": h_txt,
                "x": x, "y": 82, "width": 204, "height": 48,
                "font_size": 13, "bold": True, "color": "#FFFFFF", "background_color": hdr_c,
                "font_family": "Roboto", "alignment": "CENTER", "content_alignment": "MIDDLE",
            },
            {
                "op": "add-textbox", "slide": "S3", "text": b_txt,
                "x": x, "y": 130, "width": 204, "height": 238,
                "font_size": 13, "color": INK, "background_color": bg_c,
                "font_family": "Roboto", "line_spacing": 128,
            },
        ]
    ops.append({
        "op": "set-notes", "slide": "S3",
        "text": "Compare R-KV (drops isolated tokens), ChunkKV (keeps/drops entire chunks), and AnchorDecay (progressively shrinks old reasoning steps to 3 anchor tokens). Then switch tabs for the live demo.",
    })

    # ---------------- SLIDE 4: Key Results & Evaluation ----------------
    ops += slide_header("S4", 4, "Results & Evaluation")
    ops += [
        {
            "op": "add-textbox", "slide": "S4",
            "text": (
                "• Remembering Earlier Steps: AnchorDecay ranked #1 (53.3%), beating full step deletion (40.0%) by +13.3%.\n"
                "• Math Problems (GSM8K): Reached 60.2% accuracy and reduced endless looping by 4.4× (8.8% → 2.0%)."
            ),
            "x": 36, "y": 72, "width": 648, "height": 44,
            "font_size": 12.5, "bold": True, "color": INK, "font_family": "Roboto", "line_spacing": 132,
        },
        # fig2 inserted at x=42, y=122, width=636, height=245
        {
            "op": "set-notes", "slide": "S4",
            "text": "Explain simply: when the model computes a number early and needs it several steps later, AnchorDecay comes #1 (53.3% vs 40.0% for deleting whole steps), and cuts looping 4.4x on math.",
        },
    ]

    # ---------------- SLIDE 5: Outcomes, Challenges & Future Scope ----------------
    ops += [
        {"op": "add-slide", "layout": "BLANK", "id": "S5"},
        {"op": "set-background", "slide": "S5", "color": NAVY},
        {
            "op": "add-textbox", "slide": "S5", "text": "Key Outcomes, Challenges & Future Scope",
            "x": 36, "y": 24, "width": 590, "height": 36,
            "font_size": 24, "bold": True, "color": "#FFFFFF", "font_family": "Roboto",
        },
        {
            "op": "add-textbox", "slide": "S5", "text": "5 / 5",
            "x": 630, "y": 30, "width": 54, "height": 22,
            "font_size": 11, "bold": True, "color": "#BCCCDC", "font_family": "Roboto", "alignment": "END",
        },
        {
            "op": "add-textbox", "slide": "S5",
            "text": (
                "Key Outcomes\n\n"
                "• Built RoPE-safe batched KV eviction engine.\n\n"
                "• +13.3 pp gain on delayed mid-trace recall.\n\n"
                "• 4.4× fewer loops via train AutoTune."
            ),
            "x": 36, "y": 82, "width": 204, "height": 236,
            "font_size": 13, "color": "#FFFFFF", "background_color": NAVY_CARD,
            "font_family": "Roboto", "line_spacing": 120,
        },
        {
            "op": "add-textbox", "slide": "S5",
            "text": (
                "Challenges\n\n"
                "• Value-norm picks words (93.5%) over digits (3.7%).\n\n"
                "• Python flush adds 0.72s latency.\n\n"
                "• Tested on 1.5B model scale."
            ),
            "x": 258, "y": 82, "width": 204, "height": 236,
            "font_size": 13, "color": "#FFFFFF", "background_color": NAVY_CARD,
            "font_family": "Roboto", "line_spacing": 120,
        },
        {
            "op": "add-textbox", "slide": "S5",
            "text": (
                "Future Scope\n\n"
                "• Attention + digit-aware anchors (+5.1 pp in pilot).\n\n"
                "• Custom CUDA / Triton kernel for fast flushes.\n\n"
                "• Scale to 7B–14B models."
            ),
            "x": 480, "y": 82, "width": 204, "height": 236,
            "font_size": 13, "color": "#FFFFFF", "background_color": NAVY_CARD,
            "font_family": "Roboto", "line_spacing": 120,
        },
        {
            "op": "add-textbox", "slide": "S5",
            "text": "Thank You!   ·   Questions & Live Demonstration",
            "x": 36, "y": 344, "width": 648, "height": 30,
            "font_size": 15, "bold": True, "color": GOLD, "font_family": "Roboto", "alignment": "CENTER",
        },
        {
            "op": "set-notes", "slide": "S5",
            "text": "Conclude concisely with outcomes, honest challenges (word bias & Python flush cost), and future work (Attention anchors + Triton kernel).",
        },
    ]
    return ops


def main() -> None:
    pres_id = sys.argv[1]
    vis_crop = prepare_visualizer_crop()
    batch_ops = build_batch()
    batch_file = PRES_DIR / "slides_batch.json"
    batch_file.write_text(json.dumps(batch_ops, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {batch_file} ({len(batch_ops)} ops)")

    res = run_gslides(["mutate", "batch", pres_id, "-f", str(batch_file), "--json"], parse_json=True)
    assert isinstance(res, dict)
    resolved = res["resolved_ids"]
    print("Resolved slide IDs:", resolved)

    figs = ROOT / "outputs" / "figures"
    images = [
        ("S4", figs / "fig2_stated_once_regime_split.png", 42, 122, 636, 245),
    ]
    for pid, img_path, x, y, w, h in images:
        run_gslides([
            "mutate", "insert-image-from-file", pres_id,
            "--slide", resolved[pid],
            "--file", str(img_path),
            "--x", str(x), "--y", str(y),
            "--width", str(w), "--height", str(h),
        ])
        print(f"  Inserted {img_path.name} -> {pid}")

    pdf_out = PRES_DIR / "AnchorDecay_Presentation.pdf"
    pptx_out = PRES_DIR / "AnchorDecay_Presentation.pptx"
    run_gslides(["readonly", "export", pres_id, str(pdf_out), "--format", "pdf"])
    run_gslides(["readonly", "export", pres_id, str(pptx_out), "--format", "pptx"])

    # Clear old thumbnails and render all 5 slides from PDF
    for old in THUMBS_DIR.glob("*.png"):
        old.unlink()
    doc = fitz.open(pdf_out)
    print(f"Exported PDF ({doc.page_count} pages) & PPTX")
    for idx in range(doc.page_count):
        out_png = THUMBS_DIR / f"slide_{idx+1:02d}.png"
        doc[idx].get_pixmap(dpi=150).save(out_png)
        print(f"  Rendered {out_png.name}")
    doc.close()


if __name__ == "__main__":
    main()
