#!/usr/bin/env python3
"""Builds outputs/exam_dashboard.html: a plain, self-contained project page
(read like a paper companion site) from outputs/compiled_data.json.

Everything is rendered to static HTML/SVG here, so the page needs no
JavaScript, no network and no external assets.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
E = html.escape

ACCENT = "#1f4e79"
INK = "#2b2b28"
GREY = "#8a8780"
LIGHT = "#e4e1d9"

GSM_LABELS = {
    "prompt_random_native_B160_c3714378": "PromptRandom, per-head",
    "prompt_random_shared_B160_c3714378": "PromptRandom, shared mask",
    "step_delete_B160_41cc9a1c": "StepDelete (Run 1 config)",
    "step_delete_B160_5192537b": "StepDelete",
    "thinkv_inspired_B160_c3714378": "ThinKV-style",
    "anchordecay_B160_304f92c9": "AnchorDecay",
    "vase_inspired_B160_c3714378": "VaSE-style",
    "anchordecay_B160_a04b7c39": "AnchorDecay (Run 1 config)",
    "rkv_pinned_B160_c3714378": "R-KV, prompt pinned",
    "rkv_B160_c3714378": "R-KV",
    "fullkv_Binf": "Full cache",
    "prompt_random_native_B336_c3714378": "PromptRandom, per-head (B=336)",
    "prompt_random_shared_B336_c3714378": "PromptRandom, shared (B=336, partial)",
    "anchordecay_B160_32ec1918": "AnchorDecay, k-means anchors (n=43)",
    "anchordecay_B160_c7ce2eac": "AnchorDecay, attention anchors (n=73)",
    "anchordecay_B160_7668a033": "AnchorDecay, random anchors (n=73)",
}
METHOD_NAMES = {
    "fullkv": "Full cache",
    "anchordecay": "AnchorDecay",
    "prompt_random_native": "PromptRandom",
    "step_delete": "StepDelete",
    "rkv_pinned": "R-KV (pinned)",
}


def pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}"


# --------------------------------------------------------------------- tables
def table(caption: str, headers, rows, num_cols=(), hl=(), note: str | None = None) -> str:
    h = [f'<table><caption><span class="tno">{E(caption.split(".")[0])}.</span>'
         f'{E(caption.split(".", 1)[1]) if "." in caption else ""}</caption><thead><tr>']
    for i, col in enumerate(headers):
        h.append(f'<th class="{"n" if i in num_cols else ""}">{col}</th>')
    h.append("</tr></thead><tbody>")
    for ri, row in enumerate(rows):
        h.append(f'<tr class="{"hl" if ri in hl else ""}">')
        for i, cell in enumerate(row):
            h.append(f'<td class="{"n" if i in num_cols else ""}">{cell}</td>')
        h.append("</tr>")
    h.append("</tbody></table>")
    if note:
        h.append(f'<p class="tnote">{note}</p>')
    return "".join(h)


# --------------------------------------------------------------------- charts
def dot_plot(rows, xmin, xmax, ticks, ref=None, ref_label="", label_w=220, width=700, aria=""):
    row_h, top = 26, 24
    height = top + len(rows) * row_h + 28
    plot_w = width - label_w - 70
    sx = lambda v: label_w + (v - xmin) / (xmax - xmin) * plot_w  # noqa: E731
    p = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{E(aria)}">']
    base = top + len(rows) * row_h
    for t in ticks:
        x = sx(t)
        p.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{base}" stroke="{LIGHT}"/>')
        p.append(f'<text x="{x:.1f}" y="{base + 16}" text-anchor="middle" class="tick">{t:g}</text>')
    if ref is not None:
        x = sx(ref)
        p.append(f'<line x1="{x:.1f}" y1="{top - 10}" x2="{x:.1f}" y2="{base}" stroke="{GREY}" stroke-dasharray="4 3"/>')
        p.append(f'<text x="{x - 4:.1f}" y="{top - 12}" text-anchor="end" class="tick">{E(ref_label)}</text>')
    for i, r in enumerate(rows):
        y = top + i * row_h + row_h / 2
        col = ACCENT if r.get("hl") else INK
        weight = ' font-weight="600"' if r.get("hl") else ""
        p.append(f'<text x="{label_w - 12}" y="{y + 4:.1f}" text-anchor="end" class="lab" fill="{col}"{weight}>{E(r["label"])}</text>')
        p.append(f'<line x1="{label_w}" y1="{y:.1f}" x2="{label_w + plot_w}" y2="{y:.1f}" stroke="{LIGHT}" stroke-dasharray="1 3"/>')
        right = r["v"]
        if r.get("lo") is not None:
            p.append(f'<line x1="{sx(r["lo"]):.1f}" y1="{y:.1f}" x2="{sx(r["hi"]):.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="1.4"/>')
            right = r["hi"]
        p.append(f'<circle cx="{sx(r["v"]):.1f}" cy="{y:.1f}" r="4" fill="{col}"/>')
        p.append(f'<text x="{sx(right) + 8:.1f}" y="{y + 4:.1f}" class="val" fill="{col}">{E(r["txt"])}</text>')
    p.append("</svg>")
    return "".join(p)


def delay_chart(fac) -> str:
    series = [
        ("fullkv", "Full cache", GREY, "4 3"),
        ("anchordecay", "AnchorDecay", ACCENT, ""),
        ("prompt_random_native", "PromptRandom", INK, ""),
        ("step_delete", "StepDelete", INK, "5 3"),
        ("rkv_pinned", "R-KV (pinned)", GREY, ""),
    ]
    delays = ["short", "medium", "long"]
    width, height = 830, 300
    panel_w, top, bottom = 236, 34, 248
    p = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
         f'aria-label="Stated-Once accuracy by delay, derived and stated values">']
    for pi, (info, title) in enumerate([("derived", "Value computed during reasoning"),
                                         ("stated", "Value given in the prompt")]):
        x0 = 44 + pi * 416
        sx = lambda i: x0 + i * (panel_w / 2)  # noqa: E731
        sy = lambda v: bottom - v / 100 * (bottom - top)  # noqa: E731
        p.append(f'<text x="{x0}" y="16" class="ptitle">{E(title)}</text>')
        for t in (0, 25, 50, 75, 100):
            p.append(f'<line x1="{x0}" y1="{sy(t):.1f}" x2="{x0 + panel_w}" y2="{sy(t):.1f}" stroke="{LIGHT}"/>')
            p.append(f'<text x="{x0 - 8}" y="{sy(t) + 4:.1f}" text-anchor="end" class="tick">{t}</text>')
        for i, d in enumerate(["1 task", "3 tasks", "6 tasks"]):
            p.append(f'<text x="{sx(i):.1f}" y="{bottom + 18}" text-anchor="middle" class="tick">{d}</text>')
        ends = []
        for key, name, col, dash in series:
            vals = [fac[(key, info, d)] * 100 for d in delays]
            pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(vals))
            w = 2.2 if key == "anchordecay" else 1.3
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            p.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{w}"{dash_attr}/>')
            for i, v in enumerate(vals):
                p.append(f'<circle cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="2.8" fill="{col}">'
                         f'<title>{E(name)}, {delays[i]} delay: {v:.1f}%</title></circle>')
            ends.append([sy(vals[-1]), name, col, vals[-1]])
        # direct labels at line ends, nudged apart so they do not overlap
        ends.sort(key=lambda e: e[0])
        for j in range(1, len(ends)):
            if ends[j][0] - ends[j - 1][0] < 13:
                ends[j][0] = ends[j - 1][0] + 13
        for y, name, col, v in ends:
            weight = ' font-weight="600"' if name == "AnchorDecay" else ""
            p.append(f'<text x="{x0 + panel_w + 8}" y="{y + 4:.1f}" class="lab" fill="{col}"{weight}>'
                     f'{E(name)} {v:.0f}</text>')
    p.append(f'<text x="44" y="{height - 6}" class="tick">Accuracy (%) against the number of distractor tasks between seeing the value and needing it.</text>')
    p.append("</svg>")
    return "".join(p)


def dumbbell_plot(rows, xmin, xmax, ticks, leg_a, leg_b, label_w=200, width=700, aria="") -> str:
    """Two-point Cleveland dot plot comparing state A (open grey circle) -> state B (filled accent circle)."""
    row_h, top = 28, 30
    height = top + len(rows) * row_h + 28
    plot_w = width - label_w - 86
    sx = lambda v: label_w + (v - xmin) / (xmax - xmin) * plot_w  # noqa: E731
    base = top + len(rows) * row_h
    p = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{E(aria)}">']
    p.append(f'<circle cx="{label_w}" cy="11" r="3.6" fill="#fbfaf7" stroke="{INK}" stroke-width="1.4"/>')
    p.append(f'<text x="{label_w + 9}" y="15" class="tick">{E(leg_a)}</text>')
    p.append(f'<circle cx="{label_w + 155}" cy="11" r="3.8" fill="{ACCENT}"/>')
    p.append(f'<text x="{label_w + 164}" y="15" class="tick" fill="{ACCENT}">{E(leg_b)}</text>')
    for t in ticks:
        x = sx(t)
        p.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{base}" stroke="{LIGHT}"/>')
        p.append(f'<text x="{x:.1f}" y="{base + 16}" text-anchor="middle" class="tick">{t:g}</text>')
    for i, r in enumerate(rows):
        y = top + i * row_h + row_h / 2
        xa, xb = sx(r["a"]), sx(r["b"])
        p.append(f'<text x="{label_w - 12}" y="{y + 4:.1f}" text-anchor="end" class="lab" fill="{INK}">{E(r["label"])}</text>')
        p.append(f'<line x1="{label_w}" y1="{y:.1f}" x2="{label_w + plot_w}" y2="{y:.1f}" stroke="{LIGHT}" stroke-dasharray="1 3"/>')
        p.append(f'<line x1="{xa:.1f}" y1="{y:.1f}" x2="{xb:.1f}" y2="{y:.1f}" stroke="{GREY}" stroke-width="1.4"/>')
        p.append(f'<circle cx="{xa:.1f}" cy="{y:.1f}" r="3.6" fill="#fbfaf7" stroke="{INK}" stroke-width="1.4"/>')
        p.append(f'<circle cx="{xb:.1f}" cy="{y:.1f}" r="3.8" fill="{ACCENT}"/>')
        rx = max(xa, xb) + 8
        p.append(f'<text x="{rx:.1f}" y="{y + 4:.1f}" class="val" fill="{INK}">{E(r["txt"])}</text>')
    p.append("</svg>")
    return "".join(p)


def cache_diagram() -> str:
    w, y, hgt = 720, 46, 34
    p = [f'<svg class="chart" viewBox="0 0 {w} 150" role="img" aria-label="Layout of the KV cache under AnchorDecay">']
    p.append(f'<text x="20" y="22" class="tick">older positions</text>')
    p.append(f'<text x="{w - 20}" y="22" text-anchor="end" class="tick">newest positions</text>')
    p.append(f'<line x1="110" y1="18" x2="{w - 130}" y2="18" stroke="{GREY}" marker-end="url(#arr)"/>')
    p.append('<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
             f'<path d="M0,0 L10,5 L0,10 z" fill="{GREY}"/></marker></defs>')
    # prompt
    p.append(f'<rect x="20" y="{y}" width="110" height="{hgt}" fill="#d9e2ec" stroke="{INK}" stroke-width="0.8"/>')
    # tier 2: anchors only
    p.append(f'<rect x="130" y="{y}" width="230" height="{hgt}" fill="#f6f4ef" stroke="{INK}" stroke-width="0.8"/>')
    for s in range(6):
        sx0 = 138 + s * 37
        p.append(f'<line x1="{sx0 + 33}" y1="{y + 4}" x2="{sx0 + 33}" y2="{y + hgt - 4}" stroke="{LIGHT}"/>')
        for a in (6, 15, 24):
            p.append(f'<rect x="{sx0 + a - 2}" y="{y + 8}" width="4" height="{hgt - 16}" fill="{ACCENT}"/>')
    # tier 1: full steps
    for s, sw in enumerate([62, 48, 70]):
        sx0 = 360 + sum([62, 48, 70][:s])
        p.append(f'<rect x="{sx0}" y="{y}" width="{sw}" height="{hgt}" fill="#c9d6e3" stroke="{INK}" stroke-width="0.8"/>')
    # buffer
    p.append(f'<rect x="540" y="{y}" width="160" height="{hgt}" fill="#ebe6da" stroke="{INK}" stroke-width="0.8"/>')
    labels = [
        (20, 130, "Prompt", "always kept"),
        (130, 360, "Older steps, demoted", "3 anchor tokens each"),
        (360, 540, "Completed steps", "kept in full"),
        (540, 700, "Recent buffer", "newest tokens"),
    ]
    for a, b, t1, t2 in labels:
        p.append(f'<path d="M{a + 2},{y + hgt + 8} v6 H{b - 2} v-6" fill="none" stroke="{GREY}"/>')
        p.append(f'<text x="{(a + b) / 2}" y="{y + hgt + 32}" text-anchor="middle" class="lab">{t1}</text>')
        p.append(f'<text x="{(a + b) / 2}" y="{y + hgt + 47}" text-anchor="middle" class="tick">{t2}</text>')
    p.append("</svg>")
    return "".join(p)


# --------------------------------------------------------------------- page
VIVA = [
    ("What does the project do, in one paragraph?",
     "It tests a KV-cache eviction policy for reasoning models. The cache is held under a fixed budget of generated "
     "tokens. The prompt and recent tokens are always kept; when space runs out, an older reasoning step is reduced to "
     "three tokens chosen by the size of their value vectors, instead of being deleted. We compare this with random "
     "eviction, R-KV-style scoring and deleting whole steps."),
    ("Why does the KV cache matter?",
     "Every generated token stores a key and a value vector in every layer. For this model that is "
     "2 × 28 layers × 2 KV heads × 128 dims × 2 bytes = 28 KiB per token, and reasoning traces run to thousands of tokens."),
    ("Why keep logical positions separate from cache indices?",
     "Keys are stored after rotary position encoding. When tokens are removed the tensor gets shorter, but each kept key "
     "still carries its original position, and new tokens must keep counting from the true position. The compaction "
     "test matched the uncompressed model to within 6.1e-5 in log-probability."),
    ("Why did you stop the original plan?",
     "The full grid (4 datasets × 3 budgets × 8 methods plus ablations) would have taken weeks of A100 time. Run 1 "
     "finished all methods on GSM8K at B=160; at B=336 the random baseline already matched the full cache, so the "
     "small budget was the informative one. Run 2 focused on four methods and two datasets."),
    ("What changed between Run 1 and Run 2?",
     "Only the rule for removing anchors: lowest value-norm first (Run 1) versus oldest first (Run 2), chosen on the "
     "training split. Non-termination on GSM8K fell from 53.3% to 23.2% and accuracy rose from 58.0% to 60.2%."),
    ("Why does random eviction beat AnchorDecay on GSM8K?",
     "The random baseline draws a different mask for each KV head, so the model can still reach most of its history "
     "through some head. Our probe also showed that value-norm favours words: 93% of the highest-scoring tokens are "
     "words and under 4% are digits, so anchors rarely keep the numbers GSM8K needs."),
    ("Where does AnchorDecay help?",
     "On Stated-Once problems where the value is computed during reasoning and needed several tasks later. There it "
     "scores 53.3% against 40.0% for StepDelete (paired difference 13.3 points, 95% CI 5.0 to 21.7). When the value is "
     "in the prompt, anchors only take up space and it is 10 points behind random eviction."),
    ("How are confidence intervals computed?",
     "By resampling problems, not individual runs. Each problem has several seeds, and treating those as independent "
     "would make the intervals too narrow."),
    ("What are the main limitations?",
     "One 1.5B model; segment boundaries are heuristic and not checked against hand labels; the anchor-selector "
     "comparison is partial (73 problems); baselines are our own re-implementations; and the policy code is slow "
     "Python (about 0.7 s of flush time per sequence)."),
    ("What would you try next?",
     "Keep the oldest-first rule but choose anchors by attention, or protect numeric tokens, and run the full "
     "matched-budget selector comparison."),
]


def build(data: dict) -> str:
    g = {r["cell"]: r for r in data["gsm8k_all"]}
    so = {r["method"]: r for r in data["stated_once_summary"]}
    fac = {(r["method"], r["info_type"], r["delay"]): r["acc"] for r in data["stated_once_factorial"]}

    def regime(m, info):
        return sum(fac[(m, info, d)] for d in ("short", "medium", "long")) / 3

    fk = g["fullkv_Binf"]
    ad, ad1 = g["anchordecay_B160_304f92c9"], g["anchordecay_B160_a04b7c39"]
    audit = data["audit"]

    # Figure 2: GSM8K dot plot
    gsm_rows = [r for r in data["gsm8k_all"] if r["B_gen"] == 160 and r["n_problems"] == 200]
    gsm_rows.sort(key=lambda r: -r["acc"])
    fig_gsm = dot_plot(
        [dict(label=GSM_LABELS[r["cell"]], v=r["acc"] * 100, lo=r["acc_lo"] * 100, hi=r["acc_hi"] * 100,
              txt=f'{r["acc"] * 100:.1f}', hl=r["cell"] == "anchordecay_B160_304f92c9") for r in gsm_rows],
        0, 100, [0, 20, 40, 60, 80, 100], ref=fk["acc"] * 100, ref_label=f'full cache {fk["acc"] * 100:.1f}',
        aria="GSM8K accuracy by method at a 160-token budget")

    # Table 1: main comparison
    t1_methods = [("prompt_random_native", "prompt_random_native_B160_c3714378"),
                  ("step_delete", "step_delete_B160_5192537b"),
                  ("anchordecay", "anchordecay_B160_304f92c9"),
                  ("rkv_pinned", "rkv_pinned_B160_c3714378")]
    t1_rows = [["Full cache", pct(fk["acc"]), pct(fk["nonterm_rate"]), pct(fk["loop_rate"]),
                pct(so["fullkv"]["acc"]), pct(regime("fullkv", "derived")), pct(regime("fullkv", "stated"))]]
    for m, cell in t1_methods:
        r = g[cell]
        t1_rows.append([METHOD_NAMES[m], pct(r["acc"]), pct(r["nonterm_rate"]), pct(r["loop_rate"]),
                        pct(so[m]["acc"]), pct(regime(m, "derived")), pct(regime(m, "stated"))])
    t1 = table("Table 1. Accuracy (%) at a fixed generated-cache budget.",
               ["Method", "GSM8K", "Didn't finish", "Looped", "Stated-Once", "&nbsp;derived", "&nbsp;stated"],
               t1_rows, num_cols=range(1, 7), hl={3},
               note="GSM8K: 200 test problems, B = 160 generated tokens. Stated-Once: 120 problems (60 derived, 60 "
                    "stated), B = 512. “Didn't finish” means the run hit the 4,096-token limit. Full cache is "
                    "unconstrained and shown for reference only.")

    # Table 2: paired differences
    hp = data["headline_paired"]
    bname = {"prompt_random_native": "PromptRandom", "rkv_pinned": "R-KV (pinned)", "step_delete": "StepDelete"}
    t2_rows = []
    for r in hp:
        b = bname[r["b"].split("_B")[0]]
        ds = "GSM8K" if r["dataset"] == "gsm8k" else "Stated-Once, all"
        t2_rows.append([ds, b, f'{r["diff"] * 100:+.1f}', f'{r["ci_lo"] * 100:+.1f} to {r["ci_hi"] * 100:+.1f}',
                        f'{r["wins"]} / {r["ties"]} / {r["losses"]}'])
    for r in data["stated_once_regime_paired"]:
        t2_rows.append([f'Stated-Once, {r["info_type"]}', r["baseline"].replace("PromptRandom Native", "PromptRandom"),
                        f'{r["diff_pp"]:+.1f}', f'{r["ci_lo_pp"]:+.1f} to {r["ci_hi_pp"]:+.1f}',
                        f'{r["wins"]} / {r["ties"]} / {r["losses"]}'])
    hl2 = {i for i, row in enumerate(t2_rows) if row[0] == "Stated-Once, derived" and row[1] == "StepDelete"}
    t2 = table("Table 2. AnchorDecay minus each baseline, in percentage points.",
               ["Data", "Baseline", "Difference", "95% interval", "Problems won / tied / lost"],
               t2_rows, num_cols={2, 3, 4}, hl=hl2,
               note="Paired by problem; intervals from a bootstrap that resamples problems. An interval that "
                    "contains zero means the difference is not distinguishable from noise at this sample size.")

    forest_items = []
    for r in hp:
        if r["dataset"] == "gsm8k":
            b = bname[r["b"].split("_B")[0]]
            forest_items.append(dict(
                label=f"GSM8K vs {b}", v=r["diff"] * 100, lo=r["ci_lo"] * 100, hi=r["ci_hi"] * 100,
                txt=f'{r["diff"] * 100:+.1f}', hl=False))
    for r in data["stated_once_regime_paired"]:
        b = r["baseline"].replace("PromptRandom Native", "PromptRandom")
        forest_items.append(dict(
            label=f'Stated-Once ({r["info_type"]}) vs {b}', v=r["diff_pp"], lo=r["ci_lo_pp"], hi=r["ci_hi_pp"],
            txt=f'{r["diff_pp"]:+.1f}', hl=(r["info_type"] == "derived" and b == "StepDelete")))
    fig_forest = dot_plot(
        forest_items, -20, 62, [-20, 0, 20, 40, 60], ref=0, ref_label="no difference",
        label_w=255, width=720, aria="Paired accuracy differences with 95% confidence intervals")

    # Table 3 + Figure 5: Run 1 vs Run 2
    t3 = table("Table 3. Changing only the anchor-removal rule (GSM8K, B = 160).",
               ["", "Run 1: lowest value first", "Run 2: oldest first"],
               [["Accuracy (%)", pct(ad1["acc"]), pct(ad["acc"])],
                ["Didn't finish (%)", pct(ad1["nonterm_rate"]), pct(ad["nonterm_rate"])],
                ["Looped (%)", pct(ad1["loop_rate"]), pct(ad["loop_rate"])],
                ["Mean output length (tokens)", f'{ad1["mean_gen_tokens"]:,.0f}', f'{ad["mean_gen_tokens"]:,.0f}']],
               num_cols={1, 2})
    fig_runs = dumbbell_plot(
        [
            dict(label="Accuracy (%)", a=ad1["acc"] * 100, b=ad["acc"] * 100, txt=f'{pct(ad1["acc"])} → {pct(ad["acc"])}'),
            dict(label="Didn't finish (%)", a=ad1["nonterm_rate"] * 100, b=ad["nonterm_rate"] * 100, txt=f'{pct(ad1["nonterm_rate"])} → {pct(ad["nonterm_rate"])}'),
            dict(label="Looped (%)", a=ad1["loop_rate"] * 100, b=ad["loop_rate"] * 100, txt=f'{pct(ad1["loop_rate"])} → {pct(ad["loop_rate"])}'),
        ],
        0, 70, [0, 20, 40, 60], "Run 1 (lowest value first)", "Run 2 (oldest first)",
        label_w=155, width=700, aria="Run 1 versus Run 2 AnchorDecay rates on GSM8K")

    # Table 4 + Figure 6: probe, Table 5: selector comparison
    probe = data["vnorm_probe"]
    t4 = table("Table 4. Which tokens get high value-norm scores.",
               ["Token type", "Share of all tokens (%)", "Share of top 5% by score (%)"],
               [[r["cls"].capitalize(), pct(r["share_all"]), pct(r["share_top5pct_A"])] for r in probe],
               num_cols={1, 2}, note="Measured on full-cache GSM8K traces from the training split.")
    fig_probe = dumbbell_plot(
        [dict(label=r["cls"].capitalize(), a=r["share_all"] * 100, b=r["share_top5pct_A"] * 100,
              txt=f'{pct(r["share_all"])} → {pct(r["share_top5pct_A"])}') for r in probe],
        0, 100, [0, 25, 50, 75, 100], "All trace tokens (%)", "Top 5% by value-norm (%)",
        label_w=120, width=700, aria="Share of all tokens versus top 5% value-norm tokens")
    h1_names = {"FullKV": "Full cache", "PromptRand_Native": "PromptRandom", "StepDelete_lowA": "StepDelete",
                "AD_lowA_attn": "AnchorDecay, attention anchors", "AD_oldest_vnorm": "AnchorDecay, value-norm (Run 2)",
                "AD_lowA_vnorm": "AnchorDecay, value-norm (Run 1)", "AD_lowA_rand": "AnchorDecay, random anchors",
                "AD_lowA_kmeans": "AnchorDecay, k-means anchors"}
    h1 = [r for r in data["phase5_partial_h1"] if r["subset"] == "matched_n73"]
    t5 = table("Table 5. Choosing anchors differently, on the 73 problems all variants share.",
               ["Variant", "Accuracy (%)", "Didn't finish (%)", "Looped (%)"],
               [[h1_names[r["variant"]], pct(r["acc"]), pct(r["nonterm_rate"]), pct(r["loop_rate"])] for r in h1],
               num_cols={1, 2, 3}, hl={i for i, r in enumerate(h1) if r["variant"] == "AD_lowA_attn"},
               note="These runs were started in Run 1 and not finished, so they cover 73 of the 200 problems and use "
                    "the Run 1 removal rule. Treat them as a pointer for future work, not a result.")

    rp = data["fixed_trace_replay"]
    t6 = table("Table 6. Replaying 30 full-cache traces under each policy.",
               ["Method", "Agrees with full-cache next token (%)", "Log-prob of the answer"],
               [[METHOD_NAMES[r["method"]], pct(r["argmax_agree"]), f'{r["answer_logp"]:.3f}'] for r in rp],
               num_cols={1, 2})

    # Example traces
    trace_html = []
    for tr in data["curated_traces"]:
        rows = []
        for m in tr["methods"]:
            rows.append([METHOD_NAMES.get(m["method"], m["method"]), f'{m["problem_acc"] * 100:.0f}',
                         E(str(m["pred"])), E(str(m["gold"])), f'{m["gen_tokens"]:,}', E(m["stop_reason"])])
        adm = next(m for m in tr["methods"] if m["method"] == "anchordecay")
        excerpt = adm["text_preview"] + ("\n\n[…]\n\n" + adm["text_tail"] if adm["text_tail"] else "")
        title = {"stated_once": "Stated-Once", "gsm8k": "GSM8K"}[tr["dataset"]]
        what = ("AnchorDecay gets it, StepDelete and R-KV do not" if "win" in tr["case_id"]
                else "AnchorDecay fails, PromptRandom succeeds")
        trace_html.append(
            f'<details><summary>{title}, <code>{E(tr["problem_id"])}</code> — {what}</summary>'
            + table("Example.", ["Method", "Correct across seeds (%)", "Answer (seed 0)", "Expected", "Tokens", "Stopped by"],
                    rows, num_cols={1, 4})
            + f'<p class="tnote">AnchorDecay output, seed 0:</p><pre>{E(excerpt)}</pre></details>')

    # Appendix tables
    all_rows = sorted(data["gsm8k_all"], key=lambda r: (r["B_gen"] or 9999, -r["acc"]))
    app_gsm = table("Table A1. Every GSM8K configuration in the logs.",
                    ["Configuration", "Budget", "Problems", "Runs", "Accuracy (%)", "95% interval",
                     "Didn't finish (%)", "Looped (%)", "Tokens", "Flush time (s)"],
                    [[GSM_LABELS.get(r["cell"], r["cell"]), r["B_gen"] or "—", r["n_problems"], f'{r["n_runs"]:,}',
                      pct(r["acc"]), f'{pct(r["acc_lo"])}–{pct(r["acc_hi"])}', pct(r["nonterm_rate"]),
                      pct(r["loop_rate"]), f'{r["mean_gen_tokens"]:,.0f}', f'{r["mean_flush_s"]:.2f}'] for r in all_rows],
                    num_cols=range(1, 10))
    pil = data["pilot_autotune"]
    app_pilot = table("Table A2. Training-split pilot (60 problems, B = 160), ranked by the selection score.",
                      ["Configuration", "Change from default", "Accuracy (%)", "Didn't finish (%)", "Looped (%)", "Score"],
                      [[METHOD_NAMES.get(r["method"], r["method"].replace("_", " ")),
                        "—" if r["variant_override"] == "(default)" else E(r["variant_override"].replace('"', "")),
                        pct(r["acc"]), pct(r["nonterm_rate"]), pct(r["loop_rate"]), f'{r["selection_score"]:.3f}']
                       for r in pil],
                      num_cols={2, 3, 4, 5}, hl={i for i, r in enumerate(pil) if r["cell"] == "anchordecay_B160_206a13a5"},
                      note="Score = accuracy − 0.25 × didn't-finish − 0.10 × looped. The highlighted row was frozen "
                           "for Run 2 before any test problems were run.")
    fkr = data["fullkv_references"]
    app_fk = table("Table A3. Full-cache reference runs, and the budgets derived from them.",
                   ["Dataset", "Problems", "Accuracy (%)", "Median tokens", "Peak KV (MB)", "Budgets tried"],
                   [[r["dataset"], r["n_problems"], pct(r["acc"]), f'{r["median_gen_tokens"]:,.0f}',
                     f'{r["mean_peak_kv_MB"]:.1f}', E(r["derived_budgets"])] for r in fkr],
                   num_cols={1, 2, 3, 4})
    fac_rows = sorted(data["stated_once_factorial"], key=lambda r: (r["info_type"], ["short", "medium", "long"].index(r["delay"]), r["method"]))
    app_fac = table("Table A4. Stated-Once by condition.",
                    ["Value", "Delay", "Method", "Accuracy (%)", "Didn't finish (%)", "Tokens"],
                    [[r["info_type"], r["delay"], METHOD_NAMES[r["method"]], pct(r["acc"]), pct(r["nonterm_rate"]),
                      f'{r["mean_gen_tokens"]:,.0f}'] for r in fac_rows],
                    num_cols={3, 4, 5})

    viva = "".join(f"<details><summary>{E(q)}</summary><p>{E(a)}</p></details>" for q, a in VIVA)

    return PAGE.format(
        css=CSS,
        n_records=f'{audit["total_records"]:,}', n_files=audit["files_verified"],
        fig_cache=cache_diagram(), fig_gsm=fig_gsm, fig_delay=delay_chart(fac),
        fig_forest=fig_forest, fig_runs=fig_runs, fig_probe=fig_probe,
        t1=t1, t2=t2, t3=t3, t4=t4, t5=t5, t6=t6,
        traces="".join(trace_html), app_gsm=app_gsm, app_pilot=app_pilot, app_fk=app_fk, app_fac=app_fac,
        viva=viva,
        ad=pct(ad["acc"]), pr=pct(g["prompt_random_native_B160_c3714378"]["acc"]),
        ad_der=pct(regime("anchordecay", "derived")), sd_der=pct(regime("step_delete", "derived")),
        pr_der=pct(regime("prompt_random_native", "derived")),
        ad_long=pct(fac[("anchordecay", "derived", "long")]), pr_long=pct(fac[("prompt_random_native", "derived", "long")]),
        ad_flush=f'{ad["mean_flush_s"]:.2f}', pr_flush=f'{g["prompt_random_native_B160_c3714378"]["mean_flush_s"]:.2f}',
    )


CSS = """
:root { color-scheme: light; --ink:#2b2b28; --muted:#6a675f; --rule:#d9d5cb; --bg:#fbfaf7; --accent:#1f4e79; --hl:#eef2f6; }
* { box-sizing: border-box; }
html { font-size: 100%; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font-family: "Charter", "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
  font-size: 1.0625rem; line-height: 1.6; }
.wrap { max-width: 72rem; margin: 0 auto; padding: 3rem 1.5rem 5rem; display: grid; gap: 3rem; }
@media (min-width: 70rem) { .wrap { grid-template-columns: 11rem minmax(0, 1fr); } }
nav.toc { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; font-size: 0.85rem; }
@media (min-width: 70rem) { nav.toc { position: sticky; top: 2rem; align-self: start; } }
nav.toc p { margin: 0 0 .5rem; color: var(--muted); }
nav.toc ol { margin: 0; padding-left: 1.1rem; line-height: 1.9; }
nav.toc a { color: var(--ink); text-decoration: none; }
nav.toc a:hover { color: var(--accent); text-decoration: underline; }
article { max-width: 46rem; }
header h1 { font-size: clamp(1.7rem, 1.3rem + 1.4vw, 2.3rem); line-height: 1.2; margin: 0 0 .75rem; font-weight: 600; text-wrap: balance; }
.authors { margin: 0; }
.affil, .links { margin: .2rem 0; color: var(--muted); font-size: .95rem; }
.links a { color: var(--accent); }
h2 { font-size: 1.3rem; font-weight: 600; margin: 3rem 0 .75rem; padding-top: .5rem; border-top: 1px solid var(--rule); text-wrap: balance; }
h3 { font-size: 1.05rem; font-weight: 600; margin: 1.75rem 0 .5rem; }
p, li { text-wrap: pretty; }
.abstract { font-size: 1rem; margin: 2rem 0; padding-left: 1rem; border-left: 2px solid var(--rule); }
.abstract b { font-weight: 600; }
a { color: var(--accent); }
code { font-family: ui-monospace, "Cascadia Mono", Consolas, monospace; font-size: .85em; }
figure { margin: 2rem 0; }
figure.wide { margin-right: -12rem; }
@media (max-width: 70rem) { figure.wide { margin-right: 0; } }
figcaption { font-size: .9rem; color: var(--muted); margin-top: .5rem; max-width: 46rem; }
figcaption b { color: var(--ink); font-weight: 600; }
svg.chart { width: 100%; height: auto; display: block; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
svg .tick { font-size: 11px; fill: #7a776f; }
svg .lab { font-size: 12.5px; }
svg .val { font-size: 12px; font-variant-numeric: tabular-nums; }
svg .ptitle { font-size: 13px; font-weight: 600; fill: var(--ink); }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; margin: 1.75rem 0 .4rem;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif; font-size: .875rem; font-variant-numeric: tabular-nums; }
caption { text-align: left; caption-side: top; padding-bottom: .5rem; font-size: .9rem; color: var(--ink); }
caption .tno { font-weight: 600; margin-right: .3rem; }
thead th { border-top: 1.5px solid var(--ink); border-bottom: 1px solid var(--ink); font-weight: 600; padding: .45rem .6rem; text-align: left; vertical-align: bottom; }
tbody td { padding: .35rem .6rem; border-bottom: 1px solid #ece9e1; }
tbody tr:last-child td { border-bottom: 1.5px solid var(--ink); }
th.n, td.n { text-align: right; }
tr.hl td { background: var(--hl); }
.tnote { font-size: .85rem; color: var(--muted); margin: .25rem 0 1.5rem; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
details { border-top: 1px solid var(--rule); padding: .6rem 0; }
details:last-of-type { border-bottom: 1px solid var(--rule); }
summary { cursor: pointer; }
summary:hover { color: var(--accent); }
details > p { margin: .5rem 0 .25rem; color: #45433e; }
pre { white-space: pre-wrap; font-size: .8rem; line-height: 1.5; background: #f2f0ea; padding: .9rem 1rem; max-height: 22rem; overflow: auto; border-radius: 3px; }
.eq { font-family: ui-monospace, "Cascadia Mono", Consolas, monospace; font-size: .9rem; margin: 1rem 0 1rem 1.5rem; }
footer { margin-top: 4rem; font-size: .85rem; color: var(--muted); }
"""

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AnchorDecay: keeping a few tokens from old reasoning steps</title>
<style>{css}</style>
</head>
<body>
<div class="wrap">
<nav class="toc" aria-label="Contents">
  <p>Contents</p>
  <ol>
    <li><a href="#problem">Problem</a></li>
    <li><a href="#method">Method</a></li>
    <li><a href="#setup">Setup</a></li>
    <li><a href="#results">Results</a></li>
    <li><a href="#runs">Two runs</a></li>
    <li><a href="#why">Why it loses on GSM8K</a></li>
    <li><a href="#examples">Examples</a></li>
    <li><a href="#limits">Limitations</a></li>
    <li><a href="#appendix">Appendix</a></li>
    <li><a href="#viva">Viva notes</a></li>
  </ol>
</nav>

<article>
<header>
  <h1>AnchorDecay: keeping a few tokens from old reasoning steps when the KV cache is full</h1>
  <p class="authors">Singh Vivek Sunilkumar, Swapnil Santosh Akhade, Mansi Harish Somani</p>
  <p class="affil">Guide: Mrs. Anita Shingade · Dept. of CSE (AI &amp; ML), MIT Academy of Engineering, Pune · November 2026</p>
  <p class="links"><a href="anchordecay_visualizer.html"><b>Live cache walkthrough</b></a> ·
    <a href="../docs/AnchorDecay_Final_Project_Report.docx">Report</a> ·
    <a href="../docs/MASTER_PROJECT_COMPENDIUM.md">Compendium</a> ·
    <a href="../notebooks/01_Run1_Colab_A100_Phase4_Partial.ipynb">Run 1 notebook</a> ·
    <a href="../notebooks/02_Run2_Compact_Drive_AutoTune.ipynb">Run 2 notebook</a> ·
    <a href="../kvevict/evictors.py">Code</a></p>
</header>

<p class="abstract">Reasoning models write long chains of thought, and the key–value cache grows with every token.
We test a cache policy, AnchorDecay, that keeps the prompt and the most recent tokens and, when the budget runs out,
shrinks older reasoning steps to three “anchor” tokens instead of deleting them. On GSM8K with a 160-token budget it
scores <b>{ad}%</b>, below a simple random policy that protects the prompt ({pr}%). On a synthetic recall task it does
better when the value to remember was <i>computed during reasoning</i>: <b>{ad_der}%</b> against {sd_der}% for deleting
whole steps. When the value is already in the prompt, it does worse. All figures come from {n_records} logged
generations of DeepSeek-R1-Distill-Qwen-1.5B.</p>

<h2 id="problem">1. Problem</h2>
<p>During generation a transformer stores a key and a value vector for every past token, in every layer, so it does not
have to recompute them. For the model we use this costs 2 × 28 layers × 2 KV heads × 128 dimensions × 2 bytes =
28 KiB per token. Our full-cache GSM8K runs have a median length of about 1,400 tokens and often hit the 4,096 limit,
which puts the cache at around 50 MB per sequence.</p>
<p>Capping the cache means throwing tokens away. Dropping individual tokens can cut a calculation in half; dropping a
whole reasoning step loses any number that step produced. We wanted to know whether keeping a handful of tokens from
an old step is a useful middle ground.</p>

<h2 id="method">2. Method</h2>
<figure class="wide">
{fig_cache}
<figcaption><b>Figure 1.</b> How the generated part of the cache is arranged. The prompt is never evicted, and the newest
tokens sit in a buffer. Finished reasoning steps are kept whole until the budget is reached; then the least useful
step is cut down to three tokens. If that is still not enough, the oldest anchors go first. Step through this process
token by token in the <a href="anchordecay_visualizer.html">real-time cache walkthrough</a>.</figcaption>
</figure>
<p>Reasoning steps are found with simple rules: a newline, a sentence end after at least 12 tokens, or a word such as
“Wait” or “Therefore” at the start of the next token. Steps longer than 48 tokens are split.</p>
<p>When the cache is full, each finished step gets a score from three signals: how much the recent queries attend to it,
how large its value vectors are, and how similar its keys are to a newer step (which counts against it):</p>
<p class="eq">U = attention + value size − redundancy</p>
<p>The lowest-scoring step is demoted. Inside it, we keep the three tokens with the largest value vectors, each
normalised by a per-layer, per-head median measured on training traces. The cap is checked before every new token is
added, so the budget is never exceeded, and kept tokens keep their original positions for the rotary encoding.</p>

<h2 id="setup">3. Setup</h2>
<p>We ran DeepSeek-R1-Distill-Qwen-1.5B in BF16 on Colab A100s with a custom batched decoding loop over Hugging Face’s
<code>DynamicCache</code>. Before any benchmark, the loop was checked against the library: same 64 tokens as
<code>generate()</code>, identical output after a cache rebuild that removes nothing, and log-probabilities within 6.1e-5
after compaction.</p>
<p><b>Data.</b> 200 GSM8K test problems, and 120 problems from Stated-Once, a task we generated: a value is either stated
in the prompt or computed in four steps, and then needed again after 1, 3 or 6 unrelated tasks.</p>
<p><b>Baselines.</b> PromptRandom keeps the prompt and recent tokens and evicts the rest at random (a separate mask per KV
head). StepDelete uses our step scores but deletes the chosen step instead of keeping anchors. R-KV scores tokens by
importance and redundancy; we report it with the prompt pinned, because without that it scores 8.5%.</p>

<h2 id="results">4. Results</h2>
<figure>
{fig_gsm}
<figcaption><b>Figure 2.</b> GSM8K accuracy at B = 160 for every method in the logs, with 95% intervals from resampling
problems. The dashed line is the uncompressed model. Run 1 and Run 2 configurations are both shown.</figcaption>
</figure>
<p>On GSM8K, AnchorDecay sits in the middle of the pack, about ten points behind per-head random eviction. The gap to
StepDelete is small and within noise.</p>
<div class="scroll">{t1}</div>
<p>Stated-Once tells a more specific story. Averaged over all 120 problems the methods are close, but the average mixes
two kinds of problem that behave in opposite ways.</p>
<figure class="wide">
{fig_delay}
<figcaption><b>Figure 3.</b> Stated-Once at B = 512. Left: the value to remember was computed during reasoning, so it only
exists in the generated cache. Right: the value is in the prompt, which every method keeps.</figcaption>
</figure>
<p>When the value was computed during reasoning, deleting steps loses it, and AnchorDecay’s anchors seem to keep enough of
it to matter: {ad_der}% against {sd_der}% for StepDelete and {pr_der}% for PromptRandom. The gap grows with delay; after
six distractor tasks it is {ad_long}% against {pr_long}%. When the value is in the prompt, anchors from old steps simply
take up space, and AnchorDecay falls behind.</p>
<figure>
{fig_forest}
<figcaption><b>Figure 4.</b> Paired differences (AnchorDecay minus baseline, in percentage points) with 95% intervals
from resampling problems. Intervals to the right of zero favour AnchorDecay; intervals crossing zero are within noise.</figcaption>
</figure>
<div class="scroll">{t2}</div>

<h2 id="runs">5. Two runs</h2>
<p>The original plan was four datasets, three budgets and eight methods, followed by ablations. That would have taken
weeks of GPU time. Run 1 completed all eight methods on GSM8K at B = 160 and part of B = 336 before we stopped it; at
B = 336 random eviction already matched the full cache (84.2%), so the smaller budget was where the methods differed.</p>
<p>Run 1 also showed that AnchorDecay often failed to finish. For Run 2 we picked the best of nine variants on the
training split, using a score fixed in advance, and froze it before touching the test set. The winner changed one
thing: when anchors must go, remove the oldest rather than the lowest-scoring.</p>
<figure>
{fig_runs}
<figcaption><b>Figure 5.</b> Effect of switching anchor removal from lowest-value-first (Run 1) to oldest-first (Run 2)
on the 200 held-out GSM8K problems at B = 160.</figcaption>
</figure>
<div class="scroll">{t3}</div>
<p>Apart from progress bars, the code was the same in both runs. Run 2 then ran the four main methods on GSM8K and
Stated-Once, reusing everything Run 1 had already saved.</p>

<h2 id="why">6. Why it loses on GSM8K</h2>
<p>Two things probably explain it. First, PromptRandom draws a different mask for each of the 56 layer–head pairs, so
almost every past token is still visible somewhere; AnchorDecay keeps the same positions in all of them. Second, value
size turns out to be a poor guide to what matters in arithmetic. It mostly picks words like “more”, “less” and
“than”, and rarely picks digits:</p>
<figure>
{fig_probe}
<figcaption><b>Figure 6.</b> Token-type share across full GSM8K traces versus the top 5% of positions ranked by
normalised value norm. Words take 93.5% of the top slots; digits drop from 18.2% to 3.7%.</figcaption>
</figure>
<div class="scroll">{t4}</div>
<p>Some unfinished runs from Run 1 point the same way: choosing anchors by attention did better than choosing them by
value size.</p>
<div class="scroll">{t5}</div>
<p>We also replayed 30 full-cache traces token by token under each policy, to see how often the compressed cache predicts
the same next token without sampling noise. The ordering matches the main results.</p>
<div class="scroll">{t6}</div>
<p>Finally, the policy is slow as written. Scoring and rebuilding the cache takes about {ad_flush} s per sequence on GSM8K,
against {pr_flush} s for random eviction. That is Python bookkeeping, not a property of the method, but it is real.</p>

<h2 id="examples">7. Examples</h2>
<p>Three problems taken straight from the logs, including one where AnchorDecay fails.</p>
{traces}

<h2 id="limits">8. Limitations</h2>
<ul>
  <li>One small model (1.5B). We do not know whether this holds for larger ones.</li>
  <li>Step boundaries come from surface rules and have not been checked against hand-labelled traces.</li>
  <li>Stated-Once is our own synthetic task, with 60 problems per condition.</li>
  <li>The anchor-selection comparison is partial (73 problems, Run 1 settings).</li>
  <li>PromptRandom ran with two eviction seeds per problem and the others with one; the paired analysis averages per
      problem first, but the asymmetry remains.</li>
  <li>R-KV, ThinKV and VaSE are our own re-implementations, not the authors’ code.</li>
  <li>MATH-500 and Passkey were only run with the full cache.</li>
</ul>

<h2 id="appendix">Appendix</h2>
<details><summary>All GSM8K configurations</summary><div class="scroll">{app_gsm}</div></details>
<details><summary>Training-split pilot used to choose the Run 2 setting</summary><div class="scroll">{app_pilot}</div></details>
<details><summary>Full-cache reference runs</summary><div class="scroll">{app_fk}</div></details>
<details><summary>Stated-Once broken down by condition</summary><div class="scroll">{app_fac}</div></details>
<details><summary>Reproducing these numbers</summary>
<p>Everything on this page is recomputed from the raw logs, on a CPU, in a few seconds:</p>
<pre>python scripts/compile_all_results.py   # checks {n_files} log files, writes tables and figures
python scripts/build_dashboard.py       # writes this page
python scripts/exam_demo.py --all       # unit tests and examples in the terminal</pre>
</details>

<h2 id="viva">Viva notes</h2>
{viva}

<footer>Built from {n_records} logged generations in {n_files} files. Numbers match the frozen summary tables from Run 2.</footer>
</article>
</div>
</body>
</html>
"""


def main() -> None:
    data = json.loads((OUT_DIR / "compiled_data.json").read_text(encoding="utf-8"))
    out = OUT_DIR / "exam_dashboard.html"
    out.write_text(build(data), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
