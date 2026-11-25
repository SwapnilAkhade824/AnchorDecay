"""Capture result screenshots for the exam submission.

* Terminal screenshots: runs scripts/exam_demo.py and renders its real stdout into PNG images
  with a dark terminal style (Consolas).
* Page screenshots: headless Microsoft Edge renders the two offline HTML pages.
Outputs go to submission/screenshots/.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "submission" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def run_demo(flags):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "scripts/exam_demo.py", *flags], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", env=env, check=True)
    return r.stdout


def render_terminal(text: str, title: str, path: Path, max_lines: int = 70):
    font = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 17)
    bold = ImageFont.truetype(r"C:\Windows\Fonts\consolab.ttf", 17)
    lines = text.rstrip("\n").splitlines()[:max_lines]
    cmd = f"PS D:\\GenAI\\Project> {title}"
    lh, pad, bar = 23, 22, 38
    width = max(1100, int(max(font.getlength(l) for l in lines + [cmd])) + 2 * pad)
    height = bar + pad + lh * (len(lines) + 2) + pad
    img = Image.new("RGB", (width, height), "#0c0c0c")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, width, bar], fill="#1f1f1f")
    for i, c in enumerate(("#ff5f56", "#ffbd2e", "#27c93f")):
        d.ellipse([14 + i * 22, 13, 26 + i * 22, 25], fill=c)
    d.text((90, 10), "Windows PowerShell — AnchorDecay zero-GPU demo", font=font, fill="#bbbbbb")
    y = bar + pad
    d.text((pad, y), cmd, font=bold, fill="#f9f1a5")
    y += lh * 2
    for l in lines:
        col = "#cccccc"
        if "[PASS]" in l:
            col = "#16c60c"
        elif l.startswith("=") or l.strip().startswith(("1.", "2.", "3.", "4.")) and l.isupper():
            col = "#3b78ff"
        elif "YES" in l:
            col = "#61d6d6"
        d.text((pad, y), l, font=font, fill=col)
        y += lh
    img.save(path)
    print("wrote", path.name, img.size)


def edge_shot(html: Path, out: Path, w: int, h: int, frag: str = ""):
    url = html.resolve().as_uri() + frag
    prof = ROOT / "submission" / ".edge_profile"
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                    f"--user-data-dir={prof}", f"--window-size={w},{h}",
                    "--virtual-time-budget=4000", f"--screenshot={out}", url],
                   check=True, timeout=120, capture_output=True)
    print("wrote", out.name, Image.open(out).size)


def main():
    pages_only = "--pages" in sys.argv
    if not pages_only:
        render_terminal(run_demo(["--check", "--segment"]), "python scripts/exam_demo.py --check --segment",
                        OUT / "01_terminal_unit_tests_and_audit.png")
        summary = run_demo(["--summary"])
        render_terminal(summary, "python scripts/exam_demo.py --summary",
                        OUT / "02_terminal_evaluation_metrics.png", max_lines=60)
        render_terminal(run_demo(["--trace"]), "python scripts/exam_demo.py --trace",
                        OUT / "03_terminal_real_trace_comparison.png", max_lines=60)
    outputs = ROOT / "outputs"
    edge_shot(outputs / "exam_dashboard.html", OUT / "04_dashboard_overview.png", 1440, 2200)
    edge_shot(outputs / "anchordecay_visualizer.html", OUT / "05_visualizer_anchordecay_oldest.png",
              1500, 1500, "#example=simple&policy=anchordecay_oldest&frame=78")
    edge_shot(outputs / "anchordecay_visualizer.html", OUT / "06_visualizer_stepdelete.png",
              1500, 1500, "#example=simple&policy=step_delete&frame=78")
    edge_shot(outputs / "anchordecay_visualizer.html", OUT / "07_visualizer_gsm8k_real_trace.png",
              1500, 1500, "#example=gsm8k&policy=anchordecay_oldest&frame=200")


if __name__ == "__main__":
    main()
