#!/usr/bin/env python3
"""Assembles the organized Moodle submission folder and ZIP archive:
    submission/Group_27_AnchorDecay/
    submission/Group_27_AnchorDecay.zip

Pass `--full-archive` to also copy the 166 MB raw JSONL archive into `04_Datasets_and_Links/kv-eviction`.
"""
from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUB = ROOT / "submission"
BUNDLE = SUB / "Group_27_AnchorDecay"
ZIP_PATH = SUB / "Group_27_AnchorDecay.zip"

GITHUB_URL = "https://github.com/SwapnilAkhade824/AnchorDecay"
PAGES_URL = "https://swapnilakhade824.github.io/AnchorDecay/"
DASHBOARD_URL = f"{PAGES_URL}outputs/exam_dashboard.html"
VISUALIZER_URL = f"{PAGES_URL}outputs/anchordecay_visualizer.html"
SLIDES_URL = "https://docs.google.com/presentation/d/1uw7CUiwIcr9n1AVGeneH2oew15K6tKInkqtQFPcnW7o/edit"


def copy_clean_py_dir(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )


def main() -> None:
    full_archive = "--full-archive" in sys.argv
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    BUNDLE.mkdir(parents=True, exist_ok=True)

    # Top-level team & links summary
    (BUNDLE / "SUBMISSION_LINKS_AND_TEAM.txt").write_text(
        "=====================================================================\n"
        "MIT Academy of Engineering, Pune — Department of CSE (AI & ML)\n"
        "Generative AI Course — Final Research Paper & Project Submission\n"
        "=====================================================================\n\n"
        "Group Number        : 27\n"
        "Project Short Name  : AnchorDecay\n"
        "Research Paper Title: Is Reasoning-Step Structure Worth Its Cost in\n"
        "                      KV-Cache Eviction for Small Reasoning Models?\n"
        "Project Guide       : Mrs. Anita Shingade\n\n"
        "Group Members (Name | PRN / Roll No. | Email):\n"
        "  1. Singh Vivek Sunilkumar | 202401110015 | 202401110015@mitaoe.ac.in\n"
        "  2. Swapnil Santosh Akhade | 202401110002 | 202401110002@mitaoe.ac.in\n"
        "  3. Mansi Harish Somani    | 202401110005 | 202401110005@mitaoe.ac.in\n\n"
        "Key Links:\n"
        f"  - Public GitHub Repository : {GITHUB_URL}\n"
        f"  - Live Deployment Portal   : {PAGES_URL}\n"
        f"  - Live Results Dashboard   : {DASHBOARD_URL}\n"
        f"  - Live Cache Visualizer    : {VISUALIZER_URL}\n"
        f"  - Google Slides Deck       : {SLIDES_URL}\n"
        "  - GSM8K Dataset            : https://huggingface.co/datasets/openai/gsm8k\n"
        "  - MATH-500 Dataset         : https://huggingface.co/datasets/HuggingFaceH4/MATH-500\n"
        "  - Base Model               : https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B\n",
        encoding="utf-8",
    )

    # 01_Research_Paper
    d1 = BUNDLE / "01_Research_Paper"
    d1.mkdir(parents=True, exist_ok=True)
    paper_pdf = ROOT / "paper" / "main.pdf"
    if paper_pdf.exists():
        shutil.copy2(paper_pdf, d1 / "Group_27_AnchorDecay_Research_Paper.pdf")

    # 02_Presentation_Slides
    d2 = BUNDLE / "02_Presentation_Slides"
    d2.mkdir(parents=True, exist_ok=True)
    for fn in ("KV-Cache-Eviction-Presentation.pdf", "KV-Cache-Eviction-Presentation.pptx"):
        src = ROOT / "presentation" / fn
        if src.exists():
            shutil.copy2(src, d2 / fn)
    (d2 / "Google_Slides_Link.txt").write_text(
        f"AnchorDecay — Google Slides Presentation\n{SLIDES_URL}\n\n"
        "Local PDF and PPTX copies of the final 18-slide research paper presentation\n"
        "(KV-Cache-Eviction-Presentation.pdf / .pptx) are included in this folder.\n",
        encoding="utf-8",
    )

    # 03_Source_Code
    d3 = BUNDLE / "03_Source_Code"
    d3_pdfs = d3 / "PDFs"
    d3_pdfs.mkdir(parents=True, exist_ok=True)
    copy_clean_py_dir(ROOT / "kvevict", d3 / "kvevict")
    copy_clean_py_dir(ROOT / "scripts", d3 / "scripts")
    copy_clean_py_dir(ROOT / "notebooks", d3 / "notebooks")
    shutil.copy2(ROOT / "requirements.txt", d3 / "requirements.txt")
    for fn in (
        "AnchorDecay_Source_Code_Package.pdf",
        "01_Run1_Colab_A100_Phase4_Partial.pdf",
        "02_Run2_Compact_Drive_AutoTune.pdf",
    ):
        src = SUB / "pdfs" / fn
        if src.exists():
            shutil.copy2(src, d3_pdfs / fn)

    # 04_Datasets_and_Links
    d4 = BUNDLE / "04_Datasets_and_Links"
    (d4 / "tables").mkdir(parents=True, exist_ok=True)
    (d4 / "artifacts_metadata").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "DATASET_AND_LINKS.md", d4 / "DATASET_AND_LINKS.md")
    if (SUB / "pdfs" / "DATASET_AND_LINKS.pdf").exists():
        shutil.copy2(SUB / "pdfs" / "DATASET_AND_LINKS.pdf", d4 / "DATASET_AND_LINKS.pdf")
    for p in sorted((ROOT / "outputs" / "tables").glob("*.csv")):
        shutil.copy2(p, d4 / "tables" / p.name)
    for p in sorted((ROOT / "data" / "kv-eviction" / "artifacts").iterdir()):
        if p.is_file() and p.suffix.lower() in (".csv", ".json", ".png"):
            shutil.copy2(p, d4 / "artifacts_metadata" / p.name)
    if full_archive:
        shutil.copytree(ROOT / "data" / "kv-eviction", d4 / "kv-eviction")

    # 05_Results_Screenshots_and_Charts
    d5 = BUNDLE / "05_Results_Screenshots_and_Charts"
    (d5 / "figures").mkdir(parents=True, exist_ok=True)
    (d5 / "screenshots").mkdir(parents=True, exist_ok=True)
    for p in sorted((ROOT / "outputs" / "figures").glob("*.png")):
        shutil.copy2(p, d5 / "figures" / p.name)
    for p in sorted((SUB / "screenshots").glob("*.png")):
        shutil.copy2(p, d5 / "screenshots" / p.name)
    shutil.copy2(ROOT / "outputs" / "exam_dashboard.html", d5 / "exam_dashboard.html")
    shutil.copy2(ROOT / "outputs" / "anchordecay_visualizer.html", d5 / "anchordecay_visualizer.html")

    # 06_Execution_and_Documentation
    d6 = BUNDLE / "06_Execution_and_Documentation"
    d6.mkdir(parents=True, exist_ok=True)
    for src in (
        ROOT / "README.md",
        SUB / "pdfs" / "README.pdf",
        ROOT / "EXECUTION_GUIDE.md",
        SUB / "pdfs" / "EXECUTION_GUIDE.pdf",
        ROOT / "docs" / "PRACTICAL_EXAM_PLAYBOOK.md",
        ROOT / "docs" / "MASTER_PROJECT_COMPENDIUM.md",
    ):
        if src.exists():
            shutil.copy2(src, d6 / src.name)

    files = [p for p in BUNDLE.rglob("*") if p.is_file()]
    total_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
    print(f"Staged {len(files)} files ({total_mb:.2f} MiB) in {BUNDLE}")

    # Create verified ZIP archive
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in sorted(files):
            arcname = p.relative_to(SUB).as_posix()
            zf.write(p, arcname)
    zip_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"Created {ZIP_PATH} ({zip_mb:.2f} MiB)")


if __name__ == "__main__":
    main()
