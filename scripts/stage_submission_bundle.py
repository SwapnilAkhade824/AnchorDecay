#!/usr/bin/env python3
"""Assembles the organized Google Classroom & Google Drive deliverable folder:
    submission/Group_XX_AnchorDecay/

Rename `Group_XX_AnchorDecay` to your official Group Sr. No. (e.g. `Group_07_AnchorDecay`)
before uploading to Google Drive and Google Classroom.
Pass `--full-archive` to also copy the 166 MB raw JSONL archive into `03_Datasets_and_Logs/kv-eviction`.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUB = ROOT / "submission"
BUNDLE = SUB / "Group_XX_AnchorDecay"

SLIDES_URL = "https://docs.google.com/presentation/d/1rrWLcyuQ0Hx42okOlmeL982DYKz5f33jyT8ZDzdtD_M/edit"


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

    # 01_Presentation
    d1 = BUNDLE / "01_Presentation"
    d1.mkdir(parents=True, exist_ok=True)
    for fn in ("AnchorDecay_Presentation.pdf", "AnchorDecay_Presentation.pptx"):
        src = SUB / "presentation" / fn
        if src.exists():
            shutil.copy2(src, d1 / fn)
    (d1 / "Google_Slides_Link.txt").write_text(
        f"AnchorDecay — Google Slides Presentation\n{SLIDES_URL}\n\n"
        "Note: Before submitting, click Share in Google Slides -> 'Anyone with the link: Viewer'.\n",
        encoding="utf-8",
    )

    # 02_Source_Code
    d2 = BUNDLE / "02_Source_Code"
    d2_pdfs = d2 / "PDFs"
    d2_pdfs.mkdir(parents=True, exist_ok=True)
    copy_clean_py_dir(ROOT / "kvevict", d2 / "kvevict")
    copy_clean_py_dir(ROOT / "scripts", d2 / "scripts")
    copy_clean_py_dir(ROOT / "notebooks", d2 / "notebooks")
    shutil.copy2(ROOT / "requirements.txt", d2 / "requirements.txt")
    for fn in (
        "AnchorDecay_Source_Code_Package.pdf",
        "01_Run1_Colab_A100_Phase4_Partial.pdf",
        "02_Run2_Compact_Drive_AutoTune.pdf",
    ):
        src = SUB / "pdfs" / fn
        if src.exists():
            shutil.copy2(src, d2_pdfs / fn)

    # 03_Datasets_and_Logs
    d3 = BUNDLE / "03_Datasets_and_Logs"
    (d3 / "tables").mkdir(parents=True, exist_ok=True)
    (d3 / "artifacts_metadata").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "DATASET_AND_LINKS.md", d3 / "DATASET_AND_LINKS.md")
    if (SUB / "pdfs" / "DATASET_AND_LINKS.pdf").exists():
        shutil.copy2(SUB / "pdfs" / "DATASET_AND_LINKS.pdf", d3 / "DATASET_AND_LINKS.pdf")
    for p in sorted((ROOT / "outputs" / "tables").glob("*.csv")):
        shutil.copy2(p, d3 / "tables" / p.name)
    for p in sorted((ROOT / "data" / "kv-eviction" / "artifacts").iterdir()):
        if p.is_file() and p.suffix.lower() in (".csv", ".json", ".png"):
            shutil.copy2(p, d3 / "artifacts_metadata" / p.name)
    if full_archive:
        shutil.copytree(ROOT / "data" / "kv-eviction", d3 / "kv-eviction")

    # 04_Result_Screenshots_and_Charts
    d4 = BUNDLE / "04_Result_Screenshots_and_Charts"
    (d4 / "figures").mkdir(parents=True, exist_ok=True)
    (d4 / "screenshots").mkdir(parents=True, exist_ok=True)
    for p in sorted((ROOT / "outputs" / "figures").glob("*.png")):
        shutil.copy2(p, d4 / "figures" / p.name)
    for p in sorted((SUB / "screenshots").glob("*.png")):
        shutil.copy2(p, d4 / "screenshots" / p.name)
    shutil.copy2(ROOT / "outputs" / "exam_dashboard.html", d4 / "exam_dashboard.html")
    shutil.copy2(ROOT / "outputs" / "anchordecay_visualizer.html", d4 / "anchordecay_visualizer.html")

    # 05_Documentation_and_Execution
    d5 = BUNDLE / "05_Documentation_and_Execution"
    d5.mkdir(parents=True, exist_ok=True)
    for src in (
        ROOT / "README.md",
        SUB / "pdfs" / "README.pdf",
        ROOT / "EXECUTION_GUIDE.md",
        SUB / "pdfs" / "EXECUTION_GUIDE.pdf",
        ROOT / "docs" / "PRACTICAL_EXAM_PLAYBOOK.md",
        ROOT / "docs" / "MASTER_PROJECT_COMPENDIUM.md",
        ROOT / "docs" / "AnchorDecay_Final_Project_Report.docx",
        ROOT / "docs" / "AnchorDecay_Complete_Concept_to_Demo_Guide.docx",
    ):
        if src.exists():
            shutil.copy2(src, d5 / src.name)

    files = [p for p in BUNDLE.rglob("*") if p.is_file()]
    total_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
    print(f"Staged {len(files)} files ({total_mb:.2f} MiB) in {BUNDLE}")


if __name__ == "__main__":
    main()
