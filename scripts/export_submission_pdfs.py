#!/usr/bin/env python3
"""Export clean, readable PDFs for the Google Classroom & Drive submission:
  1. AnchorDecay_Source_Code_Package.pdf  (all commented kvevict/*.py + core scripts/*.py)
  2. 01_Run1_Colab_A100_Phase4_Partial.pdf (executed Colab notebook 1)
  3. 02_Run2_Compact_Drive_AutoTune.pdf    (executed Colab notebook 2)
  4. EXECUTION_GUIDE.pdf                   (step-by-step execution instructions)
  5. DATASET_AND_LINKS.pdf                 (datasets, SHA-256 archive & links sheet)
  6. README.pdf                            (repository README export)

Uses pure Python HTML rendering + headless Microsoft Edge (--print-to-pdf).
"""
from __future__ import annotations

import html
import json
import re
import subprocess
from pathlib import Path

import fitz  # PyMuPDF for page count verification

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "submission" / "pdfs"
TMP_DIR = ROOT / "submission" / ".html_tmp"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
E = html.escape

BASE_CSS = """
@page { size: A4; margin: 14mm 13mm 15mm 13mm; }
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
  color: #1f2933;
  line-height: 1.48;
  font-size: 10pt;
  margin: 0;
}
h1 { font-size: 18pt; color: #16324f; border-bottom: 2px solid #16324f; padding-bottom: 6px; margin-top: 0; }
h2 { font-size: 13.5pt; color: #1f4e79; margin-top: 18px; border-bottom: 1px solid #d9e2ec; padding-bottom: 3px; }
h3 { font-size: 11pt; color: #243b53; margin-top: 13px; }
p, li { font-size: 9.8pt; }
code {
  font-family: "Cascadia Mono", Consolas, "Courier New", monospace;
  font-size: 8.6pt;
  background: #f0f4f8;
  padding: 1px 4px;
  border-radius: 3px;
}
pre {
  font-family: "Cascadia Mono", Consolas, "Courier New", monospace;
  font-size: 8pt;
  line-height: 1.38;
  background: #f8fafc;
  border: 1px solid #d9e2ec;
  border-radius: 4px;
  padding: 8px 10px;
  white-space: pre-wrap;
  word-break: break-word;
  overflow-wrap: anywhere;
}
table {
  border-collapse: collapse;
  width: 100%;
  margin: 10px 0 14px;
  font-size: 8.8pt;
}
th, td {
  border: 1px solid #cbd5e1;
  padding: 5px 7px;
  text-align: left;
  vertical-align: top;
}
th { background: #eef2f6; color: #16324f; font-weight: 600; }
blockquote {
  border-left: 3px solid #1f4e79;
  background: #f5f7fa;
  margin: 10px 0;
  padding: 6px 12px;
}
.cover {
  padding: 18px 20px;
  background: #f5f8fb;
  border: 1px solid #cbd5e1;
  border-left: 5px solid #1f4e79;
  border-radius: 4px;
  margin-bottom: 18px;
}
.file-sec { page-break-before: always; }
.file-hdr {
  background: #16324f;
  color: #ffffff;
  padding: 7px 12px;
  border-radius: 4px;
  font-family: "Cascadia Mono", Consolas, monospace;
  font-size: 10pt;
  font-weight: 600;
  margin-bottom: 6px;
}
.ln { color: #829ab1; user-select: none; display: inline-block; width: 34px; text-align: right; margin-right: 10px; }
.cm { color: #2f6f4f; }
.kw { color: #1d4ed8; font-weight: 600; }
.cell { margin: 10px 0 14px; page-break-inside: avoid; }
.cell-in {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-left: 3.5px solid #1f4e79;
  border-radius: 3px;
  padding: 7px 9px;
}
.cell-lbl {
  font-family: Consolas, monospace;
  font-size: 7.8pt;
  color: #486581;
  font-weight: 600;
  margin-bottom: 3px;
}
.cell-out {
  background: #fcfcfd;
  border: 1px solid #e2e8f0;
  border-left: 3.5px solid #64748b;
  border-radius: 3px;
  padding: 6px 9px;
  margin-top: 4px;
}
img { max-width: 100%; height: auto; display: block; margin: 8px auto; }
"""

PY_KW = set(
    "def class return if elif else for while try except finally with as import from "
    "assert raise yield lambda pass break continue in not and or is None True False".split()
)


def highlight_py(src: str) -> str:
    out_lines = []
    for idx, line in enumerate(src.splitlines(), start=1):
        ln_span = f'<span class="ln">{idx:4d}</span>'
        stripped = line.lstrip()
        if stripped.startswith("#"):
            out_lines.append(f'{ln_span}<span class="cm">{E(line)}</span>')
            continue
        # Split inline comment cleanly if present (simple heuristic)
        code_part, comment_part = line, ""
        if "  #" in line:
            pos = line.index("  #")
            code_part, comment_part = line[:pos], line[pos:]
        esc = E(code_part)
        esc = re.sub(
            r"\b(" + "|".join(PY_KW) + r")\b",
            r'<span class="kw">\1</span>',
            esc,
        )
        if comment_part:
            esc += f'<span class="cm">{E(comment_part)}</span>'
        out_lines.append(ln_span + esc)
    return "\n".join(out_lines)


def md_to_html(md_text: str, base_dir: Path) -> str:
    """Lightweight Markdown-to-HTML converter supporting headings, tables, code blocks, lists, images & links."""
    lines = md_text.splitlines()
    out = []
    in_code = False
    code_buf = []
    in_table = False
    table_rows = []
    in_ul = False

    def inline_fmt(s: str) -> str:
        # Images ![alt](path)
        def repl_img(m):
            alt, src = m.group(1), m.group(2)
            p = (base_dir / src).resolve()
            uri = p.as_uri() if p.exists() else src
            return f'<img src="{E(uri)}" alt="{E(alt)}">'

        s = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", repl_img, s)
        parts = re.split(r"(`[^`]+`)", s)
        res = []
        for pt in parts:
            if pt.startswith("`") and pt.endswith("`") and len(pt) >= 2:
                res.append(f"<code>{E(pt[1:-1])}</code>")
            else:
                t = E(pt)
                t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
                t = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", t)
                t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)
                res.append(t)
        return "".join(res)

    def flush_table():
        nonlocal in_table, table_rows
        if not in_table:
            return
        in_table = False
        if not table_rows:
            return
        out.append("<table><thead><tr>")
        for cell in table_rows[0]:
            out.append(f"<th>{inline_fmt(cell.strip())}</th>")
        out.append("</tr></thead><tbody>")
        for row in table_rows[1:]:
            if all(set(c.strip()) <= set("-: ") for c in row):
                continue
            out.append("<tr>")
            for cell in row:
                out.append(f"<td>{inline_fmt(cell.strip())}</td>")
            out.append("</tr>")
        out.append("</tbody></table>")
        table_rows = []

    def close_ul():
        nonlocal in_ul
        if in_ul:
            out.append("</ul>")
            in_ul = False

    for line in lines:
        if line.strip().startswith("```"):
            flush_table()
            close_ul()
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                out.append(f"<pre>{E(chr(10).join(code_buf))}</pre>")
            continue
        if in_code:
            code_buf.append(line)
            continue

        if "|" in line and line.strip().startswith("|") and line.strip().endswith("|"):
            close_ul()
            in_table = True
            cells = line.strip()[1:-1].split("|")
            table_rows.append(cells)
            continue
        else:
            flush_table()

        s = line.strip()
        if not s:
            close_ul()
            continue
        if s == "---":
            close_ul()
            out.append('<hr style="border:none;border-top:1px solid #cbd5e1;margin:14px 0;">')
        elif s.startswith("### "):
            close_ul()
            out.append(f"<h3>{inline_fmt(s[4:])}</h3>")
        elif s.startswith("## "):
            close_ul()
            out.append(f"<h2>{inline_fmt(s[3:])}</h2>")
        elif s.startswith("# "):
            close_ul()
            out.append(f"<h1>{inline_fmt(s[2:])}</h1>")
        elif s.startswith("> "):
            close_ul()
            out.append(f"<blockquote>{inline_fmt(s[2:])}</blockquote>")
        elif s.startswith(("* ", "- ")) or re.match(r"^\d+\.\s+", s):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            item = re.sub(r"^(\* |- |\d+\.\s+)", "", s)
            out.append(f"<li>{inline_fmt(item)}</li>")
        else:
            close_ul()
            out.append(f"<p>{inline_fmt(s)}</p>")

    flush_table()
    close_ul()
    return "\n".join(out)


def html_to_pdf(html_str: str, name: str, pdf_path: Path) -> int:
    html_file = TMP_DIR / f"{name}.html"
    html_file.write_text(html_str, encoding="utf-8")
    prof = ROOT / "submission" / ".edge_pdf_profile"
    subprocess.run(
        [
            EDGE,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={prof}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_file.resolve().as_uri(),
        ],
        check=True,
        timeout=180,
        capture_output=True,
    )
    doc = fitz.open(pdf_path)
    pages = doc.page_count
    doc.close()
    print(f"  [PDF] {pdf_path.name:44s} -> {pages:3d} pages ({pdf_path.stat().st_size / 1024:6.1f} KiB)")
    return pages


def build_source_code_pdf() -> None:
    py_files = sorted((ROOT / "kvevict").glob("*.py")) + [
        ROOT / "scripts" / "exam_demo.py",
        ROOT / "scripts" / "compile_all_results.py",
        ROOT / "scripts" / "build_dashboard.py",
        ROOT / "scripts" / "build_visualizer.py",
    ]
    toc_rows = []
    sections = []
    for idx, p in enumerate(py_files, start=1):
        rel = p.relative_to(ROOT).as_posix()
        src = p.read_text(encoding="utf-8")
        n_lines = len(src.splitlines())
        toc_rows.append(f"<tr><td>{idx}</td><td><code>{E(rel)}</code></td><td>{n_lines} lines</td></tr>")
        cls = "file-sec" if idx > 1 else ""
        sections.append(
            f'<div class="{cls}"><div class="file-hdr">{idx:02d}. {E(rel)} ({n_lines} lines)</div>'
            f"<pre>{highlight_py(src)}</pre></div>"
        )
    doc_html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{BASE_CSS}</style></head><body>
    <div class="cover">
      <h1>AnchorDecay — Commented Python Source Code Package</h1>
      <p><b>MIT Academy of Engineering, Pune — Dept. of CSE (AI &amp; ML)</b><br>
      <b>Team:</b> Singh Vivek Sunilkumar · Swapnil Santosh Akhade · Mansi Harish Somani &nbsp;|&nbsp;
      <b>Guide:</b> Mrs. Anita Shingade</p>
      <p>Complete commented source code for the 12-module <code>kvevict</code> KV-cache eviction engine and
      the offline verification, compilation, dashboard, and real-time visualizer scripts.</p>
    </div>
    <h2>Contents ({len(py_files)} Python Modules)</h2>
    <table><thead><tr><th>#</th><th>Module Path</th><th>Size</th></tr></thead>
    <tbody>{''.join(toc_rows)}</tbody></table>
    {''.join(sections)}
    </body></html>"""
    html_to_pdf(doc_html, "source_code_package", OUT_DIR / "AnchorDecay_Source_Code_Package.pdf")


def build_notebook_pdf(nb_path: Path, out_name: str) -> None:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells_html = []
    for idx, cell in enumerate(nb.get("cells", []), start=1):
        ctype = cell.get("cell_type", "code")
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        if ctype == "markdown":
            cells_html.append(f'<div class="cell">{md_to_html(src, ROOT)}</div>')
            continue
        exec_cnt = cell.get("execution_count")
        lbl = f"In [{exec_cnt if exec_cnt is not None else idx}]:"
        block = [f'<div class="cell"><div class="cell-in"><div class="cell-lbl">{lbl}</div><pre>{highlight_py(src)}</pre></div>']
        for out in cell.get("outputs", []):
            otype = out.get("output_type", "")
            if otype == "stream":
                txt = "".join(out.get("text", []))
                if len(txt) > 4000:
                    txt = txt[:3900] + "\n... [output truncated for PDF readability] ..."
                if txt.strip():
                    block.append(f'<div class="cell-out"><pre>{E(txt)}</pre></div>')
            elif otype in ("execute_result", "display_data"):
                data = out.get("data", {})
                if "image/png" in data:
                    b64 = data["image/png"]
                    if isinstance(b64, list):
                        b64 = "".join(b64)
                    b64 = b64.strip()
                    block.append(f'<div class="cell-out"><img src="data:image/png;base64,{b64}"></div>')
                elif "text/plain" in data:
                    txt = "".join(data["text/plain"])
                    if len(txt) > 3000:
                        txt = txt[:2900] + "\n..."
                    block.append(f'<div class="cell-out"><pre>{E(txt)}</pre></div>')
        block.append("</div>")
        cells_html.append("".join(block))

    doc_html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{BASE_CSS}</style></head><body>
    <div class="cover">
      <h1>Executed Colab Notebook: {E(nb_path.name)}</h1>
      <p><b>AnchorDecay — Progressive KV-Cache Eviction for Reasoning Models</b><br>
      MIT Academy of Engineering, Pune · Team: Singh Vivek Sunilkumar, Swapnil Santosh Akhade, Mansi Harish Somani</p>
    </div>
    {''.join(cells_html)}
    </body></html>"""
    html_to_pdf(doc_html, nb_path.stem, OUT_DIR / out_name)


def build_markdown_pdf(md_path: Path, out_name: str) -> None:
    md_text = md_path.read_text(encoding="utf-8")
    doc_html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>{BASE_CSS}</style></head><body>
    {md_to_html(md_text, md_path.parent)}
    </body></html>"""
    html_to_pdf(doc_html, md_path.stem, OUT_DIR / out_name)


def main() -> None:
    print("Exporting submission PDFs...")
    build_source_code_pdf()
    build_notebook_pdf(ROOT / "notebooks" / "01_Run1_Colab_A100_Phase4_Partial.ipynb", "01_Run1_Colab_A100_Phase4_Partial.pdf")
    build_notebook_pdf(ROOT / "notebooks" / "02_Run2_Compact_Drive_AutoTune.ipynb", "02_Run2_Compact_Drive_AutoTune.pdf")
    build_markdown_pdf(ROOT / "EXECUTION_GUIDE.md", "EXECUTION_GUIDE.pdf")
    build_markdown_pdf(ROOT / "DATASET_AND_LINKS.md", "DATASET_AND_LINKS.pdf")
    build_markdown_pdf(ROOT / "README.md", "README.pdf")


if __name__ == "__main__":
    main()
