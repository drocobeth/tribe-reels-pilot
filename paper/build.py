# /// script
# requires-python = ">=3.11"
# dependencies = ["markdown", "pymupdf"]
# ///
"""paper.md -> paper.html -> paper.pdf, printed by the installed Chrome (no pandoc or LaTeX needed).
Also writes one PNG per page in build/ for checking the layout.
  uv run study/paper/build.py
ponytail: browser-printed PDF; for a LaTeX source (arXiv's preferred form) install pandoc and convert paper.md."""
import re
import subprocess
import tempfile
from pathlib import Path

import markdown
import pymupdf

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"; BUILD.mkdir(exist_ok=True)
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """
@page { size: letter; margin: 1in 1in 1in 1in; @bottom-center { content: counter(page); font: 9pt "Times New Roman", serif; } }
html { font: 10.5pt/1.38 "Times New Roman", Times, serif; color: #111; }  /* a TrueType face: Chrome embeds it as real text (the variable STIX Two came out as Type 3 outlines) */
body { margin: 0; hyphens: auto; }
p, li { text-align: justify; margin: 0 0 0.6em; orphans: 3; widows: 3; }
h1 { font-size: 17pt; line-height: 1.2; text-align: center; margin: 0 0 0.7em; hyphens: none; }
h1 + p, h1 + p + p { text-align: center; }
h1 + p + p { font-size: 9pt; color: #444; margin-bottom: 1.6em; hyphens: none; }
h2 { font-size: 12.5pt; margin: 1.5em 0 0.5em; break-after: avoid; }
h3 { font-size: 10.5pt; margin: 1.2em 0 0.4em; break-after: avoid; }
h2#abstract { font-size: 10.5pt; text-align: center; margin-top: 0; }
h2#abstract + p { margin: 0 0.45in 1.2em; font-size: 9.5pt; }
ul, ol { margin: 0 0 0.7em; padding-left: 1.5em; }
code { font: 8.8pt Menlo, monospace; }
img { display: block; max-width: 100%; margin: 0.9em auto 0.4em; }
p:has(img) { break-after: avoid; }
p:has(img) + p, p:has(+ table) { font-size: 9pt; text-align: left; hyphens: none; }
p:has(img) + p { margin-bottom: 1.2em; }
p:has(+ table) { margin: 1.1em 0 0.35em; break-after: avoid; }
table { border-collapse: collapse; width: 100%; font-size: 8pt; line-height: 1.25; margin: 0 0 1.2em; border-top: 0.8pt solid #111; border-bottom: 0.8pt solid #111; font-variant-numeric: tabular-nums; }
thead { display: table-header-group; }
th { border-bottom: 0.5pt solid #111; text-align: left; vertical-align: bottom; font-weight: 600; }
th, td { padding: 2.5pt 5pt 2.5pt 0; vertical-align: top; hyphens: none; }
table, tr { break-inside: avoid; }
h2#references + ol { font-size: 9pt; }
h2#references + ol li { text-align: left; hyphens: none; }
"""

md = (HERE / "paper.md").read_text()
md = re.sub(r"(?<![\w.])-(?=\d)", "−", md)  # a true minus sign before numbers; hyphens inside ranges, DOIs and names stay
body = markdown.markdown(md, extensions=["tables", "sane_lists", "toc", "smarty"])
title = re.search(r"<h1[^>]*>(.+?)</h1>", body).group(1)
html = f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>'
(HERE / "paper.html").write_text(html)
assert html.count("<img") == 4 and html.count("<table>") == 5, "expected 4 figures and 5 tables"

with tempfile.TemporaryDirectory() as profile:  # a throwaway profile: the user's own Chrome is not touched
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={profile}",
                    f"--print-to-pdf={HERE / 'paper.pdf'}", (HERE / "paper.html").as_uri()], check=True, capture_output=True, timeout=120)
doc = pymupdf.open(HERE / "paper.pdf")
for i, page in enumerate(doc, 1):
    page.get_pixmap(dpi=80).save(BUILD / f"page-{i:02d}.png")
fonts = sorted({f"{f[3] or '?'} ({f[2]})" for page in doc for f in page.get_fonts()})
print(f"saved paper.pdf | {len(doc)} pages | fonts: {fonts}")
