#!/usr/bin/env python3
"""Build the CallGuard Architecture Description PDF from ARCHITECTURE.md.

Pipeline
--------
1. Re-render every ```mermaid block in ARCHITECTURE.md to docs/figures/*.svg|png
   (skipped with --no-figures if the figures are already current).
2. Replace each mermaid block with a numbered <figure>, sized from its viewBox
   so it always fits the A4 text block without being cropped.
3. Convert the remaining Markdown to HTML, lift the front matter onto a cover.
4. Render to PDF with Chromium via Playwright.
5. Re-read the PDF with pypdf to find which page each heading actually landed
   on, write those numbers into the table of contents, and render a second time.

   The second pass is why the contents page is trustworthy: page numbers are
   measured from pass 1's output, not estimated from element offsets.

6. Verify the result: every TOC entry numbered, numbers non-decreasing, every
   figure present, no page blank.

Usage:  python3 docs/build_pdf.py [--no-figures]
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
FIGS = DOCS / "figures"
SRC = ROOT / "ARCHITECTURE.md"
OUT = DOCS / "CallGuard_Architecture.pdf"

# A4 text block, must agree with pdf.css @page
PAGE_W_MM, MARGIN_X_MM = 210.0, 15.0
CONTENT_W_MM = PAGE_W_MM - 2 * MARGIN_X_MM          # 180 mm
FIG_MAX_H_MM = 243.0                                 # figure alone on a page

FIGURES = [
    ("fig-01-system-context",    "System context. CallGuard consumes transcripts produced by the voice platform; the platform itself is out of scope."),
    ("fig-02-cascade",           "The three-tier cascade. Cost rises and certainty falls down the stack; each tier receives only what the tier above could not settle."),
    ("fig-03-component-view",    "Component view. Detection depends on core; nothing depends on evaluation, so the audit logic never references the code that grades it."),
    ("fig-04-runtime-sequence",  "Runtime view: the path of a single call, from transcript to verdict."),
    ("fig-05-data-model",        "Data model. All five record types are frozen, slotted dataclasses with a total ordering."),
    ("fig-06-verdict-state",     "Verdict decision logic. The CRITICAL transition does not consult confidence (invariant I4)."),
    ("fig-07-deployment-view",   "Deployment view. Indicative only — infrastructure is out of scope for this implementation."),
    ("fig-08-injection-defence", "Prompt-injection defence. Every failure path terminates in the human queue, never in PASS."),
    ("fig-09-delivery-phases",   "Delivery phases. Measurement lands at phase 3, before detection is complete."),
]

MERMAID_CFG = {
    "fig-02-cascade": "mermaid-tight.json",
    "fig-04-runtime-sequence": "mermaid-seq.json",
}
DEFAULT_CFG = "mermaid.json"


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #

def extract_mermaid(md: str) -> list[str]:
    return re.findall(r"```mermaid\n(.*?)```", md, re.S)


def render_figures(blocks: list[str]) -> None:
    if shutil.which("mmdc") is None:
        print("  mmdc not found — keeping existing figures", file=sys.stderr)
        return
    FIGS.mkdir(parents=True, exist_ok=True)
    for (slug, _), body in zip(FIGURES, blocks):
        mmd = FIGS / f"{slug}.mmd"
        mmd.write_text(body)
        cfg = FIGS / MERMAID_CFG.get(slug, DEFAULT_CFG)
        for ext, extra in ((".svg", []), (".png", ["-s", "3"])):
            subprocess.run(
                ["mmdc", "-i", str(mmd), "-o", str(FIGS / f"{slug}{ext}"),
                 "-c", str(cfg), "-b", "white", "-q", *extra],
                check=True, capture_output=True,
            )
        print(f"  rendered {slug}")


def svg_box(slug: str) -> tuple[float, float]:
    head = (FIGS / f"{slug}.svg").read_text()[:800]
    m = re.search(r'viewBox="[-\d.]+ [-\d.]+ ([\d.]+) ([\d.]+)"', head)
    if not m:
        raise SystemExit(f"{slug}.svg has no viewBox — cannot size it safely")
    return float(m.group(1)), float(m.group(2))


def figure_html(index: int, slug: str, caption: str) -> str:
    """Size the figure in mm so it can never overflow the text block."""
    w_px, h_px = svg_box(slug)
    ratio = w_px / h_px
    width_mm = min(CONTENT_W_MM, FIG_MAX_H_MM * ratio)
    return (
        f'<figure id="fig{index}">'
        f'<img src="figures/{slug}.svg" style="width:{width_mm:.1f}mm">'
        f'<figcaption><span class="fig-no">Figure {index}</span> &nbsp;·&nbsp; '
        f'{html.escape(caption)}</figcaption></figure>'
    )


# --------------------------------------------------------------------------- #
# markdown
# --------------------------------------------------------------------------- #

def split_front_matter(md: str) -> tuple[str, str, list[tuple[str, str]], str]:
    """Return (title, subtitle, meta rows, body-from-first-h2)."""
    title = re.search(r"^# (.+)$", md, re.M).group(1).strip()
    head, body = md.split("\n## ", 1)
    sub = re.search(r"^\*\*(.+?)\*\*$", head, re.M)
    subtitle = sub.group(1).strip() if sub else ""
    meta = [
        (k.strip().strip("*").strip(), v.strip())
        for k, v in re.findall(r"^\|\s*\*\*(.+?)\*\*\s*\|\s*(.+?)\s*\|$", head, re.M)
    ]
    return title, subtitle, meta, "## " + body


def to_html(body_md: str) -> str:
    md = markdown.Markdown(extensions=["tables", "fenced_code", "sane_lists", "attr_list"])
    out = md.convert(body_md)
    # tables with many rows may span pages; rows still never split
    out = re.sub(
        r"<table>((?:(?!</table>).)*?)</table>",
        lambda m: (f'<table class="long">{m.group(1)}</table>'
                   if m.group(1).count("<tr>") > 9 else m.group(0)),
        out, flags=re.S,
    )
    return out


HEADING_RE = re.compile(r'<h([23])[^>]*>(.*?)</h\1>', re.S)


def strip_tags(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def collect_headings(body_html: str) -> list[tuple[int, str, str]]:
    """(level, anchor id, plain text) for every h2/h3, injecting ids."""
    items: list[tuple[int, str, str]] = []

    def repl(m: re.Match) -> str:
        lvl, inner = int(m.group(1)), m.group(2)
        text = strip_tags(inner)
        anchor = f"sec{len(items)}"
        items.append((lvl, anchor, text))
        return f'<h{lvl} id="{anchor}">{inner}</h{lvl}>'

    return items, HEADING_RE.sub(repl, body_html)


def toc_html(items: list[tuple[int, str, str]], pages: dict[str, int] | None) -> str:
    rows = []
    for lvl, anchor, text in items:
        page = "" if pages is None else str(pages.get(anchor, ""))
        rows.append(
            f'<li class="lvl-{lvl}"><span class="t-label">{html.escape(text)}</span>'
            f'<span class="t-dots"></span><span class="t-page">{page}</span></li>'
        )
    return ('<section class="toc"><h2>Contents</h2><ol>'
            + "".join(rows) + "</ol></section>")


def cover_html(title: str, subtitle: str, meta: list[tuple[str, str]]) -> str:
    main, _, tail = title.partition(" — ")
    rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{strip_tags(v)}</td></tr>" for k, v in meta
    )
    return f"""<section class="cover">
  <div class="cover-top">
    <p class="cover-eyebrow">Architecture Description</p>
    <h1>{html.escape(main)}</h1>
    <p class="cover-sub">{html.escape(tail or 'Architecture Description Document')}</p>
    <p class="cover-problem">{html.escape(subtitle)}</p>
  </div>
  <div>
    <table class="cover-meta">{rows}</table>
    <p class="cover-foot">Yubi Engineering Campus Challenge &nbsp;·&nbsp;
       Implementation: <code>src/callguard/</code> &nbsp;·&nbsp;
       Reproduce: <code>make test &amp;&amp; make run</code></p>
  </div>
</section>"""


def document(title: str, cover: str, toc: str, body: str) -> str:
    css = (DOCS / "pdf.css").read_text()
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>{css}</style></head>
<body>{cover}{toc}<main>{body}</main></body></html>"""


# --------------------------------------------------------------------------- #
# render + measure
# --------------------------------------------------------------------------- #

FOOTER = """<div style="width:100%;font-family:Carlito,sans-serif;font-size:7.4pt;
 color:#7a7a7a;padding:0 15mm;display:flex;justify-content:space-between;">
 <span>CallGuard · Architecture Description</span>
 <span class="pageNumber"></span></div>"""

BLANK_HEADER = '<div style="display:none"></div>'


def render(html_text: str, out: Path) -> None:
    from playwright.sync_api import sync_playwright

    tmp = DOCS / "_render.html"
    tmp.write_text(html_text)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(tmp.resolve().as_uri(), wait_until="networkidle")
        page.emulate_media(media="print")
        page.pdf(
            path=str(out), format="A4", print_background=True,
            display_header_footer=True,
            header_template=BLANK_HEADER, footer_template=FOOTER,
            margin={"top": "16mm", "bottom": "17mm", "left": "15mm", "right": "15mm"},
        )
        browser.close()
    tmp.unlink(missing_ok=True)


# The body face sets Latin ligatures, which extract as single code points.
# Fold them back so heading text matches what the Markdown said.
LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl",
             "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}


def canonical(s: str) -> str:
    for lig, plain in LIGATURES.items():
        s = s.replace(lig, plain)
    return re.sub(r"\s+", " ", s).strip()


def measure_pages(pdf: Path, items: list[tuple[int, str, str]],
                  skip_pages: int) -> dict[str, int]:
    """Find the printed page of each heading, searching past the contents."""
    reader = PdfReader(str(pdf))
    norm = [canonical(p.extract_text() or "") for p in reader.pages]
    found, cursor = {}, skip_pages
    for _, anchor, title in items:
        needle = canonical(title)
        for i in range(cursor, len(norm)):
            if needle and needle in norm[i]:
                found[anchor] = i + 1
                cursor = i
                break
    return found


def verify(pdf: Path, items, pages: dict[str, int]) -> list[str]:
    problems = []
    reader = PdfReader(str(pdf))
    n = len(reader.pages)

    missing = [t for _, a, t in items if a not in pages]
    if missing:
        problems.append(f"{len(missing)} contents entries without a page number: "
                        + "; ".join(missing[:4]))

    seq = [pages[a] for _, a, _ in items if a in pages]
    if seq != sorted(seq):
        problems.append("contents page numbers are not in ascending order")

    for i, page in enumerate(reader.pages, 1):
        body = (page.extract_text() or "").strip()
        if len(body) < 24 and i > 1:
            problems.append(f"page {i} looks blank")

    for idx in range(1, len(FIGURES) + 1):
        if not any(f"Figure {idx}" in canonical(p.extract_text() or "") for p in reader.pages):
            problems.append(f"Figure {idx} caption missing from the PDF")

    print(f"  {n} pages, {len(items)} contents entries, {len(FIGURES)} figures")
    return problems


# --------------------------------------------------------------------------- #

def main() -> int:
    md = SRC.read_text()
    blocks = extract_mermaid(md)
    if len(blocks) != len(FIGURES):
        raise SystemExit(f"{len(blocks)} mermaid blocks but {len(FIGURES)} captions")

    if "--no-figures" not in sys.argv:
        print("Rendering figures…")
        render_figures(blocks)

    print("Building HTML…")
    # replace mermaid blocks in document order, one per pass
    body_md = md
    for i, (slug, cap) in enumerate(FIGURES, 1):
        body_md = re.sub(r"```mermaid\n.*?```", figure_html(i, slug, cap),
                         body_md, count=1, flags=re.S)

    title, subtitle, meta, body_src = split_front_matter(body_md)
    items, body_html = collect_headings(to_html(body_src))
    cover = cover_html(title, subtitle, meta)

    print("Pass 1 — layout…")
    render(document(title, cover, toc_html(items, None), body_html), OUT)

    toc_pages = len(PdfReader(str(OUT)).pages) and 2
    pages = measure_pages(OUT, items, skip_pages=toc_pages)

    print("Pass 2 — contents with measured page numbers…")
    render(document(title, cover, toc_html(items, pages), body_html), OUT)
    pages = measure_pages(OUT, items, skip_pages=toc_pages)
    render(document(title, cover, toc_html(items, pages), body_html), OUT)

    print("Verifying…")
    problems = verify(OUT, items, pages)
    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print("  -", p)
        return 1
    print(f"\nOK  {OUT.relative_to(ROOT)}  ({OUT.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
