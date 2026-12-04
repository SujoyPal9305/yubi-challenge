# Architecture document — source pack

Everything needed to read, rebuild, or re-use the CallGuard architecture document.

```
docs/
├── README.md                     this file
├── ARCHITECTURE.md               the document source (single source of truth)
├── CallGuard_Architecture.pdf    the built document — 27 pages, 9 figures
├── build_pdf.py                  Markdown + figures → PDF
├── pdf.css                       print stylesheet (A4)
└── figures/
    ├── *.mmd                     Mermaid source, one per figure
    ├── *.svg                     vector, used by the PDF and by GitHub
    ├── *.png                     raster at 3× — for slides, Word, email
    ├── figures.json              slug → title index
    ├── mermaid.json              default render config
    ├── mermaid-tight.json        compact spacing (figure 2)
    └── mermaid-seq.json          sequence-diagram config (figure 4)
```

`ARCHITECTURE.md` is the only file edited by hand. The figures and the PDF are
both generated from it, so the diagrams in the PDF can never drift from the
diagrams in the repository.

## The figures

| # | File | Shows |
|---|---|---|
| 1 | `fig-01-system-context` | Where CallGuard sits relative to the voice platform |
| 2 | `fig-02-cascade` | The three-tier cascade |
| 3 | `fig-03-component-view` | Modules and the direction of dependency |
| 4 | `fig-04-runtime-sequence` | One call, start to verdict |
| 5 | `fig-05-data-model` | Record types and their relationships |
| 6 | `fig-06-verdict-state` | How the status is decided |
| 7 | `fig-07-deployment-view` | Indicative production deployment |
| 8 | `fig-08-injection-defence` | Prompt-injection defence path |
| 9 | `fig-09-delivery-phases` | Build sequence |

SVG for anything that will be zoomed or printed; PNG at 3× for slide decks and
documents that will not take vector input.

## Rebuilding

```bash
pip install markdown pypdf playwright
python -m playwright install chromium
npm install -g @mermaid-js/mermaid-cli     # provides mmdc

python3 docs/build_pdf.py                  # figures + PDF
python3 docs/build_pdf.py --no-figures     # PDF only, reuse existing figures
```

These are **documentation** dependencies and are deliberately kept out of
`requirements.txt` and `requirements-dev.txt`. CallGuard itself needs only
PyYAML; nothing in the build of this document is needed to run or test the
system.

## How the build works

1. Each ```` ```mermaid ```` block in `ARCHITECTURE.md` is rendered to SVG and PNG.
2. Each block is replaced by a numbered `<figure>`, sized in millimetres from the
   SVG's own `viewBox` so it fits the A4 text block exactly — figures are never
   cropped and never overflow.
3. The Markdown becomes HTML; the title block becomes the cover page.
4. Chromium renders it to A4 via Playwright.
5. **The PDF is read back** with `pypdf` to find the page each heading actually
   landed on, those numbers are written into the contents, and it is rendered
   again. Contents page numbers are measured, not estimated.
6. The result is verified: every contents entry numbered, numbers ascending,
   every figure caption present, no blank pages. A failed check exits non-zero.

Ligature folding in step 5 is not cosmetic — the body face sets `fi`/`fl` as
single glyphs, so heading text extracted from the PDF will not match the
Markdown without it.

## Re-using the figures elsewhere

The SVGs carry no external font references and render standalone. The PNGs are
3× (roughly 300 dpi at the size used in the PDF). To change a diagram, edit the
corresponding block in `ARCHITECTURE.md` and re-run the build — not the `.mmd`
file, which is regenerated and will be overwritten.
