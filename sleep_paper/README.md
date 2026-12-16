# Sleep-derived consolidation operators for neural networks

Read the [draft PDF](PAPER_DRAFT.pdf) or the [Markdown copy](PAPER_DRAFT.md). The [evidence ledger](EVIDENCE_LEDGER.md) distinguishes the new computations from earlier measurements and links the source revisions.

Run `python3 -I -B build.py` in this directory with pdfLaTeX, BibTeX, qpdf, Poppler and Python 3. The build uses Latin Modern, AMS mathematics, geometry, booktabs, tabularx, microtype, xcolor, xurl and hyperref. It uses a lossless ASCII hexadecimal encoding for the PDF streams and checks the text and links against the original. It isolates auxiliary files, checks the final log and references, and measures the words on every A4 page. The single text block is 163 mm wide with 23.5 mm side margins. The title and subtitle each occupy two centred lines.

The archived PDF was built with TeX Live 2026. Three clean builds produced identical bytes. Different font and package versions can change pagination. Use `sha256sum -c SHA256SUMS` to check the archived files before rebuilding. Regenerate the reading copy after editing the TeX.
