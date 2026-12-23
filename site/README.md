# The Quant site

GitHub Pages serves `docs/` on `main`.

| Page | Source |
| --- | --- |
| `docs/index.html`, `docs/status/index.html` | Edited by hand |
| `docs/hub.html`, `docs/data.json` | Built by `build_hub.py` from the records, `hub_template.html` and `summaries.json` |
| `docs/paper/index.html` | Edited by hand, dated 24 November 2026 |
| `docs/archive/results-2026-11-24.html` | Built by `build_results.py` from `results.html` |
| `docs/assets/lattice.svg` | Built by `figures/make_lattice.py` |
| `docs/assets/og-quant.png` | Rendered from `og/og-quant.html` |

`docs/assets/tokens.css` and `family.css` are shared with the other Moissanite Labs sites. Put changes for this site in `docs/assets/site.css`.

The status page and the counts on the home page are snapshots with a date on them. Update the date with the numbers.

## Results report

`results.html` is the source for the archived GitHub Pages report and the PDF. Edit the report there, keeping the evidence status and commit-pinned links with each result. The earlier codebook study and its PDF remain in `docs/`.

Build both editions with Python 3 and a recent Chrome or Chromium:

```sh
python3 site/build_results.py
# If the browser has a different executable name:
python3 site/build_results.py --chrome chromium
```

Commit `docs/archive/results-2026-11-24.html` and `docs/siliquant-results.pdf` together. The builder leaves the working paper, `docs/paper/index.html`, unchanged. Open the archived HTML or serve `docs/` locally with `python3 -m http.server --directory docs`. The PDF uses the same report body with a print layout; browser versions and fonts can change the rendering. The existing GitHub Pages source is `main:/docs`.

## Research hub

`docs/hub.html` is a generated research hub: the main measured results, the Gemma 3 matched-KL savings table (PR #57), and indexes of `experiments/` and `studies/`, rendered from `site/hub_template.html`. `docs/data.json` carries the same data as JSON. The hub page loads nothing from outside: no CDN scripts, no embedded JSON.

```sh
python3 site/build_hub.py             # write docs/data.json and docs/hub.html
python3 site/build_hub.py --check     # verify both are current, write nothing
python3 -I -B site/test_build_hub.py  # builder tests (stdlib unittest, no network)
```

The builder reads only files in this repo and never uses the network. It also cross-checks the `#gemma-impact` table in `docs/paper/index.html` against the parsed impact reports. A PR that changes experiment records, the Gemma impact tables, the studies list, or that table in `docs/paper/index.html` must regenerate the hub with `python3 site/build_hub.py`; `--check` (run in CI by `.github/workflows/site-hub-check.yml`) fails until it does.

### Adding a study

Every folder under `studies/` with a `README.md`, a `STUDY.md` or a `*_REPORT.md` is listed. Add an entry to `site/summaries.json` with its date, topic, outcome, a plain title and one or two sentences on the result. Without an entry the study is still listed, by its own title, under "Not yet summarised". Record a result that failed in the same way as one that held.
