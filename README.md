# NullCheck Showcase (`gh-pages`)

Live interactive showcase for **NullCheck (`eeg-nullcheck` v3.0.0)** — an open-source tool that checks finished EEG and BCI evaluations for leaked people, no-EEG floors, and shortcut tax.

- **Live site:** https://macvxace.github.io/eeg-nullcheck/
- **Source code & documentation (`main`):** https://github.com/MACVXACE/eeg-nullcheck
- **PyPI package:** https://pypi.org/project/eeg-nullcheck/ (`pip install eeg-nullcheck`)
- **Preprint (Zenodo):** https://doi.org/10.5281/zenodo.25504703

## What is on this branch

This branch serves the static GitHub Pages showcase site only; package source, tests, and the locked census live on `main`.

- `index.html`, `styles.css`, `app.js` — Interactive shortcut-tax inspector, real `v3.0.0` terminal replay, upstream receipts, and walkthrough video slot.
- `data/` — Census values exported from `results/census/census.json` at `v3.0.0`.
- `fonts/`, `favicon.svg` — Self-hosted typography (Source Serif 4, IBM Plex Mono) and site icon.
- `nullcheck_split_demo.py` — Standalone v3 API split-check demo script used in the walkthrough.

## Preview locally

    python3 -m http.server 8000

Then open `http://localhost:8000`. To embed the walkthrough video, set `window.NC_VIDEO_URL` near the top of `index.html` to a YouTube or Loom embed URL.
