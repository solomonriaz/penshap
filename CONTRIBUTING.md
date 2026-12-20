# Contributing to PenSHAP

Small, reproducible changes are welcome. A useful bug report includes the expected outcome, the actual outcome and the smallest sketch that triggers it. Use a gallery name or a drawing you are comfortable sharing.

## Local checks

Start in the repository root with Python 3.11+ and Node.js 20+.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test,train,browser]"
ruff check penshap tests scripts
ruff format --check penshap tests scripts
python -m pytest -q
node --test tests/*.test.mjs
python -m playwright install --only-shell chromium
python -m scripts.check_site
```

The checks run without downloading the training set. For a lighter install, omit `train` to skip the PyTorch tests and `browser` to skip Playwright. The cross-runtime checks still use Node. An installed Google Chrome works with `python -m scripts.check_site --channel chrome`.

Use `python -m http.server 8000 --directory docs` to preview UI edits. Format browser files with Prettier 3. The Playwright script accepts `--url` for a deployment or `--preview results/preview.png` to refresh the screenshot.

## Changes worth testing

- **Geometry.** Keep [Python](penshap/features.py) and [JavaScript](docs/network.mjs) feature extraction in sync. Include a case with a dot, a repeated point or a pencil lifted halfway along a line.
- **Attribution.** Compare against exhaustive subsets on a small drawing. Keep the full frame and denominator fixed for every mask.
- **User interface.** Try drawing and hiding a stroke at desktop and phone widths. Check keyboard controls and one drawing with a long stroke list.
- **Models.** Record training, selection and evaluation decisions separately. Use the validation split for model changes. Include a new held-out comparison if a failure on the published test set motivated your change.

Please keep raw data, virtual environments, browser traces and local checkpoints out of commits. See [METHOD.md](METHOD.md) for the full experiment protocol and [NOTICE.md](NOTICE.md) for attribution.
