# Development

```bash
git clone https://github.com/cbull81/epiclaims.git
cd epiclaims
python -m venv .venv
.venv/bin/pip install -e ".[dev,docs]"
.venv/bin/python -m pytest
```

The test suite runs on synthetic data only; model tests are skipped if `statsmodels` is not
installed.

## Documentation

The site is built with [MkDocs Material](https://squidfunk.github.io/mkdocs-material/), and the
API reference is generated from numpy-style docstrings by
[mkdocstrings](https://mkdocstrings.github.io/).

```bash
.venv/bin/mkdocs serve           # live preview at http://127.0.0.1:8000
.venv/bin/mkdocs build --strict  # build to site/, failing on broken links
```

## Project layout

| Path | Contents |
|---|---|
| `src/epiclaims/` | Core engine: schema, matcher, episodes, comorbidities, complications, time series |
| `src/epiclaims/models/` | Forecasting (optional extra) |
| `src/epiclaims/adapters/` | Source-format adapters |
| `src/epiclaims/data/` | Bundled AHRQ Elixhauser mapping |
| `examples/` | Runnable scripts |
| `tests/` | pytest suite |
| `docs/` | This site |

## License

MIT. The AHRQ HCUP Elixhauser mapping is redistributed with attribution to AHRQ.
