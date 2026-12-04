# Presentation charts

Speaker-tagged PNGs for the ~8 minute final-project talk. Filenames start with who they help (`kai_`, `jason_`, `rankin_`, `chelsea_`).

## Regenerate

From the repo root (`faster-binomial-trees/`):

```bash
python3 scripts/presentation/make_presentation_charts.py
```

Inputs live in [`chart_data.json`](chart_data.json). Edit the JSON (or the plotting script) and re-run to refresh every PNG.

Requires `matplotlib` and `numpy` (already in `requirements.txt`).
