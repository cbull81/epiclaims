# Getting started

## Install

```bash
pip install epiclaims               # core: pandas, matplotlib
pip install 'epiclaims[models]'     # + forecasting (numpy, statsmodels)
```

`epiclaims` requires Python 3.10 or later. It is a library for notebooks and scripts; there is
no command-line interface.

To work from a clone of the repository:

```bash
git clone https://github.com/cbull81/epiclaims.git
cd epiclaims
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

## Quickstart on synthetic data

The built-in generator creates a fake, Medicare-like cohort, so everything below runs with no
data access.

```python
import epiclaims as ec

data = ec.synthetic.generate_synthetic_data(n_beneficiaries=5000, seed=0)   # FAKE data

# 1. Claims -> cases (one row per episode of disease)
cases = ec.build_episodes(data.claims, ec.diseases.COVID19)

# 2. Comorbidities: AHRQ Elixhauser, because no CCW table is supplied
cases = ec.add_comorbidities(cases, data.claims)

# 3. Complications: a code-based one, plus inpatient escalation and 30-day mortality
cases = ec.add_complications(
    cases, data.claims,
    definitions={"resp_failure": ec.ComplicationDefinition(
        "resp_failure", ec.CodeMatcher(["J96"]), followup_days=30)},
    outcomes=data.outcomes,
)

# 4. Counts over time, stratified however you like
ts = ec.case_time_series(cases, freq="week", by=["zip", "comorb_elix_hf", "compl_death"])

# 5. Plots
ec.plot_time_series(ec.case_time_series(cases, freq="month", by="state"))
ec.plot_prevalence(cases, prefix="comorb_elix_")

# 6. Only before sharing outside your DUA
public = ec.apply_cell_suppression(ts, threshold=11)
```

Each case row records its anchor date, anchor claim, number of claims, geography, and one
column per comorbidity (`comorb_*`) and complication (`compl_*`).

## Forecasting

```python
from epiclaims import models as em

series = em.to_series(ec.case_time_series(cases, freq="week"))
fit = em.fit_arima(series)              # ARIMA errors + Fourier seasonality, AIC-selected
fit.forecast(8)                         # median and 90% interval
ec.plot_forecast(series, fit.forecast(8), fitted=fit.fitted())
```

See [Forecasting models](guide/modeling.md) for ARIMAX regressors and backtesting.

## Example scripts

| Script | What it shows |
|---|---|
| `examples/demo.ipynb` | Notebook walkthrough of every feature, with outputs (the demo video follows it) |
| `examples/quickstart.py` | The full pipeline on the built-in synthetic cohort |
| `examples/modeling.py` | ARIMA forecasts and a seasonal-naive comparison for flu and COVID-19 |
| `examples/cms_synthetic_puf.py` | End to end on the public CMS synthetic claims files (downloads ~52 MB) |

Next: [Concepts](concepts.md).
