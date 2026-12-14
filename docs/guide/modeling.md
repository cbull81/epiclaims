# Forecasting models

```bash
pip install 'epiclaims[models]'   # adds numpy and statsmodels
```

`epiclaims.models` fits forecasting models to the weekly (or daily or monthly) count series
and compares them out of sample. The models are purely statistical, so they apply to any
disease regardless of how it spreads.

```python
from epiclaims import models as em

series = em.to_series(ec.case_time_series(cases), where={"state": "23"})  # one stratum

baseline = em.seasonal_naive(series)    # "same week last year" benchmark
arima = em.fit_arima(series)            # ARIMA errors + Fourier seasonality, AIC-selected
arima.forecast(8)                       # median, lower, upper per future period
arima.fitted(); arima.candidates        # in-sample fit; every model AIC compared
ec.plot_forecast(series, arima.forecast(8), fitted=arima.fitted())
```

`to_series` turns a `case_time_series` table into a single date-indexed series. Use `where=` to
pick one stratum, or `aggregate=True` to sum over strata.

![ARIMA forecasts for synthetic influenza and COVID-19](../assets/modeling.png)

## ARIMA with Fourier seasonality

`fit_arima` uses dynamic harmonic regression:

- `K` Fourier sine/cosine pairs at the annual frequency, with ARIMA(p, d, q) errors, fit on
  the `log1p` scale.
- Seasonal ARIMA with a 52-week period is slow and unstable with only a few seasons of data,
  and the true period (52.18 weeks) isn't a whole number. Fourier terms handle both.
- The differencing order `d` comes from a KPSS test on the deseasonalized series. Then `p`,
  `q` and `K` are chosen by AIC.
- `K = 0` (no seasonality) is always a candidate, so diseases without a seasonal pattern are
  not forced into one.
- Forecasts are back-transformed **medians**, with prediction intervals.

Fix the orders to skip the search: `em.fit_arima(series, order=(1, 0, 0), K=2)`.

## ARIMAX: holidays, day of week, testing volume

Pass `exog=` (a DataFrame indexed by `period_start`) to add regressors alongside the Fourier
terms. Annual seasonality is already handled by `K`, and the builders cover the rest:

```python
import numpy as np
import pandas as pd

H = em.holiday_regressors(series, steps_ahead=8)              # Thanksgiving, Christmas, New Year's
tests = em.bin_regressor(daily_test_counts, series, "tests")   # any dated quantity, binned like the series
X = pd.concat([H, np.log1p(tests)], axis=1)

fit = em.fit_arima(series, exog=X)
fit.exog_effects()     # coef, CI, p-value, and % change in cases per unit of each regressor
fit.forecast(8)        # uses the future rows of X; pass exog= to override
```

| Builder | Use | Notes |
|---|---|---|
| `holiday_regressors` | Weeks or days with fewer visits | Weekly and daily series only; at monthly resolution a holiday duplicates the month's seasonality. `HOLIDAYS` lists the available ones. |
| `day_of_week_regressors` | Weekday/weekend reporting cycle | Daily series only; Monday is the reference. |
| `bin_regressor` | Testing volume or any other dated covariate | `how="sum"` for volumes, `"mean"` for rates. |

- On the `log1p` scale, a coefficient is approximately a log rate ratio. `pct_change` is
  `100·(e^coef − 1)`. Log-transform volume regressors (as above) so that their coefficient is
  an elasticity.
- Constant or collinear regressors over the fit window raise an error, as do missing rows.

!!! warning "Forecasting needs future values of every regressor"
    Holidays and day of week are known in advance. Testing volume is not: using observed
    future volume in a backtest is perfect foresight and flatters the model. Forecast testing
    volume separately, or use lagged volume.

In a simulation with a 40% holiday-week dip and a testing elasticity of 0.5, `exog_effects()`
recovered both within their 95% confidence intervals (this is part of the test suite).

## Out-of-sample evaluation

```python
results, summary = em.compare_models(
    series,
    {"naive": em.seasonal_naive, "ARIMA": em.fit_arima},
    horizon=4, initial=len(series) - 52, step=2,
)
```

`backtest` and `compare_models` run rolling-origin evaluation. At each origin, every model is
refit on data up to that week only, then scored on the next `horizon` weeks:

- MAE and RMSE of the median forecast;
- interval coverage and width;
- the Gneiting–Raftery interval score, a proper scoring rule.

All models are scored on identical origins. For an honest comparison, choose model orders
inside the forecaster (as `em.fit_arima` does by default), not once on the full series. To fix
settings, wrap the fit in a lambda:

```python
{"ARIMA(1,0,0) K=2": lambda train: em.fit_arima(train, order=(1, 0, 0), K=2)}
```
