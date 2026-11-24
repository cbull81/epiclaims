"""Model fitting for surveillance time series (optional extra).

Install with ``pip install epiclaims[models]`` (adds numpy, scipy and
statsmodels). The core package does not depend on these.

* :func:`fit_arima` – baseline forecaster: ARIMA errors plus Fourier seasonal
  terms, with orders chosen by AIC.
* :func:`seasonal_naive` – a "same week last year" benchmark every model should beat.
* :func:`fit_sir` – a mechanistic SIR transmission model fit by maximum
  likelihood to one epidemic wave, with negative-binomial observation noise
  and an ascertainment fraction.
* :func:`backtest` / :func:`compare_models` – rolling-origin out-of-sample
  evaluation (MAE, RMSE, interval coverage, interval score).

All models take a regular count series, as returned by :func:`to_series` from
:func:`epiclaims.case_time_series` output. Fit them on raw counts, never on
suppressed output.
"""

from __future__ import annotations

try:  # fail early with an install hint rather than deep inside a fit
    import scipy  # noqa: F401
    import statsmodels  # noqa: F401
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "epiclaims.models needs the optional model dependencies: pip install 'epiclaims[models]'"
    ) from exc

from ._series import season_window, to_series
from .baseline import ArimaFit, SeasonalNaiveFit, fit_arima, seasonal_naive
from .evaluation import backtest, compare_models, summarize_backtest
from .sir import SIRFit, fit_sir, simulate_sir

__all__ = [
    "ArimaFit",
    "SIRFit",
    "SeasonalNaiveFit",
    "backtest",
    "compare_models",
    "fit_arima",
    "fit_sir",
    "season_window",
    "seasonal_naive",
    "simulate_sir",
    "summarize_backtest",
    "to_series",
]
