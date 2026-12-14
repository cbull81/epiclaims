"""Model fitting for surveillance time series (optional extra).

Install with ``pip install epiclaims[models]`` (adds numpy and statsmodels).
The core package does not depend on these.

The models are purely statistical (time-series) models, so they apply to any
disease regardless of how it spreads: respiratory, sexual, foodborne or other.

* :func:`fit_arima` – ARIMA errors plus Fourier seasonal terms, orders chosen
  by AIC, with optional outside predictors (ARIMAX, ``exog=``).
* :mod:`~epiclaims.models.regressors` – builders for those predictors:
  holiday weeks, day of week (daily series), and binned quantities such as
  testing volume.
* :func:`seasonal_naive` – a "same week last year" benchmark every model should beat.
* :func:`backtest` / :func:`compare_models` – rolling-origin out-of-sample
  evaluation (MAE, RMSE, interval coverage, interval score).

All models take a regular count series, as returned by :func:`to_series` from
:func:`epiclaims.case_time_series` output. Fit them on raw counts, never on
suppressed output.
"""

from __future__ import annotations

try:  # fail early with an install hint rather than deep inside a fit
    import statsmodels  # noqa: F401
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "epiclaims.models needs the optional model dependencies: pip install 'epiclaims[models]'"
    ) from exc

from ._series import season_window, to_series
from .baseline import ArimaFit, SeasonalNaiveFit, fit_arima, seasonal_naive
from .evaluation import backtest, compare_models, summarize_backtest
from .regressors import HOLIDAYS, bin_regressor, day_of_week_regressors, holiday_regressors

__all__ = [
    "HOLIDAYS",
    "ArimaFit",
    "SeasonalNaiveFit",
    "backtest",
    "bin_regressor",
    "day_of_week_regressors",
    "compare_models",
    "fit_arima",
    "holiday_regressors",
    "season_window",
    "seasonal_naive",
    "summarize_backtest",
    "to_series",
]
