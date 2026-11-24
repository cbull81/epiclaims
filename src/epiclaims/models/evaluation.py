"""Rolling-origin (time-series cross-validation) evaluation of forecasters.

At each forecast origin ``o``, a model is fit using only data up to and
including bin ``o``, then scored on bins ``o+1 .. o+horizon``. Using no future
information is what makes this an honest out-of-sample comparison. Random
k-fold cross-validation would leak the future into training.

Metrics per forecast (aggregated by model and horizon in
:func:`summarize_backtest`):

* absolute error and squared error of the median forecast (MAE / RMSE);
* whether the observed count fell inside the prediction interval (coverage —
  a calibrated 90% interval should cover about 90% of the time);
* interval width;
* the interval score of Gneiting & Raftery (2007, JASA 102:359), a proper
  scoring rule that rewards narrow intervals and penalizes misses::

      IS_a(l, u; y) = (u - l) + (2/a)(l - y)1{y < l} + (2/a)(y - u)1{y > u}

  with ``a = 1 - level``. Lower is better.
"""

from __future__ import annotations

import warnings
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

#: A forecaster takes a training series and returns an object whose
#: ``forecast(steps, level)`` returns ``period_start``, ``median``, ``lower``
#: and ``upper`` columns (e.g. ``fit_arima``, ``seasonal_naive``, or a lambda
#: wrapping ``fit_sir`` with its required arguments).
Forecaster = Callable[[pd.Series], object]


def interval_score(y, lower, upper, level: float) -> np.ndarray:
    a = 1 - level
    y, lower, upper = map(np.asarray, (y, lower, upper))
    return (upper - lower) + (2 / a) * (lower - y) * (y < lower) + (2 / a) * (y - upper) * (y > upper)


def backtest(
    series: pd.Series,
    forecaster: Forecaster,
    *,
    horizon: int = 4,
    origins: Sequence[pd.Timestamp | str] | None = None,
    initial: int | None = None,
    step: int = 1,
    level: float = 0.9,
    min_train: int = 6,
) -> pd.DataFrame:
    """Rolling-origin forecast evaluation of one forecaster.

    Parameters
    ----------
    series
        Full count series.
    forecaster
        ``train_series -> fitted model`` (see :data:`Forecaster`).
    horizon
        Forecast steps scored after each origin.
    origins
        Explicit origin dates (last training bin). Default: every ``step``-th
        bin from position ``initial`` (default: half the series) to
        ``len - horizon - 1``.
    level
        Prediction-interval level.

    Returns
    -------
    pandas.DataFrame
        One row per (origin, horizon) with ``observed``, ``median``, ``lower``,
        ``upper`` and the error metrics. Origins where the model fails to fit
        are skipped with a warning.
    """
    n = len(series)
    if origins is None:
        initial = n // 2 if initial is None else initial
        positions = list(range(max(initial, min_train - 1), n - horizon, step))
    else:
        positions = [series.index.get_loc(pd.Timestamp(o)) for o in origins]
    if not positions:
        raise ValueError("no forecast origins: series too short for this horizon/initial")

    rows = []
    for pos in positions:
        train = series.iloc[: pos + 1].copy()
        train.attrs = dict(series.attrs)
        try:
            fc = forecaster(train).forecast(horizon, level=level)
        except Exception as exc:  # noqa: BLE001 - one bad origin should not end the backtest
            warnings.warn(f"forecaster failed at origin {series.index[pos].date()}: {exc}")
            continue
        actual = series.iloc[pos + 1 : pos + 1 + horizon]
        fc = fc.iloc[: len(actual)].copy()
        fc["observed"] = actual.to_numpy()
        fc["origin"] = series.index[pos]
        fc["horizon"] = np.arange(1, len(fc) + 1)
        rows.append(fc)
    if not rows:
        raise RuntimeError("forecaster failed at every origin")
    out = pd.concat(rows, ignore_index=True)
    err = out["median"] - out["observed"]
    out["abs_error"] = err.abs()
    out["sq_error"] = err**2
    out["covered"] = (out["observed"] >= out["lower"]) & (out["observed"] <= out["upper"])
    out["width"] = out["upper"] - out["lower"]
    out["interval_score"] = interval_score(out["observed"], out["lower"], out["upper"], level)
    cols = ["origin", "horizon", "period_start", "observed", "median", "lower", "upper", "level",
            "abs_error", "sq_error", "covered", "width", "interval_score"]
    return out[cols]


def summarize_backtest(results: pd.DataFrame, by: Sequence[str] = ("model", "horizon")) -> pd.DataFrame:
    """MAE, RMSE, coverage, mean width and mean interval score per group."""
    by = [b for b in by if b in results.columns]
    g = results.groupby(by) if by else results.groupby(lambda _: "all")
    return pd.DataFrame(
        {
            "n": g.size(),
            "MAE": g["abs_error"].mean(),
            "RMSE": np.sqrt(g["sq_error"].mean()),
            "coverage": g["covered"].mean(),
            "mean_width": g["width"].mean(),
            "interval_score": g["interval_score"].mean(),
        }
    )


def compare_models(
    series: pd.Series,
    forecasters: Mapping[str, Forecaster],
    **backtest_kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest several forecasters on identical origins.

    Returns ``(results, summary)``: per-forecast rows with a ``model`` column,
    and :func:`summarize_backtest` by model and horizon.
    """
    parts = []
    for name, fn in forecasters.items():
        r = backtest(series, fn, **backtest_kwargs)
        r.insert(0, "model", name)
        parts.append(r)
    results = pd.concat(parts, ignore_index=True)
    return results, summarize_backtest(results)
