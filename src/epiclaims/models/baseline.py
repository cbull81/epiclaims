"""Baseline statistical forecasters: seasonal naive and ARIMA with Fourier terms.

Why Fourier terms rather than seasonal ARIMA: weekly surveillance data have a
seasonal period of about 52.18 weeks, which is non-integer and long. A
``SARIMA(…)(P,D,Q)_52`` model is slow, unstable and needs many seasons of data.
Dynamic harmonic regression uses ``K`` sine/cosine pairs at the annual frequency
as regressors with ARIMA errors (Hyndman & Athanasopoulos, *Forecasting:
Principles and Practice*, 3rd ed., §12.1). It handles non-integer periods and
works with two to three seasons of data.

Counts are modeled on the ``log1p`` scale by default, which stabilizes variance
for counts that grow with incidence. Back-transformed forecasts are **medians**
(quantiles survive monotone transforms; means do not).
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ._series import SEASONAL_PERIOD, future_index


def _fourier(t: np.ndarray, period: float, K: int) -> np.ndarray:
    cols = []
    for k in range(1, K + 1):
        cols += [np.sin(2 * np.pi * k * t / period), np.cos(2 * np.pi * k * t / period)]
    return np.column_stack(cols) if cols else np.empty((len(t), 0))


def _forecast_frame(index, median, lower, upper, level) -> pd.DataFrame:
    return pd.DataFrame(
        {"period_start": index, "median": median, "lower": lower, "upper": upper, "level": level}
    )


# --- seasonal naive ------------------------------------------------------------


@dataclass
class SeasonalNaiveFit:
    """Benchmark: forecast each bin with the value one seasonal period earlier.

    Prediction intervals come from the empirical quantiles of past seasonal
    differences ``y_t - y_{t-m}`` (residual-based, no distributional assumption).
    """

    series: pd.Series
    period: int

    def forecast(self, steps: int, level: float = 0.9) -> pd.DataFrame:
        y = self.series.to_numpy(dtype=float)
        m = self.period
        if len(y) < m:
            raise ValueError(f"seasonal naive needs at least one full season ({m} bins)")
        idx = np.arange(len(y), len(y) + steps)
        # repeat the last observed season for horizons beyond one period
        point = y[len(y) - m + (idx - len(y)) % m]
        diffs = y[m:] - y[:-m]
        a = (1 - level) / 2
        lo, hi = (np.quantile(diffs, [a, 1 - a]) if len(diffs) else (0.0, 0.0))
        return _forecast_frame(
            future_index(self.series.index, self.series.attrs["freq"], steps),
            point,
            np.clip(point + lo, 0, None),
            np.clip(point + hi, 0, None),
            level,
        )


def seasonal_naive(series: pd.Series) -> SeasonalNaiveFit:
    """Fit the seasonal-naive benchmark (period rounded to whole bins)."""
    return SeasonalNaiveFit(series, int(round(SEASONAL_PERIOD[series.attrs["freq"]])))


# --- ARIMA + Fourier ------------------------------------------------------------


@dataclass
class ArimaFit:
    """A fitted ARIMA model with Fourier seasonal regressors.

    Attributes
    ----------
    order
        ARIMA ``(p, d, q)``.
    K
        Number of Fourier harmonic pairs (0 = no seasonal terms).
    aic
        Akaike information criterion of the chosen model (transformed scale).
    candidates
        AIC of every model tried during order selection.
    """

    series: pd.Series
    order: tuple[int, int, int]
    K: int
    transform: str
    result: object = field(repr=False)
    aic: float = float("nan")
    candidates: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def period(self) -> float:
        return SEASONAL_PERIOD[self.series.attrs["freq"]]

    def _inverse(self, x):
        return np.expm1(x) if self.transform == "log1p" else x

    def fitted(self) -> pd.DataFrame:
        """In-sample one-step-ahead predictions on the count scale."""
        pred = self._inverse(np.asarray(self.result.fittedvalues))
        return pd.DataFrame(
            {"period_start": self.series.index, "observed": self.series.to_numpy(), "fitted": np.clip(pred, 0, None)}
        )

    def forecast(self, steps: int, level: float = 0.9) -> pd.DataFrame:
        """Median forecast with a ``level`` prediction interval, count scale."""
        n = len(self.series)
        exog = _fourier(np.arange(n, n + steps), self.period, self.K) if self.K else None
        fc = self.result.get_forecast(steps=steps, exog=exog)
        ci = np.asarray(fc.conf_int(alpha=1 - level))
        mean = np.asarray(fc.predicted_mean)
        return _forecast_frame(
            future_index(self.series.index, self.series.attrs["freq"], steps),
            np.clip(self._inverse(mean), 0, None),
            np.clip(self._inverse(ci[:, 0]), 0, None),
            np.clip(self._inverse(ci[:, 1]), 0, None),
            level,
        )

    def summary(self):
        return self.result.summary()


def fit_arima(
    series: pd.Series,
    order: tuple[int, int, int] | None = None,
    K: int | None = None,
    *,
    transform: str = "log1p",
    max_p: int = 2,
    max_d: int = 1,
    max_q: int = 2,
    max_K: int = 3,
) -> ArimaFit:
    """Fit ARIMA errors plus ``K`` Fourier harmonic pairs to a count series.

    If ``order`` and/or ``K`` are None, they are chosen by AIC over the grid
    ``p <= max_p``, ``d <= max_d``, ``q <= max_q``, ``K <= max_K``. AIC compares
    models only at the same ``d`` (differencing changes the likelihood's data),
    so ``d`` is chosen first. It is 0 unless a KPSS test rejects stationarity of
    the series after its Fourier seasonal component is removed (testing the
    raw series would mistake seasonality for a unit root).

    Parameters
    ----------
    series
        Regular count series from :func:`epiclaims.models.to_series`.
    transform
        ``"log1p"`` (default) or ``"none"``.
    """
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    if transform not in ("log1p", "none"):
        raise ValueError("transform must be 'log1p' or 'none'")
    y = series.to_numpy(dtype=float)
    if (y < 0).any():
        raise ValueError("counts must be non-negative")
    z = np.log1p(y) if transform == "log1p" else y
    period = SEASONAL_PERIOD[series.attrs["freq"]]
    t = np.arange(len(z))

    if order is not None:
        d_values = [order[1]]
    else:
        d_values = [_choose_d(z, max_d, _fourier(t, period, max(K or 0, max_K)) if len(z) >= period else None)]
    Ks = [K] if K is not None else list(range(0, max_K + 1))
    if max(Ks) > 0 and len(z) < period:
        warnings.warn("less than one seasonal period of data; Fourier terms are poorly identified")
    pqs = [(order[0], order[2])] if order is not None else list(itertools.product(range(max_p + 1), range(max_q + 1)))

    rows, best = [], None
    for d, k, (p, q) in itertools.product(d_values, Ks, pqs):
        exog = _fourier(t, period, k) if k else None
        trend = "c" if d == 0 else "n"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            try:
                res = SARIMAX(z, exog=exog, order=(p, d, q), trend=trend).fit(disp=False)
            except (np.linalg.LinAlgError, ValueError):
                continue
        rows.append({"p": p, "d": d, "q": q, "K": k, "aic": res.aic})
        if np.isfinite(res.aic) and (best is None or res.aic < best[0]):
            best = (res.aic, (p, d, q), k, res)
    if best is None:
        raise RuntimeError("no ARIMA candidate could be fit")
    aic, chosen, k, res = best
    return ArimaFit(
        series=series, order=chosen, K=k, transform=transform, result=res, aic=aic,
        candidates=pd.DataFrame(rows).sort_values("aic").reset_index(drop=True),
    )


def _choose_d(z: np.ndarray, max_d: int, seasonal: np.ndarray | None) -> int:
    from statsmodels.tsa.stattools import kpss

    d = 0
    x = z
    if seasonal is not None and seasonal.shape[1]:
        X = np.column_stack([np.ones(len(z)), seasonal])
        x = z - X @ np.linalg.lstsq(X, z, rcond=None)[0]
    while d < max_d:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                pvalue = kpss(x, regression="c", nlags="auto")[1]
            except ValueError:
                break
        if pvalue >= 0.05:
            break
        d += 1
        x = np.diff(x)
    return d
