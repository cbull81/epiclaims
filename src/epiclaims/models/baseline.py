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

ARIMAX: pass ``exog=`` (a DataFrame indexed by ``period_start``, see
:mod:`epiclaims.models.regressors`) to add outside predictors such as holiday
weeks or testing volume. They enter every candidate model (only ``p``, ``d``,
``q`` and ``K`` are selected), with ARIMA errors. On the ``log1p`` scale a
coefficient ``b`` means a regressor change of one unit multiplies
``(cases + 1)`` by ``exp(b)``; :meth:`ArimaFit.exog_effects` reports this as a
percent change. For volumes such as testing counts, pass ``log1p`` of the
volume so the effect reads as an elasticity.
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
    exog
        The exogenous regressors supplied at fit time (all rows, including any
        beyond the training series, which ``forecast`` uses automatically).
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
    exog: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def exog_names(self) -> list[str]:
        return [] if self.exog is None else list(self.exog.columns)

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

    def forecast(self, steps: int, level: float = 0.9, exog: pd.DataFrame | None = None) -> pd.DataFrame:
        """Median forecast with a ``level`` prediction interval, count scale.

        With regressors, future values are taken from ``exog`` if given, else
        from the rows of the fit-time ``exog`` beyond the training series. A
        missing future value is an error, never silently filled.
        """
        n = len(self.series)
        idx = future_index(self.series.index, self.series.attrs["freq"], steps)
        parts = [_fourier(np.arange(n, n + steps), self.period, self.K)]
        if self.exog_names:
            source = exog if exog is not None else self.exog
            parts.append(_align_exog(source[self.exog_names], idx, "future exog"))
        X = np.column_stack(parts)
        fc = self.result.get_forecast(steps=steps, exog=X if X.shape[1] else None)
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

    def exog_effects(self, level: float = 0.95) -> pd.DataFrame:
        """Estimated regressor effects with confidence intervals.

        ``pct_change`` is the multiplicative effect of a one-unit increase,
        ``100 * (exp(coef) - 1)``, on ``cases + 1`` (``log1p`` transform only).
        """
        if not self.exog_names:
            raise ValueError("model has no exogenous regressors")
        start = 2 * self.K
        names = self.result.model.exog_names[start : start + len(self.exog_names)]
        params = pd.Series(np.asarray(self.result.params), index=self.result.model.param_names)
        bse = pd.Series(np.asarray(self.result.bse), index=self.result.model.param_names)
        pvals = pd.Series(np.asarray(self.result.pvalues), index=self.result.model.param_names)
        ci = pd.DataFrame(np.asarray(self.result.conf_int(alpha=1 - level)), index=self.result.model.param_names)
        out = pd.DataFrame(
            {
                "coef": params[names].to_numpy(),
                "se": bse[names].to_numpy(),
                "lower": ci.loc[names, 0].to_numpy(),
                "upper": ci.loc[names, 1].to_numpy(),
                "p_value": pvals[names].to_numpy(),
            },
            index=pd.Index(self.exog_names, name="regressor"),
        )
        if self.transform == "log1p":
            for c in ("coef", "lower", "upper"):
                out[f"pct_change{'' if c == 'coef' else '_' + c}"] = 100 * np.expm1(out[c])
        return out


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
    exog: pd.DataFrame | None = None,
) -> ArimaFit:
    """Fit ARIMA errors plus ``K`` Fourier harmonic pairs (and optional
    exogenous regressors) to a count series.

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
    exog
        Optional regressors (ARIMAX), a DataFrame indexed by ``period_start``
        covering every bin of ``series``. Extra rows after the series are kept
        and used by :meth:`ArimaFit.forecast`.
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
    X_user = _align_exog(exog, series.index, "exog") if exog is not None else np.empty((len(z), 0))
    if exog is not None and X_user.shape[1] and np.linalg.matrix_rank(X_user) < X_user.shape[1]:
        raise ValueError("exog columns are collinear (or constant) over the fit window")

    if order is not None:
        d_values = [order[1]]
    else:
        seasonal = _fourier(t, period, max(K or 0, max_K)) if len(z) >= period else np.empty((len(z), 0))
        d_values = [_choose_d(z, max_d, np.column_stack([seasonal, X_user]))]
    Ks = [K] if K is not None else list(range(0, max_K + 1))
    if max(Ks) > 0 and len(z) < period:
        warnings.warn("less than one seasonal period of data; Fourier terms are poorly identified")
    pqs = [(order[0], order[2])] if order is not None else list(itertools.product(range(max_p + 1), range(max_q + 1)))

    rows, best = [], None
    for d, k, (p, q) in itertools.product(d_values, Ks, pqs):
        X = np.column_stack([_fourier(t, period, k), X_user])
        exog_k = X if X.shape[1] else None
        trend = "c" if d == 0 else "n"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            try:
                res = SARIMAX(z, exog=exog_k, order=(p, d, q), trend=trend).fit(disp=False)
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
        exog=None if exog is None else exog.copy(),
    )


def _align_exog(exog: pd.DataFrame, index: pd.DatetimeIndex, what: str) -> np.ndarray:
    """Rows of ``exog`` for exactly ``index``; error on missing rows or values."""
    if not isinstance(exog, pd.DataFrame):
        raise TypeError(f"{what} must be a DataFrame indexed by period_start")
    missing = index.difference(pd.DatetimeIndex(exog.index))
    if len(missing):
        raise ValueError(
            f"{what} has no rows for {len(missing)} period(s), e.g. {missing[0].date()}; "
            "supply regressor values for every fitted and forecast period"
        )
    X = exog.loc[index]
    if X.isna().any().any():
        raise ValueError(f"{what} has missing values in the required periods")
    return X.to_numpy(dtype=float)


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
