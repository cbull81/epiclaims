"""Exogenous regressors for ARIMAX models.

Every builder returns a DataFrame indexed by ``period_start`` that is aligned to
the case series' bins, ready to pass as ``fit_arima(..., exog=...)``. Combine
several with ``pd.concat([...], axis=1)``.

* :func:`holiday_regressors` – holiday indicators. Claims dip in holiday weeks
  because clinics close and people delay care. These are calendar-known, so
  future values are always available.
* :func:`day_of_week_regressors` – day-of-week indicators for **daily** series,
  where claims follow a strong weekly cycle. The annual seasonal cycle is
  already handled by ``fit_arima``'s Fourier terms (``K``).
* :func:`bin_regressor` – put any dated quantity (e.g. **testing volume**:
  number of diagnostic tests or test claims per day) into the same bins as the
  case series. Testing volume is not in the canonical claims schema
  (diagnosis codes only), so you supply it.

Unknown future values
---------------------
Holidays and day of week are known in advance. Testing volume is not: to
forecast, you must supply its future values as a scenario, or forecast it
first, e.g. with :func:`fit_arima` on the testing series. In
:func:`backtest`, passing the full observed testing series means each
forecast uses the *actual* future testing volume ("perfect foresight" of the
regressor). That flatters the forecast accuracy, so state it when reporting.
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd
from pandas.tseries.holiday import MO, TH, Holiday

from ..timeseries import _period_start
from ._series import _PANDAS_FREQ, future_index

#: US holidays (actual dates, not observed-day shifts) that disrupt
#: outpatient care-seeking.
HOLIDAYS: dict[str, Holiday] = {
    "new_years_day": Holiday("New Year's Day", month=1, day=1),
    "memorial_day": Holiday("Memorial Day", month=5, day=31, offset=pd.DateOffset(weekday=MO(-1))),
    "independence_day": Holiday("Independence Day", month=7, day=4),
    "labor_day": Holiday("Labor Day", month=9, day=1, offset=pd.DateOffset(weekday=MO(1))),
    "thanksgiving": Holiday("Thanksgiving", month=11, day=1, offset=pd.DateOffset(weekday=TH(4))),
    "christmas": Holiday("Christmas Day", month=12, day=25),
}

#: Default set: the late-year holidays that coincide with winter respiratory
#: seasons. Pass ``holidays=list(HOLIDAYS)`` for all of them.
DEFAULT_HOLIDAYS: tuple[str, ...] = ("thanksgiving", "christmas", "new_years_day")


def _bins(index: pd.DatetimeIndex, freq: str, steps_ahead: int) -> pd.DatetimeIndex:
    if steps_ahead:
        return index.append(future_index(index, freq, steps_ahead))
    return index


def holiday_regressors(
    series: pd.Series,
    holidays: Sequence[str] = DEFAULT_HOLIDAYS,
    *,
    steps_ahead: int = 0,
) -> pd.DataFrame:
    """0/1 indicators: does each bin contain the holiday?

    Parameters
    ----------
    series
        The case series (from :func:`epiclaims.models.to_series`), whose index
        and ``attrs["freq"]`` define the bins.
    holidays
        Names from :data:`HOLIDAYS`.
    steps_ahead
        Also build rows for this many future bins, for forecasting.

    Notes
    -----
    Monthly series are rejected. Each holiday falls in the same month every
    year, so its indicator duplicates monthly seasonality and its effect cannot
    be estimated.
    """
    freq = series.attrs["freq"]
    if freq == "month":
        raise ValueError(
            "holiday indicators are not identifiable at monthly resolution "
            "(they coincide with monthly seasonality); use weekly or daily series"
        )
    unknown = [h for h in holidays if h not in HOLIDAYS]
    if unknown:
        raise KeyError(f"unknown holiday(s) {unknown}; choose from {sorted(HOLIDAYS)}")
    idx = _bins(series.index, freq, steps_ahead)
    span = 7 if freq == "week" else 1
    lo, hi = idx.min() - pd.Timedelta(days=7), idx.max() + pd.Timedelta(days=7)
    out = pd.DataFrame(index=idx)
    for name in holidays:
        dates = HOLIDAYS[name].dates(lo, hi)
        starts = set(_period_start(pd.Series(dates), freq)) if span == 7 else set(dates)
        out[f"holiday_{name}"] = [int(t in starts) for t in idx]
    out.index.name = "period_start"
    return out


def day_of_week_regressors(series: pd.Series, *, steps_ahead: int = 0) -> pd.DataFrame:
    """Day-of-week indicators for a daily series (Monday is the reference)."""
    if series.attrs["freq"] != "day":
        raise ValueError("day-of-week regressors apply to daily series only")
    idx = _bins(series.index, "day", steps_ahead)
    names = ["tue", "wed", "thu", "fri", "sat", "sun"]
    out = pd.DataFrame({f"dow_{n}": (idx.day_of_week == i + 1).astype(int) for i, n in enumerate(names)}, index=idx)
    out.index.name = "period_start"
    return out


def bin_regressor(
    values: pd.Series,
    like: pd.Series,
    name: str | None = None,
    *,
    how: str = "sum",
) -> pd.DataFrame:
    """Aggregate a dated quantity into the bins of a case series.

    Parameters
    ----------
    values
        A Series indexed by date (e.g. daily testing volume). Dates outside the
        bins of ``like`` are kept, so future values can be supplied for forecasting.
    like
        The case series whose ``attrs["freq"]`` defines the bins.
    how
        ``"sum"`` (default, for volumes) or ``"mean"`` (for rates/levels).

    Returns
    -------
    pandas.DataFrame
        One column (``name`` or ``values.name``), indexed by ``period_start``,
        with every bin from the first to the last date (empty bins are 0 for
        ``"sum"``, missing for ``"mean"``).
    """
    if how not in ("sum", "mean"):
        raise ValueError("how must be 'sum' or 'mean'")
    freq = like.attrs["freq"]
    name = name or values.name or "regressor"
    bins = _period_start(pd.Series(pd.to_datetime(values.index)), freq).to_numpy()
    agg = pd.Series(values.to_numpy(dtype=float), index=bins).groupby(level=0).agg(how)
    full = pd.date_range(agg.index.min(), agg.index.max(), freq=_PANDAS_FREQ[freq])
    agg = agg.reindex(full, fill_value=0.0 if how == "sum" else None)
    out = agg.to_frame(name)
    out.index.name = "period_start"
    return out
