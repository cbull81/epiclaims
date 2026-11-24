"""Turning case_time_series output into a regular univariate count series."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

_PANDAS_FREQ = {"week": "W-SUN", "day": "D", "month": "MS"}
#: Seasonal period, in bins, for each epiclaims frequency.
SEASONAL_PERIOD = {"week": 365.25 / 7, "day": 365.25, "month": 12.0}


def to_series(
    ts: pd.DataFrame,
    where: Mapping[str, object] | None = None,
    *,
    count_col: str = "count",
    aggregate: bool = False,
) -> pd.Series:
    """Extract one regular count series from :func:`epiclaims.case_time_series` output.

    Parameters
    ----------
    ts
        Unsuppressed output of ``case_time_series`` (zero-filled, the default).
    where
        Select one stratum, e.g. ``{"state": "MI", "comorb_elix_hf": True}``.
    aggregate
        If ``ts`` is stratified, sum over the remaining strata instead of
        raising.

    Returns
    -------
    pandas.Series
        Integer counts indexed by ``period_start``, with ``attrs["freq"]`` set
        (``"week"``, ``"day"`` or ``"month"``).
    """
    if not pd.api.types.is_numeric_dtype(ts[count_col]):
        raise TypeError(f"{count_col!r} is not numeric: fit models on raw, unsuppressed counts")
    freq = ts.attrs.get("freq")
    if freq not in _PANDAS_FREQ:
        raise ValueError("ts.attrs['freq'] missing: pass output of epiclaims.case_time_series")
    df = ts
    for col, val in (where or {}).items():
        df = df[df[col].isna()] if val is None else df[df[col] == val]
    if df.empty:
        raise ValueError(f"no rows match {where}")
    if df["period_start"].duplicated().any() and not aggregate:
        raise ValueError(
            "ts has several strata per period; select one with `where=` or pass aggregate=True"
        )
    s = df.groupby("period_start")[count_col].sum().sort_index()
    full = pd.date_range(s.index.min(), s.index.max(), freq=_PANDAS_FREQ[freq])
    if len(full) != len(s) or not (full == s.index).all():
        s = s.reindex(full, fill_value=0)
    s = s.astype("int64")
    s.index.name = "period_start"
    s.attrs["freq"] = freq
    return s


def season_window(year: int, start_mmwr_week: int = 40, end_mmwr_week: int = 20) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Start/end dates of a respiratory season, by MMWR week.

    Defaults follow CDC influenza surveillance, where a season runs from MMWR
    week 40 of ``year`` to MMWR week 20 of ``year + 1``. Returns the Sunday
    starting the first week and the Saturday ending the last.
    """
    return _mmwr_week_start(year, start_mmwr_week), _mmwr_week_start(year + 1, end_mmwr_week) + pd.Timedelta(days=6)


def _mmwr_week_start(year: int, week: int) -> pd.Timestamp:
    jan4 = pd.Timestamp(year=year, month=1, day=4)
    # week 1 is the Sunday-start week containing Jan 4 (>= 4 days in the year)
    week1 = jan4 - pd.Timedelta(days=(jan4.day_of_week + 1) % 7)
    return week1 + pd.Timedelta(weeks=week - 1)


def bin_lengths_days(index: pd.DatetimeIndex, freq: str) -> np.ndarray:
    """Number of days covered by each bin."""
    if freq == "day":
        return np.ones(len(index), dtype=int)
    if freq == "week":
        return np.full(len(index), 7, dtype=int)
    return np.asarray(index.days_in_month, dtype=int)


def future_index(index: pd.DatetimeIndex, freq: str, steps: int) -> pd.DatetimeIndex:
    return pd.date_range(index[-1], periods=steps + 1, freq=_PANDAS_FREQ[freq])[1:]
