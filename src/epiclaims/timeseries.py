"""Time series of case counts, arbitrarily stratified (spec Section 11.1).

Output is **case counts only**. Rates are out of scope: bring your own
enrollment denominator (e.g. person-time from the MBSF) and divide.

Raw counts are returned, including small cells. Before external publication,
apply :func:`epiclaims.apply_cell_suppression` explicitly.
"""

from __future__ import annotations

from typing import Literal, Sequence

import pandas as pd

Freq = Literal["week", "day", "month"]


def mmwr_week(dates: pd.Series) -> pd.DataFrame:
    """MMWR (epidemiological) week for each date.

    MMWR weeks run Sunday–Saturday; week 1 of an MMWR year is the first week
    with at least four days in that calendar year, so a week belongs to the
    year containing its Wednesday.

    Returns columns ``mmwr_week_start`` (the Sunday), ``mmwr_year``,
    ``mmwr_week``.
    """
    d = pd.to_datetime(pd.Series(dates)).dt.normalize()
    start = d - pd.to_timedelta((d.dt.day_of_week + 1) % 7, unit="D")
    wednesday = start + pd.Timedelta(days=3)
    return pd.DataFrame(
        {
            "mmwr_week_start": start,
            "mmwr_year": wednesday.dt.year,
            "mmwr_week": (wednesday.dt.day_of_year - 1) // 7 + 1,
        },
        index=d.index,
    )


def _period_start(dates: pd.Series, freq: Freq) -> pd.Series:
    d = pd.to_datetime(dates).dt.normalize()
    if freq == "day":
        return d
    if freq == "week":
        return mmwr_week(d)["mmwr_week_start"]
    if freq == "month":
        return d.dt.to_period("M").dt.to_timestamp()
    raise ValueError("freq must be 'week', 'day' or 'month'")


def _period_range(start: pd.Timestamp, end: pd.Timestamp, freq: Freq) -> pd.DatetimeIndex:
    step = {"day": "D", "week": "7D", "month": "MS"}[freq]
    return pd.date_range(start, end, freq=step)


def case_time_series(
    cases: pd.DataFrame,
    freq: Freq = "week",
    by: str | Sequence[str] | None = None,
    *,
    date_col: str = "case_anchor_date",
    fill_zeros: bool = True,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Count cases per time bin, optionally stratified by any columns at once.

    Parameters
    ----------
    cases
        Output of :func:`epiclaims.build_episodes`, optionally enriched with
        comorbidity / complication flags.
    freq
        ``"week"`` (default; MMWR Sunday–Saturday weeks), ``"day"`` or
        ``"month"``.
    by
        Column name or list of column names to stratify by, combined
        arbitrarily — e.g. ``["state", "zip", "comorb_elix_diab_cx",
        "compl_death"]``. Missing values form their own stratum.
    fill_zeros
        If True (default), every stratum gets a row for every period between
        ``start`` and ``end`` (zero-count rows included), so plots and
        downstream models see real zeros rather than gaps.
    start, end
        Period range for zero-filling; default to the observed range.

    Returns
    -------
    pandas.DataFrame
        Columns ``period_start``, (``mmwr_year``, ``mmwr_week`` when weekly),
        the ``by`` columns, and ``count`` (raw, unsuppressed).
    """
    by_cols = [by] if isinstance(by, str) else list(by or [])
    missing = [c for c in [date_col, *by_cols] if c not in cases.columns]
    if missing:
        raise KeyError(f"cases is missing column(s): {missing}")

    work = cases[by_cols].copy()
    work["period_start"] = _period_start(cases[date_col], freq)
    keys = ["period_start", *by_cols]
    counts = work.groupby(keys, dropna=False, observed=True).size().rename("count").reset_index()

    if fill_zeros and len(work):
        lo = _period_start(pd.Series([pd.Timestamp(start)]), freq).iloc[0] if start is not None else work["period_start"].min()
        hi = _period_start(pd.Series([pd.Timestamp(end)]), freq).iloc[0] if end is not None else work["period_start"].max()
        periods = pd.DataFrame({"period_start": _period_range(lo, hi, freq)})
        if by_cols:
            strata = work[by_cols].drop_duplicates()
            grid = periods.merge(strata, how="cross")
        else:
            grid = periods
        counts = grid.merge(counts, on=keys, how="left")
        counts["count"] = counts["count"].fillna(0)
        counts = counts[(counts["period_start"] >= lo) & (counts["period_start"] <= hi)]

    counts["count"] = counts["count"].astype("int64")
    counts = counts.sort_values(keys, kind="mergesort", na_position="last").reset_index(drop=True)
    if freq == "week":
        mm = mmwr_week(counts["period_start"])
        counts.insert(1, "mmwr_year", mm["mmwr_year"].to_numpy())
        counts.insert(2, "mmwr_week", mm["mmwr_week"].to_numpy())
    counts.attrs["freq"] = freq
    counts.attrs["by"] = by_cols
    return counts
