"""Plotting (spec Section 12). Matplotlib only; every function returns the
``Axes`` so output composes into larger figures."""

from __future__ import annotations

from typing import Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes


def plot_time_series(
    ts: pd.DataFrame,
    by: str | Sequence[str] | None = None,
    *,
    count_col: str = "count",
    ax: Axes | None = None,
    max_groups: int = 12,
    title: str | None = None,
) -> Axes:
    """Line plot of cases per time bin, one line per stratum.

    Parameters
    ----------
    ts
        Output of :func:`epiclaims.case_time_series` (unsuppressed counts).
    by
        Stratification columns to draw as separate lines. Defaults to the
        columns ``ts`` was stratified by (``ts.attrs["by"]``).
    max_groups
        Guard against unreadable spaghetti plots: raise if there are more
        strata than this. Filter ``ts`` first, or raise the limit.
    """
    if count_col in ts and not pd.api.types.is_numeric_dtype(ts[count_col]):
        raise TypeError(
            f"{count_col!r} is not numeric (suppressed output?). Plot raw counts; "
            "suppress only tables meant for publication."
        )
    by_cols = list(ts.attrs.get("by", [])) if by is None else ([by] if isinstance(by, str) else list(by))
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))
    if not by_cols:
        ax.plot(ts["period_start"], ts[count_col], label="all cases")
    else:
        groups = list(ts.groupby(by_cols, dropna=False, sort=True))
        if len(groups) > max_groups:
            raise ValueError(
                f"{len(groups)} strata exceeds max_groups={max_groups}; filter ts or raise max_groups"
            )
        for key, g in groups:
            key = key if isinstance(key, tuple) else (key,)
            label = ", ".join(f"{c}={v}" for c, v in zip(by_cols, key))
            ax.plot(g["period_start"], g[count_col], label=label)
        ax.legend(fontsize="small", frameon=False)
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    freq = ts.attrs.get("freq", "")
    ax.set_xlabel({"week": "MMWR week start", "day": "Date", "month": "Month"}.get(freq, "Period"))
    ax.set_ylabel("Cases")
    if title:
        ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_prevalence(
    cases: pd.DataFrame,
    flag_cols: Sequence[str] | None = None,
    *,
    prefix: str | None = None,
    ax: Axes | None = None,
    top_n: int | None = 15,
    labels: dict[str, str] | None = None,
    title: str | None = None,
) -> Axes:
    """Horizontal bar chart of the percentage of cases with each flag, ranked.

    Pass ``flag_cols`` explicitly, or a ``prefix`` such as ``"comorb_"`` or
    ``"compl_"`` to select columns. Missing values (e.g. mortality when no
    outcomes table was supplied) are excluded from each flag's denominator;
    flags that are entirely missing are dropped.
    """
    if flag_cols is None:
        if prefix is None:
            raise ValueError("pass flag_cols or prefix")
        flag_cols = [c for c in cases.columns if c.startswith(prefix) and _is_flag(cases[c])]
    if not flag_cols:
        raise ValueError("no flag columns selected")
    pct = (
        pd.Series({c: cases[c].astype("boolean").mean(skipna=True) for c in flag_cols})
        .dropna()
        .mul(100)
        .sort_values(ascending=False)
    )
    if top_n is not None:
        pct = pct.head(top_n)
    pct = pct.iloc[::-1]
    names = [(labels or {}).get(c, c.removeprefix(prefix or "")) for c in pct.index]
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.35 * len(pct) + 1))
    ax.barh(names, pct.to_numpy())
    for y, v in enumerate(pct.to_numpy()):
        ax.text(v, y, f" {v:.1f}%", va="center", fontsize="small")
    ax.set_xlabel(f"% of cases (n={len(cases):,})")
    if title:
        ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def _is_flag(s: pd.Series) -> bool:
    return pd.api.types.is_bool_dtype(s) or str(s.dtype) == "boolean"


def plot_forecast(
    series: pd.Series,
    forecast: pd.DataFrame | None = None,
    *,
    fitted: pd.DataFrame | None = None,
    ax: Axes | None = None,
    label: str = "model",
    title: str | None = None,
) -> Axes:
    """Observed counts with a model's fitted curve and/or forecast interval.

    Parameters
    ----------
    series
        Observed count series (``epiclaims.models.to_series``).
    forecast
        Output of a fitted model's ``forecast()`` (``period_start``,
        ``median``, ``lower``, ``upper``).
    fitted
        Output of ``fitted()`` (``period_start`` plus ``expected`` or
        ``fitted``, optionally ``lower``/``upper``).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4))
    ax.plot(series.index, series.to_numpy(), "o", ms=3, color="0.3", label="observed")
    color = None
    if fitted is not None:
        col = "expected" if "expected" in fitted else "fitted"
        (line,) = ax.plot(fitted["period_start"], fitted[col], label=f"{label} (fit)")
        color = line.get_color()
        if {"lower", "upper"} <= set(fitted.columns):
            ax.fill_between(fitted["period_start"], fitted["lower"], fitted["upper"], color=color, alpha=0.15, lw=0)
    if forecast is not None:
        (line,) = ax.plot(forecast["period_start"], forecast["median"], "--", color=color, label=f"{label} (forecast)")
        level = forecast["level"].iloc[0] if "level" in forecast else None
        ax.fill_between(
            forecast["period_start"], forecast["lower"], forecast["upper"], color=line.get_color(), alpha=0.25, lw=0,
            label=f"{level:.0%} interval" if level is not None else "interval",
        )
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_ylabel("Cases")
    ax.legend(fontsize="small", frameon=False)
    if title:
        ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    return ax
