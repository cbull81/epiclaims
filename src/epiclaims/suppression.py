"""Small-cell suppression (spec Section 11.2).

This is a **separate, explicit, opt-in step**. No aggregation function in
``epiclaims`` ever calls it: a researcher's own internal, IRB-approved analysis
legitimately needs true small counts. Apply it deliberately, as the last step
before sharing or publishing output externally.

.. warning::

   Simple threshold suppression is a **baseline control, not a complete
   disclosure-avoidance solution**. In particular it does **not** implement
   complementary (secondary) cell suppression: a suppressed cell can often be
   recovered by subtracting the visible cells from a published row, column or
   period total. It also does nothing about linkage with other releases,
   repeated releases over time, or very small denominators. Review your DUA
   (e.g. the CMS cell-size suppression policy) and your disclosure-review
   process before publishing.
"""

from __future__ import annotations

import pandas as pd


def apply_cell_suppression(
    df: pd.DataFrame,
    count_col: str = "count",
    threshold: int = 11,
    placeholder: str | None = None,
    suppress_zero: bool = False,
) -> pd.DataFrame:
    """Replace counts below ``threshold`` with a non-identifying placeholder.

    Parameters
    ----------
    df
        Any table of counts, e.g. from :func:`epiclaims.case_time_series`.
    count_col
        Column holding the counts.
    threshold
        Counts ``< threshold`` are suppressed. Default 11, matching the common
        CMS DUA convention that no cell of 1–10 may be displayed.
    placeholder
        Replacement text; defaults to ``"<{threshold}"`` (e.g. ``"<11"``).
    suppress_zero
        Zero counts are shown by default (a true zero is not usually treated as
        identifying under the CMS convention); set True to suppress them too.

    Returns
    -------
    pandas.DataFrame
        A copy where ``count_col`` is a string column, plus a boolean
        ``suppressed`` column. The input is never modified.

    See the module docstring: this is a baseline control and does not
    perform complementary-cell suppression.
    """
    if count_col not in df.columns:
        raise KeyError(f"{count_col!r} not in DataFrame")
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 1:
        raise ValueError("threshold must be a positive int")
    counts = pd.to_numeric(df[count_col], errors="raise")
    placeholder = placeholder if placeholder is not None else f"<{threshold}"
    small = counts < threshold
    if not suppress_zero:
        small &= counts != 0
    out = df.copy()
    out[count_col] = counts.astype("Int64").astype("string")
    out.loc[small, count_col] = placeholder
    out["suppressed"] = small.to_numpy()
    return out
