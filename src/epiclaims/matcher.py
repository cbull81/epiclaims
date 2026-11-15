"""The shared code-matcher (spec Section 5).

Case definitions, comorbidity definitions and complication definitions are all
the same operation: *does this beneficiary have a claim matching this code set,
within this time window, relative to this date?* This module implements that
operation once:

* :class:`CodeMatcher` decides which **claims** match a code set
  (ICD-10-CM prefixes, optional claim-type restriction, diagnosis position).
* :func:`any_match_in_window` decides, for each **case**, whether the
  beneficiary has a matching claim inside a window relative to the case's
  anchor date. Comorbidities call it looking backward, complications looking
  forward; episode construction uses :class:`CodeMatcher` directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from .schema import normalize_code

DiagnosisPosition = Literal["any", "primary"]


def explode_diagnoses(claims: pd.DataFrame) -> pd.DataFrame:
    """Long view of ``claims.diag_codes``: one row per (claim, diagnosis).

    Returns a frame indexed like ``claims`` (index repeated) with columns
    ``position`` (0 = primary) and ``code`` (normalized, see
    :func:`epiclaims.schema.normalize_code`). Claims with no codes are dropped.
    """
    long = claims[["diag_codes"]].explode("diag_codes")
    long = long[long["diag_codes"].notna()]
    long["position"] = long.groupby(level=0).cumcount()
    long["code"] = long["diag_codes"].map(normalize_code)
    return long[["position", "code"]]


@dataclass(frozen=True)
class CodeMatcher:
    """Which claims count as evidence for a code set.

    Parameters
    ----------
    code_prefixes
        ICD-10-CM code prefixes, e.g. ``["J09", "J10", "J11"]``. A full code is
        a valid prefix of itself, so exact-code lists work too. Dotted or
        undotted forms are both accepted.
    claim_types
        Restrict matches to these ``claim_type`` values. ``None`` = any type.
    diagnosis_position
        ``"any"`` (default) matches a code in any diagnosis position;
        ``"primary"`` matches only position 0.
    """

    code_prefixes: Sequence[str]
    claim_types: Sequence[str] | None = None
    diagnosis_position: DiagnosisPosition = "any"
    _by_length: dict = field(init=False, repr=False, compare=False, hash=False)

    def __post_init__(self) -> None:
        if isinstance(self.code_prefixes, str):
            raise TypeError("code_prefixes must be a list of strings, not a single string")
        prefixes = tuple(sorted({normalize_code(p) for p in self.code_prefixes}))
        if not prefixes or any(p == "" for p in prefixes):
            raise ValueError("code_prefixes must be a non-empty list of non-empty codes")
        if self.diagnosis_position not in ("any", "primary"):
            raise ValueError("diagnosis_position must be 'any' or 'primary'")
        object.__setattr__(self, "code_prefixes", prefixes)
        if self.claim_types is not None:
            if isinstance(self.claim_types, str):
                raise TypeError("claim_types must be a list of strings or None")
            object.__setattr__(self, "claim_types", tuple(self.claim_types))
        by_length: dict[int, frozenset[str]] = {}
        for p in prefixes:
            by_length.setdefault(len(p), set()).add(p)  # type: ignore[arg-type]
        object.__setattr__(
            self, "_by_length", {k: frozenset(v) for k, v in by_length.items()}
        )

    def match_codes(self, codes: pd.Series) -> pd.Series:
        """Boolean mask: which normalized codes start with any prefix."""
        hit = pd.Series(False, index=codes.index)
        for length, prefixes in self._by_length.items():
            hit |= codes.str[:length].isin(prefixes)
        return hit

    def match(self, claims: pd.DataFrame, diagnoses: pd.DataFrame | None = None) -> pd.Series:
        """Boolean Series aligned to ``claims.index``: does each claim match?

        ``diagnoses`` may be passed (output of :func:`explode_diagnoses`) to
        avoid re-exploding when matching many code sets against one table.
        """
        if diagnoses is None:
            diagnoses = explode_diagnoses(claims)
        dx = diagnoses
        if self.diagnosis_position == "primary":
            dx = dx[dx["position"] == 0]
        hit_idx = dx.index[self.match_codes(dx["code"]).to_numpy()]
        result = pd.Series(claims.index.isin(hit_idx), index=claims.index)
        if self.claim_types is not None:
            result &= claims["claim_type"].isin(self.claim_types).fillna(False).astype(bool)
        return result


def any_match_in_window(
    cases: pd.DataFrame,
    events: pd.DataFrame,
    start_days: int,
    end_days: int,
    *,
    include_start: bool,
    include_end: bool,
    event_date_col: str = "service_date",
) -> pd.Series:
    """For each case, is there an event for the same beneficiary in the window?

    The window is ``[anchor + start_days, anchor + end_days]`` with each
    endpoint included or excluded per ``include_start`` / ``include_end``.
    Backward-looking windows use negative ``start_days``.

    Parameters
    ----------
    cases
        Must have ``beneficiary_id`` and ``case_anchor_date``.
    events
        Must have ``beneficiary_id`` and ``event_date_col`` (typically the
        matching claims).

    Returns a boolean Series aligned to ``cases.index``.
    """
    result = pd.Series(False, index=cases.index)
    if len(cases) == 0 or len(events) == 0:
        return result
    left = pd.DataFrame(
        {
            "_case_row": np.arange(len(cases)),
            "beneficiary_id": cases["beneficiary_id"].to_numpy(),
            "_anchor": pd.to_datetime(cases["case_anchor_date"]).to_numpy(),
        }
    )
    right = pd.DataFrame(
        {
            "beneficiary_id": events["beneficiary_id"].to_numpy(),
            "_event": pd.to_datetime(events[event_date_col]).to_numpy(),
        }
    ).dropna(subset=["_event"]).drop_duplicates()
    pairs = left.merge(right, on="beneficiary_id", how="inner")
    if pairs.empty:
        return result
    delta = (pairs["_event"] - pairs["_anchor"]).dt.days
    lo_ok = delta >= start_days if include_start else delta > start_days
    hi_ok = delta <= end_days if include_end else delta < end_days
    rows = pairs.loc[lo_ok & hi_ok, "_case_row"].unique()
    result.iloc[rows] = True
    return result
