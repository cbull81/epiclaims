"""Episode construction: collapse qualifying claims into cases (spec Section 6)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .definitions import CaseDefinition
from .schema import GEOGRAPHY_COLUMNS, INPATIENT, validate_claims

CASE_COLUMNS: tuple[str, ...] = (
    "case_id",
    "disease",
    "beneficiary_id",
    "case_anchor_date",
    "anchor_claim_id",
    "anchor_claim_type",
    "anchored_inpatient",
    "n_claims",
    "last_claim_date",
    "claim_ids",
    *GEOGRAPHY_COLUMNS,
)


def _assign_episodes(bene: np.ndarray, days: np.ndarray, window: int) -> np.ndarray:
    """Episode number (0, 1, ...) per row; rows sorted by beneficiary then date.

    A new episode opens at a beneficiary's first claim and at any claim more
    than ``window`` days after the *current episode's anchor* (not after the
    previous claim, so a chain of claims can never stretch one case forever).
    """
    episode = np.empty(len(days), dtype=np.int64)
    current = -1
    anchor = 0
    prev_bene = object()
    for i in range(len(days)):
        if bene[i] != prev_bene or days[i] - anchor > window:
            current += 1
            anchor = days[i]
            prev_bene = bene[i]
        episode[i] = current
    return episode


def build_episodes(claims: pd.DataFrame, case_definition: CaseDefinition) -> pd.DataFrame:
    """Build one row per case from a canonical claims table.

    Algorithm (per beneficiary): qualifying claims are sorted by
    ``service_date``; the earliest opens an episode and its ``service_date``
    (the admission date, for inpatient claims) is the **anchor date**. Every
    later qualifying claim within ``reinfection_window_days`` of the anchor
    joins that episode. The first qualifying claim *beyond* the window opens a
    new, separate case with a new anchor date — reinfections are never merged.

    Parameters
    ----------
    claims
        Canonical claims table (see :mod:`epiclaims.schema`).
    case_definition
        A :class:`~epiclaims.definitions.CaseDefinition`, e.g. one of
        :data:`epiclaims.diseases.BUILTIN_DISEASES`.

    Returns
    -------
    pandas.DataFrame
        One row per case with columns :data:`CASE_COLUMNS`:

        * ``case_anchor_date`` – the case's date for all time-series purposes
        * ``anchor_claim_id`` / ``anchor_claim_type`` – the claim that opened
          the case (if several qualifying claims share the anchor date, an
          inpatient claim is preferred)
        * ``anchored_inpatient`` – any qualifying claim on the anchor date is
          inpatient
        * ``claim_ids`` – all qualifying claims in the episode, for audit and
          downstream lookups
        * ``state`` / ``county`` / ``zip`` – geography of the anchor claim
    """
    if case_definition.needs_review:
        warnings.warn(case_definition.needs_review, UserWarning, stacklevel=2)
    claims = validate_claims(claims)
    hits = claims[case_definition.matcher.match(claims)].copy()
    if hits.empty:
        return _empty_cases(claims)

    hits["_not_inpatient"] = (hits["claim_type"] != INPATIENT).fillna(True).astype(bool)
    hits = hits.sort_values(
        ["beneficiary_id", "service_date", "_not_inpatient", "claim_id"], kind="mergesort"
    )
    day_numbers = hits["service_date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    hits["_episode"] = _assign_episodes(
        hits["beneficiary_id"].to_numpy(dtype=object),
        day_numbers,
        case_definition.reinfection_window_days,
    )

    grouped = hits.groupby("_episode", sort=True)
    first = grouped.head(1).set_index("_episode")
    anchor_dates = first["service_date"]
    on_anchor = hits["service_date"].to_numpy() == anchor_dates.loc[hits["_episode"]].to_numpy()
    anchored_inpatient = (
        pd.Series(on_anchor & ~hits["_not_inpatient"].to_numpy(), index=hits.index)
        .groupby(hits["_episode"])
        .any()
    )

    cases = pd.DataFrame(
        {
            "disease": case_definition.name,
            "beneficiary_id": first["beneficiary_id"],
            "case_anchor_date": anchor_dates,
            "anchor_claim_id": first["claim_id"],
            "anchor_claim_type": first["claim_type"],
            "anchored_inpatient": anchored_inpatient,
            "n_claims": grouped.size(),
            "last_claim_date": grouped["service_date"].max(),
            "claim_ids": grouped["claim_id"].agg(list),
        }
    )
    for col in GEOGRAPHY_COLUMNS:
        cases[col] = first[col]
    cases = cases.reset_index(drop=True)
    cases.insert(0, "case_id", [f"{case_definition.name}-{i + 1}" for i in range(len(cases))])
    return cases[list(CASE_COLUMNS)]


def _empty_cases(claims: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({c: pd.Series(dtype=object) for c in CASE_COLUMNS})
    out["case_anchor_date"] = pd.Series(dtype="datetime64[ns]")
    out["last_claim_date"] = pd.Series(dtype="datetime64[ns]")
    out["n_claims"] = pd.Series(dtype="int64")
    out["anchored_inpatient"] = pd.Series(dtype=bool)
    return out
