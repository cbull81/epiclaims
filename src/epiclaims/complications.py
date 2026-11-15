"""Complications: outcomes arising **after and because of** a case (spec Section 10).

Three deliberately separate mechanisms, all looking **forward** from the case
anchor date. They draw on different data and fail differently if confused:

1. :func:`flag_code_complications` – diagnosis codes on later claims, via the
   shared :class:`~epiclaims.matcher.CodeMatcher`.
2. :func:`flag_inpatient_escalation` – a care-setting signal from
   ``claim_type``; no diagnosis matching.
3. :func:`flag_mortality` – a date comparison against the optional outcomes
   table; not claims-based at all.

No built-in complication code sets ship in v1; see the README for examples.
"""

from __future__ import annotations

import warnings
from typing import Mapping, Sequence

import pandas as pd

from .definitions import ComplicationDefinition
from .matcher import any_match_in_window, explode_diagnoses
from .schema import INPATIENT, validate_claims, validate_outcomes

COMPLICATION_PREFIX = "compl_"
ESCALATION_COL = f"{COMPLICATION_PREFIX}inpatient_escalation"
DEATH_COL = f"{COMPLICATION_PREFIX}death"


def flag_code_complications(
    cases: pd.DataFrame,
    claims: pd.DataFrame,
    definitions: Mapping[str, ComplicationDefinition],
) -> pd.DataFrame:
    """Add one boolean ``compl_<name>`` column per code-based complication.

    A case is flagged when the beneficiary has a matching claim in
    ``(anchor, anchor + followup_days]`` (or ``[anchor, ...]`` when the
    definition sets ``include_anchor_date=True``). Returns a copy.
    """
    claims = validate_claims(claims)
    diagnoses = explode_diagnoses(claims)
    out = cases.copy()
    for name, definition in definitions.items():
        hits = claims[definition.matcher.match(claims, diagnoses)]
        out[f"{COMPLICATION_PREFIX}{name}"] = any_match_in_window(
            out,
            hits,
            start_days=0,
            end_days=definition.followup_days,
            include_start=definition.include_anchor_date,
            include_end=True,
        )
    return out


def flag_inpatient_escalation(
    cases: pd.DataFrame,
    claims: pd.DataFrame,
    followup_days: int,
    inpatient_types: Sequence[str] = (INPATIENT,),
) -> pd.DataFrame:
    """Add ``compl_inpatient_escalation``: did a case that was **not** already
    inpatient at its anchor date have an inpatient claim with admission
    (``service_date``) in ``(anchor, anchor + followup_days]``?

    "Already inpatient" means the case was anchored on an inpatient claim, or
    the beneficiary had any inpatient stay spanning the anchor date
    (admission <= anchor <= discharge). Such cases are ``False`` by
    definition: escalation is a *transition* into inpatient care.

    Any inpatient claim counts, regardless of diagnosis — this is a
    care-setting signal, not code matching. Returns a copy.
    """
    if followup_days <= 0:
        raise ValueError("followup_days must be > 0")
    claims = validate_claims(claims)
    inpatient = claims[claims["claim_type"].isin(list(inpatient_types)).fillna(False).astype(bool)]
    out = cases.copy()

    later_admission = any_match_in_window(
        out, inpatient, 0, followup_days, include_start=False, include_end=True
    )
    spanning = _inpatient_spanning_anchor(out, inpatient)
    anchored = out["anchored_inpatient"].astype(bool) if "anchored_inpatient" in out else False
    already_inpatient = spanning | anchored
    out[ESCALATION_COL] = later_admission & ~already_inpatient
    return out


def _inpatient_spanning_anchor(cases: pd.DataFrame, inpatient: pd.DataFrame) -> pd.Series:
    result = pd.Series(False, index=cases.index)
    if cases.empty or inpatient.empty:
        return result
    left = cases[["beneficiary_id", "case_anchor_date"]].reset_index(names="_case_idx")
    right = inpatient[["beneficiary_id", "service_date", "discharge_date"]].copy()
    right["discharge_date"] = right["discharge_date"].fillna(right["service_date"])
    pairs = left.merge(right, on="beneficiary_id")
    anchor = pd.to_datetime(pairs["case_anchor_date"])
    inside = (pairs["service_date"] <= anchor) & (anchor <= pairs["discharge_date"])
    result.loc[pairs.loc[inside, "_case_idx"].unique()] = True
    return result


def flag_mortality(
    cases: pd.DataFrame,
    outcomes: pd.DataFrame | None,
    followup_days: int,
) -> pd.DataFrame:
    """Add ``compl_death``: did ``date_of_death`` fall in
    ``[anchor, anchor + followup_days]``?

    Death on the anchor date counts. If ``outcomes`` is ``None`` (no
    denominator/MBSF file supplied), the signal is **unavailable, not an
    error**: ``compl_death`` is filled with ``pd.NA`` (unknown, never
    ``False``), a ``UserWarning`` is emitted, and
    ``attrs["mortality_available"]`` is set to ``False``. Returns a copy.
    """
    if followup_days <= 0:
        raise ValueError("followup_days must be > 0")
    out = cases.copy()
    if outcomes is None:
        warnings.warn(
            "No outcomes table supplied: mortality complication skipped; "
            f"{DEATH_COL} is NA (unknown) for all cases.",
            UserWarning,
            stacklevel=2,
        )
        out[DEATH_COL] = pd.Series(pd.NA, index=out.index, dtype="boolean")
        out.attrs["mortality_available"] = False
        return out
    outcomes = validate_outcomes(outcomes)
    dod = (
        out[["beneficiary_id"]]
        .merge(outcomes[["beneficiary_id", "date_of_death"]], on="beneficiary_id", how="left")
        ["date_of_death"]
        .to_numpy()
    )
    delta = (pd.Series(dod, index=out.index) - pd.to_datetime(out["case_anchor_date"])).dt.days
    out[DEATH_COL] = ((delta >= 0) & (delta <= followup_days)).fillna(False).astype(bool)
    out.attrs["mortality_available"] = True
    return out


def add_complications(
    cases: pd.DataFrame,
    claims: pd.DataFrame,
    *,
    definitions: Mapping[str, ComplicationDefinition] | None = None,
    followup_days: int = 30,
    outcomes: pd.DataFrame | None = None,
    inpatient_escalation: bool = True,
    mortality: bool = True,
) -> pd.DataFrame:
    """Convenience wrapper running the three complication mechanisms.

    ``followup_days`` applies to inpatient escalation and mortality; each
    code-based definition carries its own ``followup_days``. Mortality is
    reported as unavailable (NA, with a warning) when ``outcomes`` is ``None``.
    """
    out = cases
    if definitions:
        out = flag_code_complications(out, claims, definitions)
    if inpatient_escalation:
        out = flag_inpatient_escalation(out, claims, followup_days)
    if mortality:
        out = flag_mortality(out, outcomes, followup_days)
    return out
