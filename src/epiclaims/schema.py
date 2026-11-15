"""Canonical data model (spec Section 4).

The core engine operates **only** on these three canonical tables. All
source-specific logic lives in adapters (:mod:`epiclaims.adapters`).

Claims table (required), one row per claim:

==================  ==========================================================
``beneficiary_id``  opaque beneficiary identifier
``claim_id``        unique per claim
``service_date``    date (admission date for inpatient claims)
``discharge_date``  date, nullable (inpatient only)
``claim_type``      adapter-defined controlled vocabulary, e.g. ``"inpatient"``
``diag_codes``      list of ICD-10-CM codes; position 0 = primary diagnosis
``state``           nullable
``county``          nullable
``zip``             nullable, 5-digit ZIP (finest grain supported)
==================  ==========================================================

Chronic conditions table (optional): one row per beneficiary,
``beneficiary_id`` plus one boolean *or* date column per condition. A date
column is interpreted as the date the condition was first known to be present.
Versioned sources may add a ``chronic_condition_periods`` map saying which
column applies to cases anchored in which date range.

Outcomes table (optional): one row per beneficiary, ``beneficiary_id`` plus
``date_of_death`` (nullable).

Extra columns are allowed and carried through untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

CLAIMS_COLUMNS: tuple[str, ...] = (
    "beneficiary_id",
    "claim_id",
    "service_date",
    "discharge_date",
    "claim_type",
    "diag_codes",
    "state",
    "county",
    "zip",
)
GEOGRAPHY_COLUMNS: tuple[str, ...] = ("state", "county", "zip")
OUTCOMES_COLUMNS: tuple[str, ...] = ("beneficiary_id", "date_of_death")

#: Claim type the core engine treats as inpatient care (inpatient escalation,
#: anchor-setting checks). Adapters must map their inpatient files to this value.
INPATIENT = "inpatient"


class SchemaError(ValueError):
    """Raised when a table does not conform to the canonical schema."""


def normalize_code(code: str) -> str:
    """Normalize an ICD-10-CM code for matching: strip whitespace and any
    decimal point, upper-case.

    Canonical claims store codes without a decimal point (the CMS convention,
    e.g. ``"J1100"``), but matching tolerates dotted input (``"J11.00"``) on
    either side so a stray formatting difference never silently drops a match.
    """
    return str(code).strip().replace(".", "").upper()


def _require(df: pd.DataFrame, cols: tuple[str, ...], table: str) -> None:
    if not isinstance(df, pd.DataFrame):
        raise SchemaError(f"{table} must be a pandas DataFrame, got {type(df).__name__}")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SchemaError(f"{table} is missing required column(s): {missing}")


def validate_claims(claims: pd.DataFrame) -> pd.DataFrame:
    """Validate and coerce a canonical claims table. Returns a copy.

    Dates are coerced to ``datetime64``; ``diag_codes`` must hold list-likes
    (``None``/NaN is treated as an empty list).
    """
    _require(claims, CLAIMS_COLUMNS, "claims")
    out = claims.copy()
    for col in ("service_date", "discharge_date"):
        out[col] = pd.to_datetime(out[col]).dt.normalize()
    if out["service_date"].isna().any():
        raise SchemaError("claims.service_date must not contain missing values")
    if out["claim_id"].duplicated().any():
        dupes = out.loc[out["claim_id"].duplicated(), "claim_id"].head(5).tolist()
        raise SchemaError(f"claims.claim_id must be unique; duplicates e.g. {dupes}")

    def _as_list(v):
        if isinstance(v, (list, tuple)):
            return list(v)
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return []
        if hasattr(v, "tolist"):  # numpy array
            return list(v.tolist())
        raise SchemaError(
            f"claims.diag_codes must contain lists of codes, found {type(v).__name__}: {v!r}"
        )

    out["diag_codes"] = out["diag_codes"].map(_as_list)
    for col in GEOGRAPHY_COLUMNS:
        out[col] = out[col].astype("string")
    out["claim_type"] = out["claim_type"].astype("string")
    return out


def validate_chronic_conditions(chronic: pd.DataFrame) -> pd.DataFrame:
    """Validate a chronic-conditions table (one row per beneficiary)."""
    _require(chronic, ("beneficiary_id",), "chronic_conditions")
    if chronic["beneficiary_id"].duplicated().any():
        raise SchemaError("chronic_conditions must have one row per beneficiary_id")
    if len(chronic.columns) < 2:
        raise SchemaError("chronic_conditions must have at least one condition column")
    return chronic.copy()


def validate_outcomes(outcomes: pd.DataFrame) -> pd.DataFrame:
    """Validate an outcomes table (one row per beneficiary, ``date_of_death``)."""
    _require(outcomes, OUTCOMES_COLUMNS, "outcomes")
    if outcomes["beneficiary_id"].duplicated().any():
        raise SchemaError("outcomes must have one row per beneficiary_id")
    out = outcomes.copy()
    out["date_of_death"] = pd.to_datetime(out["date_of_death"])
    return out


@dataclass
class CanonicalData:
    """The three canonical tables, as produced by an adapter.

    ``chronic_conditions`` and ``outcomes`` are optional; ``None`` means the
    source did not supply them, and downstream steps degrade gracefully.
    """

    claims: pd.DataFrame
    chronic_conditions: pd.DataFrame | None = None
    outcomes: pd.DataFrame | None = None
    #: Optional version map for ``chronic_conditions``, see
    #: :func:`epiclaims.flag_chronic_conditions` (``periods``).
    chronic_condition_periods: dict | None = None

    def validate(self) -> "CanonicalData":
        if self.chronic_condition_periods is not None:
            if self.chronic_conditions is None:
                raise SchemaError("chronic_condition_periods given without chronic_conditions")
            cols = {c for spec in self.chronic_condition_periods.values() for c, _, _ in spec}
            missing = sorted(cols - set(self.chronic_conditions.columns))
            if missing:
                raise SchemaError(f"chronic_condition_periods refers to missing column(s): {missing}")
        return CanonicalData(
            claims=validate_claims(self.claims),
            chronic_conditions=(
                None
                if self.chronic_conditions is None
                else validate_chronic_conditions(self.chronic_conditions)
            ),
            outcomes=None if self.outcomes is None else validate_outcomes(self.outcomes),
            chronic_condition_periods=self.chronic_condition_periods,
        )
