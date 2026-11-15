"""CMS Research Identifiable Files (RIF) adapter (spec Section 8.2).

Translates MedPAR, Outpatient (OP) claims and MBSF extracts into the canonical
tables, using the per-year layouts in
:mod:`epiclaims.adapters.cms_rif_layouts` (2015-2021, ICD-10-CM era).

Usage
-----
Load each file yourself, using whatever matches your extract format
(``pd.read_sas``, ``pd.read_parquet``, ``pd.read_csv``, ...). Then pass the
DataFrames keyed by file year::

    from epiclaims.adapters.cms_rif import read_cms_rif

    data = read_cms_rif(
        medpar={2019: medpar19, 2020: medpar20},
        op_claims={2019: op19, 2020: op20},
        mbsf={2019: mbsf19, 2020: mbsf20},       # optional
        ccw={2016: cc27_16, 2019: chronic30_19}, # optional, see below
    )

Column-name matching is case-insensitive.

What the adapter does
---------------------
* **Claims.** MedPAR stays become ``claim_type="inpatient"``, with the
  admission date as ``service_date``. OP claims become
  ``claim_type="outpatient"``. Both are stacked into one claims table with
  :func:`~epiclaims.adapters.combine_claims`. Claim IDs are prefixed
  ``MEDPAR-`` / ``OP-`` so the two files cannot collide.
* **Diagnosis order.** MedPAR uses ``DGNS_1_CD``, ``DGNS_2_CD``, ... in
  numeric order. OP uses ``PRNCPAL_DGNS_CD`` first, then ``ICD_DGNS_CD1``,
  ``ICD_DGNS_CD2``, ... Exact repeats are dropped. The MedPAR admitting
  diagnosis is a reason for admission, not a confirmed diagnosis, so it is
  excluded unless ``include_admitting_dx=True``.
* **ICD-10 only.** ICD-10-CM took effect on 1 October 2015. Earlier claims are
  dropped using the CMS transition rule: discharge date for inpatient stays,
  date of service for outpatient claims. The version-code columns are not
  needed and not used.
* **Geography.** OP claims carry the beneficiary's mailing ZIP and state. MedPAR
  carries no geography, so inpatient claims (and any OP claim missing a ZIP)
  take ZIP/state/county from the same year's MBSF. ZIPs are cut to 5 digits.
  State and county are **SSA codes**, passed through as stored (not postal
  abbreviations or FIPS). County is stored as ``"<state>-<county>"`` because
  SSA county codes are only unique within a state. OP claims carry no county,
  so it is filled from the MBSF.
* **Outcomes.** ``date_of_death`` comes from the MBSF ``BENE_DEATH_DT``. When
  several years are supplied, the latest year's value is used, since later
  files may correct earlier ones. With no MBSF, ``outcomes`` is ``None`` and
  mortality is reported as unavailable downstream.
* **Chronic conditions (CCW).** Files for reference years before 2017 must be
  the 27-condition CC file; files from 2017 on must be the 30-condition
  CHRONIC file. Only the ``*_EVER`` first-met dates are used (see
  :mod:`~epiclaims.adapters.cms_rif_layouts` for why). Within each version,
  the latest supplied year's value per beneficiary is kept, stored as
  ``cc27_<condition>`` / ``cc30_<condition>`` columns. The returned
  ``chronic_condition_periods`` makes cases anchored before 2017 use the
  27-condition dates and cases from 2017 on use the 30-condition dates.
  Conditions present in both versions form one continuous
  ``comorb_ccw_<condition>`` column: the 21 with the same name, plus five
  renamed 1-to-1 and merged under the 30-condition name (see
  ``CCW_27_TO_30_RENAMES``; ``chf`` -> ``hf`` broadens the definition).
  Definitions changed in 2017, so expect a possible discontinuity. A
  condition that exists in only one version (``alzh_demen``;
  ``nonalzh_demen``, ``pneumo``, ``prknsn``, ``cancer_urologic``) is ``NA``
  for cases in the other era. CCW flags are preferred over Elixhauser
  derivation; without CCW files, Elixhauser is the fallback.

Carrier (physician/supplier) claims are not yet supported. They can be added
once the Carrier extract layout is provided.

Real CMS data must never be committed to this repository.
"""

from __future__ import annotations

import re
import warnings
from typing import Mapping, Sequence

import pandas as pd

from ..schema import INPATIENT, CanonicalData
from .base import combine_claims
from .cms_rif_layouts import (
    CCW_27_TO_30_RENAMES,
    CCW_FIRST_30_CONDITION_YEAR,
    CCW_VERSIONS,
    ccw_condition_name,
    ccw_version_for_year,
    get_layout,
)

ICD10_EFFECTIVE = pd.Timestamp("2015-10-01")
OUTPATIENT = "outpatient"


class RIFLayoutError(KeyError):
    """A RIF DataFrame does not match the documented layout for its year."""


# --- helpers -----------------------------------------------------------------


def _upper_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).upper() for c in out.columns]
    if out.columns.duplicated().any():
        raise RIFLayoutError("column names collide when upper-cased")
    return out


def _col(df: pd.DataFrame, layout: dict, field: str, file: str, year: int, required: bool = True):
    name = layout.get(field)
    if name is None:
        if required:
            raise RIFLayoutError(f"{file} {year}: layout has no column for {field!r}")
        return None
    if name not in df.columns:
        if required:
            raise RIFLayoutError(
                f"{file} {year}: expected column {name!r} ({field}) not found. "
                f"Columns present: {list(df.columns)[:20]}..."
            )
        return None
    return name


def _dx_columns(df: pd.DataFrame, pattern: str, file: str, year: int) -> list[str]:
    rx = re.compile(pattern)
    found = sorted(
        ((int(m.group(1)), c) for c in df.columns if (m := rx.match(c))), key=lambda t: t[0]
    )
    if not found:
        raise RIFLayoutError(f"{file} {year}: no diagnosis columns match {pattern!r}")
    return [c for _, c in found]


def _to_datetime(s: pd.Series, what: str) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.normalize()
    if pd.api.types.is_numeric_dtype(s):
        raise TypeError(
            f"{what} is numeric ({s.dtype}); convert it to dates when loading "
            "(e.g. pd.read_sas converts SAS date-formatted columns automatically)"
        )
    return pd.to_datetime(s.astype("string").str.strip().replace("", pd.NA)).dt.normalize()


def _clean_code_text(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.mask(s == "")


def _zip5(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        # leading zeros were lost when read as numbers: restore to 5 or 9 digits
        digits = s.astype("Int64").astype("string")
        width = digits.str.len().map(lambda n: 5 if pd.isna(n) or n <= 5 else 9)
        digits = pd.Series(
            [d.zfill(w) if not pd.isna(d) else pd.NA for d, w in zip(digits, width)],
            index=s.index,
            dtype="string",
        )
    else:
        digits = _clean_code_text(s)
    z = digits.str[:5]
    return z.where(z.str.fullmatch(r"\d{5}").fillna(False))


def _diag_lists(frame: pd.DataFrame, cols: list[str]) -> list[list[str]]:
    values = [_clean_code_text(frame[c]) for c in cols]
    out = []
    for row in zip(*values):
        seen, codes = set(), []
        for v in row:
            if v is pd.NA or v is None or (isinstance(v, float) and pd.isna(v)):
                continue
            if v not in seen:
                seen.add(v)
                codes.append(str(v))
        out.append(codes)
    return out


# --- per-file translators -------------------------------------------------------


def medpar_to_claims(df: pd.DataFrame, year: int, include_admitting_dx: bool = False) -> pd.DataFrame:
    """One MedPAR year -> canonical claims (``claim_type="inpatient"``),
    ICD-10-era stays only, without geography (filled later from MBSF)."""
    layout = get_layout("medpar", year)
    df = _upper_columns(df)
    c = {f: _col(df, layout, f, "medpar", year) for f in ("beneficiary_id", "claim_id", "admission_date", "discharge_date")}
    dx = _dx_columns(df, layout["dx_pattern"], "medpar", year)
    if include_admitting_dx:
        dx = [_col(df, layout, "admitting_dx", "medpar", year), *dx]
    admit = _to_datetime(df[c["admission_date"]], "MedPAR admission date")
    discharge = _to_datetime(df[c["discharge_date"]], "MedPAR discharge date")
    claims = pd.DataFrame(
        {
            "beneficiary_id": df[c["beneficiary_id"]].astype("string").to_numpy(),
            "claim_id": ("MEDPAR-" + df[c["claim_id"]].astype("string")).to_numpy(),
            "service_date": admit.to_numpy(),
            "discharge_date": discharge.to_numpy(),
            "claim_type": INPATIENT,
            "diag_codes": _diag_lists(df, dx),
            "state": pd.NA,
            "county": pd.NA,
            "zip": pd.NA,
            "rif_year": year,
        }
    )
    coding_date = claims["discharge_date"].fillna(claims["service_date"])
    return claims[coding_date >= ICD10_EFFECTIVE].reset_index(drop=True)


def op_claims_to_claims(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """One OP claims year -> canonical claims (``claim_type="outpatient"``),
    ICD-10-era claims only."""
    layout = get_layout("op_claims", year)
    df = _upper_columns(df)
    c = {f: _col(df, layout, f, "op_claims", year) for f in ("beneficiary_id", "claim_id", "from_date", "principal_dx")}
    dx = [c["principal_dx"], *_dx_columns(df, layout["dx_pattern"], "op_claims", year)]
    zip_col = _col(df, layout, "zip", "op_claims", year)
    state_col = _col(df, layout, "state", "op_claims", year)
    claims = pd.DataFrame(
        {
            "beneficiary_id": df[c["beneficiary_id"]].astype("string").to_numpy(),
            "claim_id": ("OP-" + df[c["claim_id"]].astype("string")).to_numpy(),
            "service_date": _to_datetime(df[c["from_date"]], "OP claim from date").to_numpy(),
            "discharge_date": pd.NaT,
            "claim_type": OUTPATIENT,
            "diag_codes": _diag_lists(df, dx),
            "state": (_clean_code_text(df[state_col]) if state_col else pd.Series(pd.NA, index=df.index)).to_numpy(),
            "county": pd.NA,
            "zip": (_zip5(df[zip_col]) if zip_col else pd.Series(pd.NA, index=df.index)).to_numpy(),
            "rif_year": year,
        }
    )
    return claims[claims["service_date"] >= ICD10_EFFECTIVE].reset_index(drop=True)


def mbsf_to_geography_and_deaths(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """One MBSF year -> beneficiary ``zip``/``state``/``county`` and
    ``date_of_death``."""
    layout = get_layout("mbsf", year)
    df = _upper_columns(df)
    bene = _col(df, layout, "beneficiary_id", "mbsf", year)
    zip_col = _col(df, layout, "zip", "mbsf", year)
    state_col = _col(df, layout, "state", "mbsf", year)
    county_col = _col(df, layout, "county", "mbsf", year)
    death_col = _col(df, layout, "death_date", "mbsf", year)
    state = _clean_code_text(df[state_col]) if state_col else pd.Series(pd.NA, index=df.index, dtype="string")
    county = _clean_code_text(df[county_col]) if county_col else pd.Series(pd.NA, index=df.index, dtype="string")
    out = pd.DataFrame(
        {
            "beneficiary_id": df[bene].astype("string"),
            "rif_year": year,
            "zip": _zip5(df[zip_col]) if zip_col else pd.Series(pd.NA, index=df.index, dtype="string"),
            "state": state,
            "county": (state + "-" + county).where(state.notna() & county.notna()),
            "date_of_death": _to_datetime(df[death_col], "MBSF death date"),
        }
    )
    if out["beneficiary_id"].duplicated().any():
        raise RIFLayoutError(f"mbsf {year}: more than one row per beneficiary")
    return out


# --- top-level adapter -------------------------------------------------------------


def read_cms_rif(
    medpar: Mapping[int, pd.DataFrame] | None = None,
    op_claims: Mapping[int, pd.DataFrame] | None = None,
    mbsf: Mapping[int, pd.DataFrame] | None = None,
    ccw: Mapping[int, pd.DataFrame] | None = None,
    *,
    ccw_conditions: Sequence[str] | None = None,
    include_admitting_dx: bool = False,
) -> CanonicalData:
    """Translate CMS RIF extracts (keyed by file year) into canonical tables.

    Parameters
    ----------
    medpar, op_claims
        ``{year: DataFrame}`` for MedPAR and Outpatient claims. At least one is
        required. Years must be 2015-2021 (documented ICD-10 layouts).
    mbsf
        Optional ``{year: DataFrame}``. Supplies geography for inpatient claims
        and ``date_of_death`` for the outcomes table. Without it,
        ``outcomes`` is ``None`` and inpatient claims have no geography.
    ccw
        Optional ``{reference_year: DataFrame}`` of CCW chronic-condition
        files: the 27-condition CC file for years before 2017, the
        30-condition CHRONIC file from 2017 on.
    ccw_conditions
        Condition names to keep (e.g. ``["diabetes", "htn", "hypert"]``);
        default: all conditions in each version.
    include_admitting_dx
        Also include MedPAR's admitting diagnosis (default False).

    Returns
    -------
    CanonicalData
        Validated canonical tables. Claims carry an extra ``rif_year`` column.
        With CCW files, ``chronic_condition_periods`` is set; pass it to
        :func:`epiclaims.add_comorbidities`.
    """
    medpar, op_claims, mbsf = medpar or {}, op_claims or {}, mbsf or {}
    if not medpar and not op_claims:
        raise ValueError("supply at least one of medpar or op_claims")

    parts, sources = [], []
    for year, df in sorted(medpar.items()):
        parts.append(medpar_to_claims(df, year, include_admitting_dx))
        sources.append(f"medpar_{year}")
    for year, df in sorted(op_claims.items()):
        parts.append(op_claims_to_claims(df, year))
        sources.append(f"op_claims_{year}")
    claims = combine_claims(*parts, sources=sources)

    outcomes = None
    if mbsf:
        bene_year = pd.concat(
            [mbsf_to_geography_and_deaths(df, y) for y, df in sorted(mbsf.items())], ignore_index=True
        )
        claims = _fill_geography(claims, bene_year)
        outcomes = _build_outcomes(bene_year)
    else:
        if medpar:
            warnings.warn(
                "No MBSF supplied: inpatient (MedPAR) claims have no geography, and "
                "the mortality complication will be unavailable.",
                UserWarning,
                stacklevel=2,
            )

    chronic, periods = (None, None)
    if ccw:
        chronic, periods = _build_ccw(ccw, ccw_conditions)

    return CanonicalData(
        claims=claims, chronic_conditions=chronic, outcomes=outcomes, chronic_condition_periods=periods
    ).validate()


def _fill_geography(claims: pd.DataFrame, bene_year: pd.DataFrame) -> pd.DataFrame:
    geo = bene_year[["beneficiary_id", "rif_year", "zip", "state", "county"]].rename(
        columns={"zip": "_zip", "state": "_state", "county": "_county"}
    )
    merged = claims.merge(geo, on=["beneficiary_id", "rif_year"], how="left")
    merged.index = claims.index
    out = claims.copy()
    for col in ("zip", "state", "county"):
        # inpatient claims always take MBSF geography; others only fill gaps
        use_mbsf = (out["claim_type"] == INPATIENT) | out[col].isna()
        out[col] = out[col].astype("string").mask(use_mbsf.fillna(True), merged[f"_{col}"].astype("string"))
    return out


def _build_outcomes(bene_year: pd.DataFrame) -> pd.DataFrame:
    benes = bene_year.sort_values("rif_year", kind="mergesort")
    # latest non-missing death date per beneficiary (later files may correct earlier ones)
    dod = benes.dropna(subset=["date_of_death"]).groupby("beneficiary_id")["date_of_death"].last()
    ids = pd.Series(benes["beneficiary_id"].unique(), dtype="string")
    merged = pd.DataFrame({"beneficiary_id": ids}).merge(
        dod.rename("date_of_death").reset_index(), on="beneficiary_id", how="left"
    )
    merged["date_of_death"] = pd.to_datetime(merged["date_of_death"])
    return merged


def _build_ccw(
    ccw: Mapping[int, pd.DataFrame], keep: Sequence[str] | None
) -> tuple[pd.DataFrame, dict[str, list[tuple[str, str | None, str | None]]]]:
    keep_set = {k.lower() for k in keep} if keep else None
    if keep_set:
        known = {ccw_condition_name(c) for cols in CCW_VERSIONS.values() for c in cols}
        unknown = sorted(keep_set - known)
        if unknown:
            raise RIFLayoutError(f"unknown CCW condition(s): {unknown}")

    by_version: dict[str, list[pd.DataFrame]] = {}
    for year, df in sorted(ccw.items()):
        version = ccw_version_for_year(year)
        df = _upper_columns(df)
        if "BENE_ID" not in df.columns:
            raise RIFLayoutError(f"CCW {year}: no BENE_ID column")
        wanted = [
            c for c in CCW_VERSIONS[version] if keep_set is None or ccw_condition_name(c) in keep_set
        ]
        missing = [c for c in wanted if c not in df.columns]
        if missing:
            other = "cc30" if version == "cc27" else "cc27"
            hint = (
                f" This looks like a {other} file; reference year {year} needs the {version} file."
                if any(c in df.columns for c in CCW_VERSIONS[other] if c not in CCW_VERSIONS[version])
                else ""
            )
            raise RIFLayoutError(f"CCW {year} ({version}): missing column(s) {missing[:6]}.{hint}")
        part = pd.DataFrame({"beneficiary_id": df["BENE_ID"].astype("string"), "_year": year})
        for c in wanted:
            part[f"{version}_{ccw_condition_name(c)}"] = _to_datetime(df[c], f"CCW {year} {c}")
        by_version.setdefault(version, []).append(part)

    tables = []
    for version, parts in by_version.items():
        stacked = pd.concat(parts, ignore_index=True).sort_values("_year", kind="mergesort")
        # latest supplied year's non-missing value per beneficiary and column
        tables.append(stacked.drop(columns="_year").groupby("beneficiary_id", sort=True).last())
    chronic = pd.concat(tables, axis=1).reset_index()

    cutoff_end = f"{CCW_FIRST_30_CONDITION_YEAR - 1}-12-31"
    cutoff_start = f"{CCW_FIRST_30_CONDITION_YEAR}-01-01"
    periods: dict[str, list[tuple[str, str | None, str | None]]] = {}
    for col in chronic.columns.drop("beneficiary_id"):
        version, condition = col.split("_", 1)
        if version == "cc27":
            condition = CCW_27_TO_30_RENAMES.get(condition, condition)
            span = (col, None, cutoff_end)
        else:
            span = (col, cutoff_start, None)
        periods.setdefault(condition, []).append(span)
    return chronic, dict(sorted(periods.items()))
