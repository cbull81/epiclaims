"""Comorbidities: conditions present **before** the case anchor date (spec Section 9).

Two sources, chosen automatically by :func:`add_comorbidities`:

1. **Pre-computed chronic-condition flags** (e.g. the CMS CCW table), when the
   adapter supplied a chronic-conditions table. Preferred: already validated.
2. **AHRQ Elixhauser**, derived from claims via the shared
   :class:`~epiclaims.matcher.CodeMatcher`, as the automatic fallback.

Elixhauser source
-----------------
AHRQ Healthcare Cost and Utilization Project (HCUP), *Elixhauser Comorbidity
Software Refined for ICD-10-CM*, **v2027.1** (issued October 2026),
reference file ``CMR-Reference-File-v2027-1.xlsx``, sheet
``DX_to_Comorb_Mapping``:
https://hcup-us.ahrq.gov/toolssoftware/comorbidityicd10/comorbidity_icd10.jsp

The bundled ``data/elixhauser_ahrq_v2027_1.csv`` is that mapping in long form
(4,573 codes → 38 measures). Exclusion hierarchies are taken from AHRQ's
``CMR_Mapping_Program_v2027-1.sas``.

Documented adaptations from AHRQ's record-level software
--------------------------------------------------------
AHRQ's software flags comorbidities from the *secondary* diagnoses of a single
discharge record, using present-on-admission (POA) indicators for 18 measures
to exclude conditions that arose during the stay. ``epiclaims`` instead looks
across **all claims in a lookback window strictly before the anchor date**:

* All diagnosis positions on lookback claims are used (a prior claim's primary
  diagnosis is just as much evidence of a pre-existing condition).
* POA indicators are not needed and not used: every lookback claim precedes
  the anchor date, so time direction does the job POA does in AHRQ's design.
  All 38 measures are therefore assigned.
* Cerebrovascular disease: AHRQ's ``CBVD_POA`` and ``CBVD_SQLA`` code groups
  are merged into a single ``cbvd`` measure (both indicate pre-existing
  cerebrovascular disease when coded before the anchor date).
* AHRQ's neutral-to-POA and POA-dependent exclusions are both applied
  (see :data:`ELIXHAUSER_HIERARCHY`).
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources
from typing import Mapping, Sequence

import pandas as pd

from .definitions import DEFAULT_LOOKBACK_DAYS, ComorbidityDefinition
from .matcher import CodeMatcher, any_match_in_window, explode_diagnoses
from .schema import validate_chronic_conditions, validate_claims

ELIXHAUSER_SOURCE = (
    "AHRQ HCUP Elixhauser Comorbidity Software Refined for ICD-10-CM, v2027.1 "
    "(https://hcup-us.ahrq.gov/toolssoftware/comorbidityicd10/comorbidity_icd10.jsp)"
)

#: AHRQ measure abbreviation -> description (CMR-Reference-File-v2027-1.xlsx,
#: sheet Comorbidity_Measures).
ELIXHAUSER_MEASURES: dict[str, str] = {
    "aids": "Acquired immune deficiency syndrome",
    "alcohol": "Alcohol-related disorders",
    "anemdef": "Anemias due to other nutritional deficiencies",
    "autoimmune": "Autoimmune conditions",
    "bldloss": "Chronic blood loss (iron deficiency)",
    "cancer_leuk": "Leukemia",
    "cancer_lymph": "Lymphoma",
    "cancer_mets": "Metastatic cancer",
    "cancer_nsitu": "Solid tumor without metastasis, in situ",
    "cancer_solid": "Solid tumor without metastasis, malignant",
    "cbvd": "Cerebrovascular disease",
    "coag": "Coagulopathy",
    "dementia": "Dementia",
    "depress": "Depression",
    "diab_cx": "Diabetes with chronic complications",
    "diab_uncx": "Diabetes without chronic complications",
    "drug": "Drug use disorders",
    "hf": "Heart failure",
    "htn_cx": "Hypertension, complicated",
    "htn_uncx": "Hypertension, uncomplicated",
    "liver_mld": "Liver disease, mild",
    "liver_sev": "Liver disease and failure, moderate to severe",
    "lung_chronic": "Chronic pulmonary disease",
    "neuro_movt": "Neurological disorders affecting movement",
    "neuro_oth": "Other neurological disorders",
    "neuro_seiz": "Seizures and epilepsy",
    "obese": "Obesity",
    "paralysis": "Paralysis",
    "perivasc": "Peripheral vascular disease",
    "psychoses": "Psychoses",
    "pulmcirc": "Pulmonary circulation disease",
    "renlfl_mod": "Renal (kidney) failure and disease, moderate",
    "renlfl_sev": "Renal (kidney) failure and disease, severe",
    "thyroid_hypo": "Hypothyroidism",
    "thyroid_oth": "Other thyroid disorders",
    "ulcer_peptic": "Peptic ulcer with bleeding",
    "valve": "Valvular disease",
    "wghtloss": "Weight loss",
}

#: (dominant, suppressed): if the dominant measure is flagged, the suppressed
#: one is set False. From CMR_Mapping_Program_v2027-1.sas.
ELIXHAUSER_HIERARCHY: tuple[tuple[str, str], ...] = (
    ("diab_cx", "diab_uncx"),
    ("htn_cx", "htn_uncx"),
    ("cancer_mets", "cancer_solid"),
    ("cancer_mets", "cancer_nsitu"),
    ("cancer_solid", "cancer_nsitu"),
    ("liver_sev", "liver_mld"),
    ("renlfl_sev", "renlfl_mod"),
)

COMORBIDITY_PREFIX = "comorb_"


@lru_cache(maxsize=1)
def elixhauser_code_map() -> pd.DataFrame:
    """The bundled AHRQ v2027.1 mapping: columns ``code``, ``measure``."""
    path = resources.files("epiclaims").joinpath("data/elixhauser_ahrq_v2027_1.csv")
    with path.open("r") as fh:
        return pd.read_csv(fh, dtype=str)


def elixhauser_definitions(
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> dict[str, ComorbidityDefinition]:
    """One :class:`ComorbidityDefinition` per AHRQ Elixhauser measure, keyed
    ``"elix_<measure>"``."""
    code_map = elixhauser_code_map()
    defs = {}
    for measure, desc in ELIXHAUSER_MEASURES.items():
        codes = code_map.loc[code_map["measure"] == measure, "code"].tolist()
        defs[f"elix_{measure}"] = ComorbidityDefinition(
            name=f"elix_{measure}",
            matcher=CodeMatcher(code_prefixes=codes),
            lookback_days=lookback_days,
            source=ELIXHAUSER_SOURCE,
            description=desc,
        )
    return defs


def flag_comorbidities(
    cases: pd.DataFrame,
    claims: pd.DataFrame,
    definitions: Mapping[str, ComorbidityDefinition],
) -> pd.DataFrame:
    """Add one boolean ``comorb_<name>`` column per definition.

    A case is flagged when the same beneficiary has a matching claim in
    ``[anchor - lookback_days, anchor)`` — strictly before the anchor date.
    Returns a copy of ``cases``.
    """
    claims = validate_claims(claims)
    diagnoses = explode_diagnoses(claims)
    out = cases.copy()
    for name, definition in definitions.items():
        hits = claims[definition.matcher.match(claims, diagnoses)]
        out[f"{COMORBIDITY_PREFIX}{name}"] = any_match_in_window(
            out,
            hits,
            start_days=-definition.lookback_days,
            end_days=0,
            include_start=True,
            include_end=False,
        )
    return out


def flag_elixhauser(
    cases: pd.DataFrame,
    claims: pd.DataFrame,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Add AHRQ Elixhauser flags (``comorb_elix_<measure>``) derived from
    claims, with AHRQ exclusion hierarchies applied, plus
    ``comorb_elix_count`` (number of measures flagged). Returns a copy."""
    out = flag_comorbidities(cases, claims, elixhauser_definitions(lookback_days))
    col = lambda m: f"{COMORBIDITY_PREFIX}elix_{m}"  # noqa: E731
    for dominant, suppressed in ELIXHAUSER_HIERARCHY:
        out.loc[out[col(dominant)], col(suppressed)] = False
    out[f"{COMORBIDITY_PREFIX}elix_count"] = out[[col(m) for m in ELIXHAUSER_MEASURES]].sum(axis=1)
    return out


#: ``{condition: [(source_column, period_start, period_end), ...]}``. Periods are
#: inclusive date bounds (``None`` = open-ended) on the case anchor date.
ConditionPeriods = Mapping[str, Sequence[tuple[str, "str | pd.Timestamp | None", "str | pd.Timestamp | None"]]]


def flag_chronic_conditions(
    cases: pd.DataFrame,
    chronic_conditions: pd.DataFrame,
    columns: list[str] | None = None,
    prefix: str = "ccw_",
    periods: ConditionPeriods | None = None,
) -> pd.DataFrame:
    """Pass pre-computed chronic-condition flags (e.g. CMS CCW) through to cases.

    Without ``periods``, each condition column becomes ``comorb_<prefix><column>``:

    * **date** columns (first date the condition was known present) are
      flagged only if that date is **strictly before** the case anchor date,
      preserving comorbidity time direction;
    * **boolean** or 0/1 columns are passed through as-is. The caller must make
      sure a beneficiary-level flag is not measured after the case. Numeric
      columns with any other values (such as the CCW 0-3 end-of-year codes)
      are rejected, because treating them as booleans would be wrong;
    * beneficiaries absent from the table get ``False``.

    ``periods`` handles versioned sources, where the column to use depends on
    when the case happened (e.g. CCW 27-condition before 2017, 30-condition
    from 2017). It maps each output condition to
    ``[(source_column, period_start, period_end), ...]``. Each case reads the
    source column whose period contains its anchor date. If no period applies,
    the flag is ``NA`` (the condition was not measured in that era), not
    ``False``. Output columns are ``comorb_<prefix><condition>``, nullable
    boolean.

    Returns a copy of ``cases``.
    """
    chronic = validate_chronic_conditions(chronic_conditions)
    if periods is not None:
        columns = sorted({col for spec in periods.values() for col, _, _ in spec})
    else:
        columns = columns or [c for c in chronic.columns if c != "beneficiary_id"]
    missing = [c for c in columns if c not in chronic.columns]
    if missing:
        raise KeyError(f"chronic_conditions is missing column(s): {missing}")
    merged = cases[["beneficiary_id", "case_anchor_date"]].merge(
        chronic[["beneficiary_id", *columns]], on="beneficiary_id", how="left"
    )
    merged.index = cases.index
    anchor = pd.to_datetime(merged["case_anchor_date"])
    flags = {c: _source_flag(merged[c], anchor, c) for c in columns}

    out = cases.copy()
    if periods is None:
        for c in columns:
            out[f"{COMORBIDITY_PREFIX}{prefix}{c}"] = flags[c].astype(bool)
        return out

    for condition, spec in periods.items():
        result = pd.Series(pd.NA, index=cases.index, dtype="boolean")
        for col, start, end in spec:
            in_period = pd.Series(True, index=cases.index)
            if start is not None:
                in_period &= anchor >= pd.Timestamp(start)
            if end is not None:
                in_period &= anchor <= pd.Timestamp(end)
            result = result.mask(in_period & result.isna(), flags[col])
        out[f"{COMORBIDITY_PREFIX}{prefix}{condition}"] = result
    return out


def _source_flag(s: pd.Series, anchor: pd.Series, name: str) -> pd.Series:
    """Boolean per case for one source column (missing beneficiary -> False)."""
    if pd.api.types.is_datetime64_any_dtype(s) or _looks_like_dates(s):
        flag = pd.to_datetime(s) < anchor
    else:
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            bad = set(s.dropna().unique()) - {0, 1}
            if bad:
                raise ValueError(
                    f"chronic-condition column {name!r} has values {sorted(bad)[:5]} besides 0/1. "
                    "Coded indicators (e.g. CCW end-of-year flags coded 0-3) are not booleans; "
                    "use the first-occurrence date columns (e.g. CCW *_EVER) instead."
                )
        flag = s.astype("boolean")
    return flag.fillna(False).astype(bool)


def _looks_like_dates(s: pd.Series) -> bool:
    if s.dtype != object:
        return False
    non_null = s.dropna()
    if non_null.empty:
        return False
    try:
        pd.to_datetime(non_null.head(20))
        return not non_null.head(20).map(lambda v: isinstance(v, (bool, int))).any()
    except (ValueError, TypeError):
        return False


def add_comorbidities(
    cases: pd.DataFrame,
    claims: pd.DataFrame,
    chronic_conditions: pd.DataFrame | None = None,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    chronic_condition_periods: ConditionPeriods | None = None,
) -> pd.DataFrame:
    """Add comorbidity flags, preferring pre-computed chronic conditions.

    If ``chronic_conditions`` is supplied (e.g. a CMS CCW table), its flags are
    used (:func:`flag_chronic_conditions`, with ``chronic_condition_periods``
    for versioned sources). Otherwise Elixhauser is derived
    from claims (:func:`flag_elixhauser`). The fallback is automatic, not an
    error: CCW access is not guaranteed for every user. The source used is
    recorded in ``DataFrame.attrs["comorbidity_source"]``.
    """
    if chronic_conditions is not None:
        out = flag_chronic_conditions(cases, chronic_conditions, periods=chronic_condition_periods)
        out.attrs["comorbidity_source"] = "chronic_conditions"
    else:
        out = flag_elixhauser(cases, claims, lookback_days)
        out.attrs["comorbidity_source"] = "elixhauser"
    return out
