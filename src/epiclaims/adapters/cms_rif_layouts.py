"""CMS RIF column layouts, by file and year (ICD-10-CM era only).

Transcribed from the project author's extract documentation
(``Column Names for CMS Files in Each Year.xlsx``, sheets MedPAR, MBSF and
OP Claims), restricted to 2015-2021. Earlier years are ICD-9-CM and out of
scope for v1. The author confirmed that the MBSF state, county and death-date
columns, filled in on the sheet only for 2015, use the same names in every
later year. The OP revenue-center file is not used.

``None`` means the author's documentation lists no column for that field in
that year. The adapter then treats the field as unavailable and never guesses
a substitute name.

Numbered diagnosis fields are given as regular expressions with one capture
group for the position number (the sheet writes them with an ``X``
placeholder, e.g. ``DGNS_X_CD``). The adapter discovers how many fields exist
from the actual file header instead of assuming a count.
"""

from __future__ import annotations

ICD10_YEARS: tuple[int, ...] = tuple(range(2015, 2022))

_MEDPAR = {
    "beneficiary_id": "BENE_ID",
    "claim_id": "MEDPAR_ID",
    "admission_date": "ADMSN_DT",
    "discharge_date": "DSCHRG_DT",
    "death_date": "BENE_DEATH_DT",
    "admitting_dx": "ADMTG_DGNS_CD",
    "dx_pattern": r"^DGNS_(\d+)_CD$",  # sheet: DGNS_X_CD
}

_OP_CLAIMS = {
    "beneficiary_id": "BENE_ID",
    "claim_id": "CLM_ID",
    "from_date": "CLM_FROM_DT",
    "principal_dx": "PRNCPAL_DGNS_CD",
    "dx_pattern": r"^ICD_DGNS_CD(\d+)$",  # sheet: ICD_DGNS_CDX
    "zip": "BENE_MLG_CNTCT_ZIP_CD",
    "state": "BENE_STATE_CD",  # SSA state code
}

_MBSF = {
    "beneficiary_id": "BENE_ID",
    "state": "STATE_CODE",  # SSA state code
    "county": "COUNTY_CD",  # SSA county code (unique only within state)
    "zip": "ZIP_CD",
    "death_date": "BENE_DEATH_DT",
}

RIF_LAYOUTS: dict[str, dict[int, dict[str, str | None]]] = {
    "medpar": {y: dict(_MEDPAR) for y in ICD10_YEARS},
    "op_claims": {y: dict(_OP_CLAIMS) for y in ICD10_YEARS},
    "mbsf": {y: dict(_MBSF) for y in ICD10_YEARS},
}


# --- CCW chronic-conditions files -------------------------------------------
#
# Two CCW chronic-condition products exist. The project uses the 27-condition
# file for reference years before 2017 and the 30-condition file from 2017 on
# (the 30-condition file begins with reference year 2017).
#
# Sources:
#   * CCW, "MBSF 27 CCW Chronic Conditions (CC) File Codebook", v1.3, May 2026.
#     *_EVER dates: earliest possible date 1 January 1999.
#   * CCW, "MBSF 30 CCW Chronic Conditions (CHRONIC) File Codebook", v1.0,
#     March 2022. *_EVER dates: earliest possible date 1 January 2016 (the
#     algorithms use ICD-10 codes only).
#
# Only the *_EVER columns are used: "date that beneficiary first met claims
# criteria". They preserve comorbidity time direction (compared with the case
# anchor date) and reflect claims criteria only, not FFS coverage. The base
# end-of-year and *_MID indicators are coded 0-3 (claims criteria x FFS
# coverage) and are measured at year end / July 1, possibly after a case, so
# they are not used.

CCW_FIRST_30_CONDITION_YEAR = 2017

CCW_27_EVER_COLUMNS: dict[str, str] = {  # 27 conditions
    "ALZH_DEMEN_EVER": "Alzheimer's disease and related disorders or senile dementia",
    "ALZH_EVER": "Alzheimer's disease",
    "AMI_EVER": "AMI",
    "ANEMIA_EVER": "anemia",
    "ASTHMA_EVER": "asthma",
    "ATRIAL_FIB_EVER": "atrial fibrillation",
    "CANCER_BREAST_EVER": "female/male breast cancer",
    "CANCER_COLORECTAL_EVER": "colorectal cancer",
    "CANCER_ENDOMETRIAL_EVER": "endometrial cancer",
    "CANCER_LUNG_EVER": "lung cancer",
    "CANCER_PROSTATE_EVER": "prostate cancer",
    "CATARACT_EVER": "cataract",
    "CHF_EVER": "congestive heart failure",
    "CHRONICKIDNEY_EVER": "chronic kidney disease",
    "COPD_EVER": "COPD and bronchiectasis",
    "DEPRESSION_EVER": "depression",
    "DIABETES_EVER": "diabetes",
    "GLAUCOMA_EVER": "glaucoma",
    "HIP_FRACTURE_EVER": "hip/pelvic fracture",
    "HYPERL_EVER": "hyperlipidemia",
    "HYPERP_EVER": "benign prostatic hyperplasia",
    "HYPERT_EVER": "hypertension",
    "HYPOTH_EVER": "acquired hypothyroidism",
    "ISCHEMICHEART_EVER": "ischemic heart disease",
    "OSTEOPOROSIS_EVER": "osteoporosis",
    "RA_OA_EVER": "rheumatoid arthritis/osteoarthritis",
    "STROKE_TIA_EVER": "stroke",
}

CCW_30_EVER_COLUMNS: dict[str, str] = {  # 30 conditions
    "ALZH_EVER": "Alzheimer's disease",
    "AMI_EVER": "AMI",
    "ANEMIA_EVER": "anemia",
    "ASTHMA_EVER": "asthma",
    "ATRIAL_FIB_EVER": "atrial fibrillation and flutter",
    "BPH_EVER": "benign prostatic hyperplasia (BPH)",
    "CANCER_BREAST_EVER": "female/male breast cancer",
    "CANCER_COLORECTAL_EVER": "colorectal cancer",
    "CANCER_ENDOMETRIAL_EVER": "endometrial cancer",
    "CANCER_LUNG_EVER": "lung cancer",
    "CANCER_PROSTATE_EVER": "prostate cancer",
    "CANCER_UROLOGIC_EVER": "urologic cancer (kidney, renal pelvis, and ureter)",
    "CATARACT_EVER": "cataract",
    "CHRONICKIDNEY_EVER": "chronic kidney disease",
    "COPD_EVER": "chronic obstructive pulmonary disease",
    "DEPRESSION_EVER": "depression, bipolar, or other depressive mood disorders",
    "DIABETES_EVER": "diabetes",
    "GLAUCOMA_EVER": "glaucoma",
    "HF_EVER": "heart failure and non-ischemic heart disease",
    "HIP_FRACTURE_EVER": "hip/pelvic fracture",
    "HLP_EVER": "hyperlipidemia",
    "HTN_EVER": "hypertension",
    "HYPTHYRD_EVER": "hypothyroidism",
    "ISCHEMICHEART_EVER": "ischemic heart disease",
    "NONALZH_DEMEN_EVER": "non-Alzheimer's dementia",
    "OSTEOPOROSIS_EVER": "osteoporosis with or without pathological fracture",
    "PNEUMO_EVER": "all-cause pneumonia",
    "PRKNSN_EVER": "Parkinson's disease and secondary parkinsonism",
    "RA_OA_EVER": "rheumatoid arthritis/osteoarthritis",
    "STROKE_TIA_EVER": "stroke/transient ischemic attack",
}

#: 27-condition names renamed 1-to-1 in the 30-condition file. Each pair is
#: merged into one continuous condition under the 30-condition name. Note:
#: ``hf`` ("heart failure and non-ischemic heart disease") is broader than
#: ``chf`` ("congestive heart failure"). ``alzh_demen`` has no 1-to-1
#: counterpart (the 30-condition file splits it into ``alzh`` and
#: ``nonalzh_demen``), so it is not merged.
CCW_27_TO_30_RENAMES: dict[str, str] = {
    "chf": "hf",
    "hyperl": "hlp",
    "hyperp": "bph",
    "hypert": "htn",
    "hypoth": "hypthyrd",
}

CCW_VERSIONS: dict[str, dict[str, str]] = {"cc27": CCW_27_EVER_COLUMNS, "cc30": CCW_30_EVER_COLUMNS}


def ccw_version_for_year(year: int) -> str:
    """``"cc27"`` for reference years before 2017, ``"cc30"`` from 2017."""
    if year not in ICD10_YEARS:
        raise KeyError(
            f"no CCW layout for {year}. Documented ICD-10 years: {min(ICD10_YEARS)}-{max(ICD10_YEARS)}."
        )
    return "cc30" if year >= CCW_FIRST_30_CONDITION_YEAR else "cc27"


def ccw_condition_name(ever_column: str) -> str:
    """Canonical condition name for a CCW *_EVER column, e.g. ``HTN_EVER`` -> ``htn``."""
    return ever_column.upper().removesuffix("_EVER").lower()


def get_layout(file: str, year: int) -> dict[str, str | None]:
    """Layout for one RIF file type and year; raises for unknown years."""
    try:
        by_year = RIF_LAYOUTS[file]
    except KeyError:
        raise KeyError(f"unknown RIF file type {file!r}; known: {sorted(RIF_LAYOUTS)}") from None
    if year not in by_year:
        raise KeyError(
            f"no {file} layout for {year}. Documented ICD-10 years: "
            f"{min(by_year)}-{max(by_year)}. Add the layout to "
            "epiclaims/adapters/cms_rif_layouts.py once confirmed."
        )
    return dict(by_year[year])
