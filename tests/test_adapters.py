"""Adapter tests. RIF-shaped frames below use the documented column names
with entirely fake SYNTH- values; no real CMS data."""

import warnings

import pandas as pd
import pytest

import epiclaims as ec
from epiclaims.adapters import combine_claims
from epiclaims.adapters.cms_rif import RIFLayoutError, read_cms_rif
from epiclaims.adapters.cms_rif_layouts import (
    CCW_VERSIONS,
    ICD10_YEARS,
    RIF_LAYOUTS,
    ccw_version_for_year,
    get_layout,
)
from epiclaims.schema import SchemaError


def test_combine_claims(claims_factory):
    a = claims_factory([("A", "2022-01-01", "inpatient", ["A020"], "2022-01-03")])
    b = claims_factory([("A", "2022-01-02", "carrier", ["A020"])])
    b["claim_id"] = "SYNTH-carrier-1"
    out = combine_claims(a, b, sources=["medpar", "carrier"])
    assert len(out) == 2 and out.source_file.tolist() == ["medpar", "carrier"]


def test_combine_claims_rejects_id_collision(claims_factory):
    a = claims_factory([("A", "2022-01-01", "carrier", ["A020"])])
    with pytest.raises(SchemaError):
        combine_claims(a, a.copy())


# --- layouts -------------------------------------------------------------------


def test_layouts_cover_icd10_years_only():
    assert ICD10_YEARS == tuple(range(2015, 2022))
    for file in RIF_LAYOUTS:
        assert set(RIF_LAYOUTS[file]) == set(ICD10_YEARS)
    with pytest.raises(KeyError, match="no medpar layout for 2014"):
        get_layout("medpar", 2014)
    for y in ICD10_YEARS:
        mbsf = get_layout("mbsf", y)
        assert (mbsf["state"], mbsf["county"], mbsf["death_date"]) == ("STATE_CODE", "COUNTY_CD", "BENE_DEATH_DT")
    assert "op_revenue" not in RIF_LAYOUTS


# --- fake RIF-shaped inputs --------------------------------------------------------


def _medpar(year=2019):
    return pd.DataFrame(
        {
            "BENE_ID": ["SYNTH-1", "SYNTH-2"],
            "MEDPAR_ID": ["M1", "M2"],
            "ADMSN_DT": pd.to_datetime([f"{year}-01-10", f"{year}-03-01"]),
            "DSCHRG_DT": pd.to_datetime([f"{year}-01-15", f"{year}-03-04"]),
            "BENE_DEATH_DT": pd.to_datetime([f"{year}-02-01", None]),
            "ADMTG_DGNS_CD": ["R05", "R509"],
            "DGNS_1_CD": ["J1100", "A419"],
            "DGNS_2_CD": ["I10", "A020"],
            "DGNS_10_CD": ["E119", None],  # numeric ordering, not lexical
            "DGNS_3_CD": [None, "  "],
            "DGNS_VRSN_CD_1": ["0", "0"],
        }
    )


def _op(year=2019):
    return pd.DataFrame(
        {
            "BENE_ID": ["SYNTH-1", "SYNTH-3"],
            "CLM_ID": ["C1", "C2"],
            "CLM_FROM_DT": pd.to_datetime([f"{year}-01-05", f"{year}-06-01"]),
            "PRNCPAL_DGNS_CD": ["J111", "A5600"],
            "ICD_DGNS_CD1": ["J111", "A5600"],  # duplicate of principal is dropped
            "ICD_DGNS_CD2": ["I10", None],
            "BENE_MLG_CNTCT_ZIP_CD": ["481011234", "02134"],
            "BENE_STATE_CD": ["23", "22"],
        }
    )


def _mbsf(year=2019, death_1=None):
    return pd.DataFrame(
        {
            "BENE_ID": ["SYNTH-1", "SYNTH-2", "SYNTH-3"],
            "STATE_CODE": ["23", "22", "36"],
            "COUNTY_CD": ["160", "070", "010"],
            "ZIP_CD": [48101, 2134, 43001],
            "BENE_DEATH_DT": pd.to_datetime([death_1 or f"{year}-02-01", None, None]),
        }
    )


def _mbsf_2015():
    return pd.DataFrame(
        {
            "BENE_ID": ["SYNTH-1", "SYNTH-2"],
            "STATE_CODE": ["23", "36"],
            "COUNTY_CD": ["160", "010"],
            "ZIP_CD": ["48101", "43001"],
            "BENE_DEATH_DT": pd.to_datetime(["2015-12-20", None]),
        }
    )


def _read(**kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        data = read_cms_rif(**kw)
    return data, [str(x.message) for x in w]


def test_claims_translation():
    data, _ = _read(medpar={2019: _medpar()}, op_claims={2019: _op()}, mbsf={2019: _mbsf()})
    c = data.claims.set_index("claim_id")
    assert set(c.index) == {"MEDPAR-M1", "MEDPAR-M2", "OP-C1", "OP-C2"}
    assert c.loc["MEDPAR-M1", "claim_type"] == "inpatient"
    assert c.loc["MEDPAR-M1", "service_date"] == pd.Timestamp("2019-01-10")  # admission date
    assert c.loc["MEDPAR-M1", "diag_codes"] == ["J1100", "I10", "E119"]  # 1, 2, 10; blanks dropped
    assert c.loc["MEDPAR-M2", "diag_codes"] == ["A419", "A020"]  # admitting dx excluded
    assert c.loc["OP-C1", "claim_type"] == "outpatient"
    assert c.loc["OP-C1", "diag_codes"] == ["J111", "I10"]  # principal first, no repeat
    assert c.loc["OP-C1", "zip"] == "48101"  # 9-digit ZIP cut to 5
    assert c.loc["OP-C1", "state"] == "23"


def test_inpatient_geography_from_mbsf_and_numeric_zip_padding():
    data, _ = _read(medpar={2019: _medpar()}, op_claims={2019: _op()}, mbsf={2019: _mbsf()})
    c = data.claims.set_index("claim_id")
    assert c.loc["MEDPAR-M1", "zip"] == "48101"
    assert c.loc["MEDPAR-M2", "zip"] == "02134"  # leading zero restored


def test_admitting_dx_opt_in():
    data, _ = _read(medpar={2019: _medpar()}, include_admitting_dx=True, mbsf={2019: _mbsf()})
    assert data.claims.set_index("claim_id").loc["MEDPAR-M1", "diag_codes"][0] == "R05"


def test_pre_icd10_claims_dropped_by_cms_transition_rule():
    medpar = pd.DataFrame(
        {
            "BENE_ID": ["SYNTH-1", "SYNTH-2"],
            "MEDPAR_ID": ["M1", "M2"],
            "ADMSN_DT": pd.to_datetime(["2015-09-25", "2015-09-01"]),
            "DSCHRG_DT": pd.to_datetime(["2015-10-02", "2015-09-05"]),  # first spans the cutover
            "BENE_DEATH_DT": pd.NaT,
            "DGNS_1_CD": ["J1100", "4870"],
        }
    )
    op = _op(2015)
    op["CLM_FROM_DT"] = pd.to_datetime(["2015-09-30", "2015-10-01"])
    data, _ = _read(medpar={2015: medpar}, op_claims={2015: op}, mbsf={2015: _mbsf_2015()})
    assert set(data.claims.claim_id) == {"MEDPAR-M1", "OP-C2"}


def test_2015_mbsf_state_county_and_death():
    data, warns = _read(medpar={2015: _medpar(2015)}, mbsf={2015: _mbsf_2015()})
    c = data.claims.set_index("claim_id")
    # MedPAR 2015 rows here are Jan/Mar -> ICD-9 era -> dropped
    assert c.empty
    op = _op(2015)
    op["CLM_FROM_DT"] = pd.to_datetime(["2015-11-01", "2015-12-01"])
    data, warns = _read(op_claims={2015: op}, mbsf={2015: _mbsf_2015()})
    o = data.outcomes.set_index("beneficiary_id").date_of_death
    assert o["SYNTH-1"] == pd.Timestamp("2015-12-20")


def test_county_qualified_by_state():
    op = _op(2015)
    op["CLM_FROM_DT"] = pd.to_datetime(["2015-11-01", "2015-12-01"])
    op["BENE_MLG_CNTCT_ZIP_CD"] = None  # force MBSF fill
    data, _ = _read(op_claims={2015: op}, mbsf={2015: _mbsf_2015()})
    c = data.claims.set_index("claim_id")
    assert c.loc["OP-C1", "county"] == "23-160"


def test_death_dates_from_mbsf_latest_year_wins():
    data, warns = _read(
        op_claims={2019: _op()},
        mbsf={2018: _mbsf(2018, death_1="2019-02-03"), 2019: _mbsf(2019, death_1="2019-02-01")},
    )
    assert not warns
    o = data.outcomes.set_index("beneficiary_id").date_of_death
    assert o["SYNTH-1"] == pd.Timestamp("2019-02-01")
    assert pd.isna(o["SYNTH-3"])


def test_mbsf_missing_documented_column_is_an_error():
    with pytest.raises(RIFLayoutError, match="BENE_DEATH_DT"):
        read_cms_rif(op_claims={2019: _op()}, mbsf={2019: _mbsf().drop(columns="BENE_DEATH_DT")})


def test_ssa_codes_passed_through_and_county_from_mbsf():
    data, _ = _read(op_claims={2019: _op()}, mbsf={2019: _mbsf()})
    c = data.claims.set_index("claim_id")
    assert c.loc["OP-C1", "state"] == "23"  # SSA code, not "MI"
    assert c.loc["OP-C1", "county"] == "23-160"


def test_no_mbsf_means_no_outcomes():
    data, warns = _read(medpar={2019: _medpar()}, op_claims={2019: _op()})
    assert data.outcomes is None
    assert any("No MBSF" in w for w in warns)


def test_case_insensitive_columns():
    op = _op()
    op.columns = [c.lower() for c in op.columns]
    assert "clm_from_dt" in op.columns
    data, _ = _read(op_claims={2019: op})
    assert len(data.claims) == 2


def test_missing_documented_column_is_a_clear_error():
    with pytest.raises(RIFLayoutError, match="CLM_FROM_DT"):
        read_cms_rif(op_claims={2019: _op().drop(columns="CLM_FROM_DT")})
    with pytest.raises(RIFLayoutError, match="no diagnosis columns"):
        read_cms_rif(medpar={2019: _medpar().filter(regex="^(?!DGNS_)")})


def test_undocumented_year_rejected():
    with pytest.raises(KeyError, match="2022"):
        read_cms_rif(op_claims={2022: _op(2022)})


def test_numeric_dates_rejected():
    op = _op()
    op["CLM_FROM_DT"] = 21500
    with pytest.raises(TypeError, match="numeric"):
        read_cms_rif(op_claims={2019: op})


def _ccw(version, dates):
    """Fake CCW file: all *_EVER columns of a version, NaT except `dates`."""
    cols = CCW_VERSIONS[version]
    df = pd.DataFrame({"BENE_ID": ["SYNTH-1", "SYNTH-3"]})
    for c in cols:
        df[c] = pd.to_datetime([dates.get(c, (None, None))[0], dates.get(c, (None, None))[1]])
    df[cols and next(iter(cols)).replace("_EVER", "")] = [3, 2]  # 0-3 coded indicator, must be ignored
    return df


def test_ccw_version_by_year():
    assert ccw_version_for_year(2015) == ccw_version_for_year(2016) == "cc27"
    assert ccw_version_for_year(2017) == ccw_version_for_year(2021) == "cc30"
    assert len(CCW_VERSIONS["cc27"]) == 27 and len(CCW_VERSIONS["cc30"]) == 30


def test_ccw_columns_and_periods():
    ccw = {
        2015: _ccw("cc27", {"DIABETES_EVER": ("2014-01-01", None)}),
        2016: _ccw("cc27", {"DIABETES_EVER": ("2010-01-01", None), "HYPERT_EVER": ("2012-05-01", None)}),
        2019: _ccw("cc30", {"DIABETES_EVER": ("2016-01-01", "2018-03-01"), "HTN_EVER": ("2016-02-01", None)}),
    }
    data, _ = _read(op_claims={2019: _op()}, ccw=ccw)
    cc = data.chronic_conditions.set_index("beneficiary_id")
    assert cc.loc["SYNTH-1", "cc27_diabetes"] == pd.Timestamp("2010-01-01")  # latest year wins
    assert cc.loc["SYNTH-1", "cc30_diabetes"] == pd.Timestamp("2016-01-01")
    p = data.chronic_condition_periods
    assert p["diabetes"] == [("cc27_diabetes", None, "2016-12-31"), ("cc30_diabetes", "2017-01-01", None)]
    assert p["htn"] == [("cc27_hypert", None, "2016-12-31"), ("cc30_htn", "2017-01-01", None)]
    assert "hypert" not in p
    assert p["hf"] == [("cc27_chf", None, "2016-12-31"), ("cc30_hf", "2017-01-01", None)]
    assert p["alzh_demen"] == [("cc27_alzh_demen", None, "2016-12-31")]
    assert p["pneumo"] == [("cc30_pneumo", "2017-01-01", None)]
    both = [k for k, v in p.items() if len(v) == 2]
    assert len(both) == 21 + 5 and len(p) == 26 + 1 + 4


def test_ccw_era_switch_through_add_comorbidities():
    ccw = {
        2016: _ccw("cc27", {"HYPERT_EVER": ("2012-05-01", None), "DIABETES_EVER": (None, "2016-01-01")}),
        2019: _ccw("cc30", {"HTN_EVER": ("2016-02-01", None), "DIABETES_EVER": (None, "2018-06-01")}),
    }
    op = _op(2019)
    op["CLM_FROM_DT"] = pd.to_datetime(["2016-12-20", "2019-01-05"])
    op["PRNCPAL_DGNS_CD"] = op["ICD_DGNS_CD1"] = ["J111", "J111"]
    data, _ = _read(op_claims={2019: op}, ccw=ccw)
    cases = ec.build_episodes(data.claims, ec.diseases.INFLUENZA)
    out = ec.add_comorbidities(
        cases, data.claims, data.chronic_conditions,
        chronic_condition_periods=data.chronic_condition_periods,
    ).set_index("beneficiary_id")
    # SYNTH-1 anchored 2016-12-20 -> 27-condition era: HYPERT_EVER feeds merged htn
    assert out.loc["SYNTH-1", "comorb_ccw_htn"] == True  # noqa: E712
    assert pd.isna(out.loc["SYNTH-1", "comorb_ccw_pneumo"])  # not measured before 2017
    assert "comorb_ccw_hypert" not in out
    # SYNTH-3 anchored 2019-01-05 -> 30-condition era
    assert pd.isna(out.loc["SYNTH-3", "comorb_ccw_alzh_demen"])
    assert out.loc["SYNTH-3", "comorb_ccw_diabetes"] == True  # noqa: E712  (2018-06-01 < anchor)
    assert out.loc["SYNTH-3", "comorb_ccw_htn"] == False  # noqa: E712
    assert out.attrs["comorbidity_source"] == "chronic_conditions"


def test_ccw_wrong_version_for_year_is_explained():
    with pytest.raises(RIFLayoutError, match="looks like a cc30 file"):
        read_cms_rif(op_claims={2019: _op()}, ccw={2016: _ccw("cc30", {})})
    with pytest.raises(RIFLayoutError, match="looks like a cc27 file"):
        read_cms_rif(op_claims={2019: _op()}, ccw={2018: _ccw("cc27", {})})


def test_ccw_condition_subset_and_unknown():
    data, _ = _read(op_claims={2019: _op()}, ccw={2019: _ccw("cc30", {})}, ccw_conditions=["HTN", "diabetes"])
    assert list(data.chronic_conditions.columns) == ["beneficiary_id", "cc30_diabetes", "cc30_htn"]
    with pytest.raises(RIFLayoutError, match="unknown CCW"):
        read_cms_rif(op_claims={2019: _op()}, ccw={2019: _ccw("cc30", {})}, ccw_conditions=["nope"])


def test_end_to_end_through_core_engine():
    data, _ = _read(medpar={2019: _medpar()}, op_claims={2019: _op()}, mbsf={2019: _mbsf()})
    flu = ec.build_episodes(data.claims, ec.diseases.INFLUENZA)
    # OP J111 on 2019-01-05 anchors; MedPAR J1100 admission 2019-01-10 joins the same case
    assert len(flu) == 1 and flu.n_claims.iloc[0] == 2
    assert flu.anchor_claim_type.iloc[0] == "outpatient"
    out = ec.add_complications(flu, data.claims, outcomes=data.outcomes, followup_days=30)
    assert out.compl_inpatient_escalation.iloc[0]
    assert out.compl_death.iloc[0]  # died 2019-02-01, 27 days after anchor
