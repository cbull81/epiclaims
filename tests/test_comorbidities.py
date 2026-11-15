import pandas as pd
import pytest

import epiclaims as ec
from epiclaims import CodeMatcher, ComorbidityDefinition

SALM = ec.CaseDefinition("salm", CodeMatcher(["A02"]), reinfection_window_days=30)
ANCHOR = "2022-06-01"


def _cases(claims_factory, prior_rows):
    claims = claims_factory([*prior_rows, ("A", ANCHOR, "carrier", ["A020"])])
    return ec.build_episodes(claims, SALM), claims


def test_lookback_is_strictly_before_anchor(claims_factory):
    dm = {"dm": ComorbidityDefinition("dm", CodeMatcher(["E11"]), lookback_days=365)}
    cases, claims = _cases(claims_factory, [("A", ANCHOR, "carrier", ["E119"])])
    assert not ec.flag_comorbidities(cases, claims, dm).comorb_dm.iloc[0]


@pytest.mark.parametrize("date,expected", [("2021-06-01", True), ("2021-05-31", False), ("2022-05-31", True)])
def test_lookback_boundary(claims_factory, date, expected):
    # 2021-06-01 is exactly 365 days before the anchor (included); 366 excluded
    dm = {"dm": ComorbidityDefinition("dm", CodeMatcher(["E11"]))}
    cases, claims = _cases(claims_factory, [("A", date, "carrier", ["E119"])])
    assert ec.flag_comorbidities(cases, claims, dm).comorb_dm.iloc[0] == expected


def test_later_claim_is_not_a_comorbidity(claims_factory):
    dm = {"dm": ComorbidityDefinition("dm", CodeMatcher(["E11"]))}
    cases, claims = _cases(claims_factory, [("A", "2022-06-10", "carrier", ["E119"])])
    assert not ec.flag_comorbidities(cases, claims, dm).comorb_dm.iloc[0]


def test_elixhauser_measures_and_mapping():
    defs = ec.elixhauser_definitions()
    assert len(defs) == 38 == len(ec.ELIXHAUSER_MEASURES)
    cmap = ec.comorbidities.elixhauser_code_map()
    assert set(cmap.measure) == set(ec.ELIXHAUSER_MEASURES)
    assert cmap.code.nunique() == 4573


def test_elixhauser_flags_and_hierarchy(claims_factory):
    cases, claims = _cases(
        claims_factory,
        [
            ("A", "2022-01-01", "carrier", ["E119", "E1122"]),  # diab uncx + cx
            ("A", "2022-02-01", "carrier", ["I10"]),  # htn uncx
            ("A", "2022-03-01", "carrier", ["C61", "C787"]),  # solid + mets? (C787 mets)
        ],
    )
    out = ec.flag_elixhauser(cases, claims).iloc[0]
    assert out.comorb_elix_diab_cx and not out.comorb_elix_diab_uncx
    assert out.comorb_elix_htn_uncx
    assert out.comorb_elix_cancer_mets and not out.comorb_elix_cancer_solid
    assert out.comorb_elix_count == 3


def test_elixhauser_cbvd_merged(claims_factory):
    cmap = ec.comorbidities.elixhauser_code_map()
    code = cmap.loc[cmap.measure == "cbvd", "code"].iloc[0]
    cases, claims = _cases(claims_factory, [("A", "2022-01-01", "carrier", [code])])
    assert ec.flag_elixhauser(cases, claims).comorb_elix_cbvd.iloc[0]


def test_ccw_date_passthrough_respects_time_direction(claims_factory):
    claims = claims_factory(
        [("A", ANCHOR, "carrier", ["A020"]), ("B", ANCHOR, "carrier", ["A020"]), ("C", ANCHOR, "carrier", ["A020"])]
    )
    cases = ec.build_episodes(claims, SALM)
    ccw = pd.DataFrame(
        {
            "beneficiary_id": ["SYNTH-A", "SYNTH-B"],
            "diabetes": pd.to_datetime(["2020-01-01", "2023-01-01"]),
            "copd": [True, False],
        }
    )
    out = ec.flag_chronic_conditions(cases, ccw).set_index("beneficiary_id")
    assert out.loc["SYNTH-A", "comorb_ccw_diabetes"]
    assert not out.loc["SYNTH-B", "comorb_ccw_diabetes"]  # onset after anchor
    assert not out.loc["SYNTH-C", "comorb_ccw_diabetes"]  # absent from table
    assert out.loc["SYNTH-A", "comorb_ccw_copd"] and not out.loc["SYNTH-B", "comorb_ccw_copd"]


def test_add_comorbidities_prefers_ccw_and_falls_back(synth):
    cases = ec.build_episodes(synth.claims, ec.diseases.COVID19)
    with_ccw = ec.add_comorbidities(cases, synth.claims, synth.chronic_conditions)
    assert with_ccw.attrs["comorbidity_source"] == "chronic_conditions"
    assert any(c.startswith("comorb_ccw_") for c in with_ccw)
    assert not any(c.startswith("comorb_elix_") for c in with_ccw)
    fallback = ec.add_comorbidities(cases, synth.claims, None)
    assert fallback.attrs["comorbidity_source"] == "elixhauser"
    assert "comorb_elix_hf" in fallback


def test_elixhauser_and_ccw_broadly_agree_on_synthetic(synth):
    # same latent conditions drive both; agreement should be well above chance
    cases = ec.build_episodes(synth.claims, ec.diseases.COVID19)
    elix = ec.flag_elixhauser(cases, synth.claims)
    ccw = ec.flag_chronic_conditions(cases, synth.chronic_conditions)
    agree = (elix.comorb_elix_hf == ccw.comorb_ccw_heart_failure).mean()
    assert agree > 0.85


def test_coded_indicator_columns_rejected(claims_factory):
    cases, _ = _cases(claims_factory, [])
    ccw = pd.DataFrame({"beneficiary_id": ["SYNTH-A"], "HTN": [2]})
    with pytest.raises(ValueError, match="0-3"):
        ec.flag_chronic_conditions(cases, ccw)


def test_periods_select_column_by_anchor_date(claims_factory):
    claims = claims_factory([("A", "2016-06-01", "carrier", ["A020"]), ("B", "2018-06-01", "carrier", ["A020"])])
    cases = ec.build_episodes(claims, SALM)
    chronic = pd.DataFrame(
        {
            "beneficiary_id": ["SYNTH-A", "SYNTH-B"],
            "old_dm": pd.to_datetime(["2015-01-01", "2015-01-01"]),
            "new_dm": pd.to_datetime([None, "2019-01-01"]),
        }
    )
    periods = {"dm": [("old_dm", None, "2016-12-31"), ("new_dm", "2017-01-01", None)], "only_old": [("old_dm", None, "2016-12-31")]}
    out = ec.flag_chronic_conditions(cases, chronic, periods=periods).set_index("beneficiary_id")
    assert out.loc["SYNTH-A", "comorb_ccw_dm"] == True  # noqa: E712
    assert out.loc["SYNTH-B", "comorb_ccw_dm"] == False  # noqa: E712  new source, onset after anchor
    assert pd.isna(out.loc["SYNTH-B", "comorb_ccw_only_old"])
    assert str(out["comorb_ccw_dm"].dtype) == "boolean"
