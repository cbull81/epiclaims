import pandas as pd
import pytest

import epiclaims as ec
from epiclaims import CodeMatcher, ComplicationDefinition

SALM = ec.CaseDefinition("salm", CodeMatcher(["A02"]), reinfection_window_days=30)
SEPSIS = ComplicationDefinition("sepsis", CodeMatcher(["A41"]), followup_days=30)


def _build(claims_factory, rows, anchor_type="carrier"):
    claims = claims_factory([("A", "2022-06-01", anchor_type, ["A020"], "2022-06-04" if anchor_type == "inpatient" else None), *rows])
    return ec.build_episodes(claims, SALM), claims


@pytest.mark.parametrize("date,expected", [("2022-06-01", False), ("2022-06-02", True), ("2022-07-01", True), ("2022-07-02", False), ("2022-05-20", False)])
def test_code_complication_forward_window(claims_factory, date, expected):
    cases, claims = _build(claims_factory, [("A", date, "carrier", ["A419"])])
    out = ec.flag_code_complications(cases, claims, {"sepsis": SEPSIS})
    assert out.compl_sepsis.iloc[0] == expected


def test_code_complication_include_anchor_date(claims_factory):
    claims = claims_factory([("A", "2022-06-01", "carrier", ["A020", "A419"])])
    cases = ec.build_episodes(claims, SALM)
    incl = ComplicationDefinition("sepsis", CodeMatcher(["A41"]), followup_days=30, include_anchor_date=True)
    assert not ec.flag_code_complications(cases, claims, {"s": SEPSIS}).compl_s.iloc[0]
    assert ec.flag_code_complications(cases, claims, {"s": incl}).compl_s.iloc[0]


def test_escalation_outpatient_to_inpatient(claims_factory):
    cases, claims = _build(claims_factory, [("A", "2022-06-05", "inpatient", ["R509"], "2022-06-09")])
    assert ec.flag_inpatient_escalation(cases, claims, 30).compl_inpatient_escalation.iloc[0]


def test_escalation_any_diagnosis_but_only_within_window(claims_factory):
    cases, claims = _build(claims_factory, [("A", "2022-08-01", "inpatient", ["A020"], "2022-08-03")])
    assert not ec.flag_inpatient_escalation(cases, claims, 30).compl_inpatient_escalation.iloc[0]


def test_no_escalation_when_anchored_inpatient(claims_factory):
    cases, claims = _build(claims_factory, [("A", "2022-06-10", "inpatient", ["A020"], "2022-06-12")], anchor_type="inpatient")
    assert not ec.flag_inpatient_escalation(cases, claims, 30).compl_inpatient_escalation.iloc[0]


def test_no_escalation_when_stay_spans_anchor(claims_factory):
    # outpatient-coded anchor during an ongoing (non-qualifying) inpatient stay
    cases, claims = _build(
        claims_factory,
        [("A", "2022-05-30", "inpatient", ["I509"], "2022-06-03"), ("A", "2022-06-20", "inpatient", ["I509"], "2022-06-22")],
    )
    assert not ec.flag_inpatient_escalation(cases, claims, 30).compl_inpatient_escalation.iloc[0]


def test_mortality(claims_factory):
    claims = claims_factory([(b, "2022-06-01", "carrier", ["A020"]) for b in "ABCD"])
    cases = ec.build_episodes(claims, SALM)
    outcomes = pd.DataFrame(
        {
            "beneficiary_id": ["SYNTH-A", "SYNTH-B", "SYNTH-C"],
            "date_of_death": pd.to_datetime(["2022-06-01", "2022-07-01", "2022-07-02"]),
        }
    )
    out = ec.flag_mortality(cases, outcomes, 30).set_index("beneficiary_id").compl_death
    assert out.to_dict() == {"SYNTH-A": True, "SYNTH-B": True, "SYNTH-C": False, "SYNTH-D": False}


def test_mortality_unavailable_is_na_not_false(claims_factory):
    cases, _ = _build(claims_factory, [])
    with pytest.warns(UserWarning, match="mortality"):
        out = ec.flag_mortality(cases, None, 30)
    assert out.compl_death.isna().all()
    assert out.attrs["mortality_available"] is False


def test_add_complications_runs_all_three(synth):
    cases = ec.build_episodes(synth.claims, ec.diseases.COVID19)
    resp = ComplicationDefinition("resp_failure", CodeMatcher(["J96"]), followup_days=30)
    out = ec.add_complications(cases, synth.claims, definitions={"resp_failure": resp}, outcomes=synth.outcomes)
    for col in ("compl_resp_failure", "compl_inpatient_escalation", "compl_death"):
        assert out[col].dtype == bool
        assert 0 < out[col].mean() < 0.5
    # escalation never applies to cases already inpatient at anchor
    assert not (out.compl_inpatient_escalation & out.anchored_inpatient).any()
