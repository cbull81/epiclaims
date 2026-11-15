import warnings

import pytest

import epiclaims as ec
from epiclaims import CaseDefinition, CodeMatcher, build_episodes

SALM = CaseDefinition("salm", CodeMatcher(["A02"]), reinfection_window_days=30)


def test_claims_within_window_collapse_to_one_case(claims_factory):
    claims = claims_factory(
        [
            ("A", "2022-03-01", "carrier", ["A020"]),
            ("A", "2022-03-05", "outpatient", ["A029"]),
            ("A", "2022-03-20", "carrier", ["I10", "A020"]),
        ]
    )
    cases = build_episodes(claims, SALM)
    assert len(cases) == 1
    assert cases.loc[0, "case_anchor_date"].date().isoformat() == "2022-03-01"
    assert cases.loc[0, "n_claims"] == 3


def test_reinfection_window_boundary(claims_factory):
    # day 30 after anchor is inside the window (same case); day 31 is a new case
    same = claims_factory([("A", "2022-01-01", "carrier", ["A020"]), ("A", "2022-01-31", "carrier", ["A020"])])
    new = claims_factory([("A", "2022-01-01", "carrier", ["A020"]), ("A", "2022-02-01", "carrier", ["A020"])])
    assert len(build_episodes(same, SALM)) == 1
    cases = build_episodes(new, SALM)
    assert len(cases) == 2
    assert [d.date().isoformat() for d in cases.case_anchor_date] == ["2022-01-01", "2022-02-01"]


def test_window_is_anchor_relative_not_chained(claims_factory):
    # claims every 20 days: day 40 is >30 from the anchor, so a new case,
    # even though it is only 20 days after the previous claim
    claims = claims_factory(
        [
            ("A", "2022-01-01", "carrier", ["A020"]),
            ("A", "2022-01-21", "carrier", ["A020"]),
            ("A", "2022-02-10", "carrier", ["A020"]),
        ]
    )
    cases = build_episodes(claims, SALM)
    assert cases.n_claims.tolist() == [2, 1]


def test_beneficiaries_are_independent(claims_factory):
    claims = claims_factory([("A", "2022-01-01", "carrier", ["A020"]), ("B", "2022-01-02", "carrier", ["A020"])])
    cases = build_episodes(claims, SALM)
    assert sorted(cases.beneficiary_id) == ["SYNTH-A", "SYNTH-B"]


def test_unsorted_input_and_non_matching_claims(claims_factory):
    claims = claims_factory(
        [
            ("A", "2022-02-15", "carrier", ["A020"]),
            ("A", "2022-01-01", "carrier", ["I10"]),
            ("A", "2022-02-01", "carrier", ["A020"]),
        ]
    )
    cases = build_episodes(claims, SALM)
    assert len(cases) == 1
    assert cases.loc[0, "case_anchor_date"].date().isoformat() == "2022-02-01"


def test_inpatient_preferred_as_anchor_claim_on_tie(claims_factory):
    claims = claims_factory(
        [
            ("A", "2022-01-01", "carrier", ["A020"]),
            ("A", "2022-01-01", "inpatient", ["A021"], "2022-01-05", "48102"),
        ]
    )
    case = build_episodes(claims, SALM).iloc[0]
    assert case.anchor_claim_type == "inpatient"
    assert bool(case.anchored_inpatient)
    assert case.zip == "48102"  # geography comes from the anchor claim
    assert len(case.claim_ids) == 2


def test_no_matches_returns_empty_frame(claims_factory):
    claims = claims_factory([("A", "2022-01-01", "carrier", ["I10"])])
    cases = build_episodes(claims, SALM)
    assert cases.empty
    assert list(cases.columns) == list(ec.episodes.CASE_COLUMNS)


def test_custom_definition_requires_window():
    with pytest.raises(TypeError):
        CaseDefinition("x", CodeMatcher(["A02"]))  # no default window
    with pytest.raises(ValueError):
        CaseDefinition("x", CodeMatcher(["A02"]), reinfection_window_days=0)


def test_needs_review_warns(claims_factory):
    claims = claims_factory([("A", "2022-01-01", "carrier", ["J111"])])
    flagged = CaseDefinition("x", CodeMatcher(["J11"]), 30, needs_review="placeholder window")
    with pytest.warns(UserWarning, match="placeholder"):
        build_episodes(claims, flagged)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for d in ec.diseases.BUILTIN_DISEASES.values():
            build_episodes(claims, d)


def test_on_synthetic_data_every_case_is_unique_and_ordered(synth):
    cases = build_episodes(synth.claims, ec.diseases.COVID19)
    assert cases.case_id.is_unique
    # successive cases for a beneficiary are more than the window apart
    for _, g in cases.groupby("beneficiary_id"):
        gaps = g.case_anchor_date.sort_values().diff().dt.days.dropna()
        assert (gaps > ec.diseases.COVID19.reinfection_window_days).all()
    # every qualifying claim is assigned to exactly one case
    all_ids = [c for ids in cases.claim_ids for c in ids]
    assert len(all_ids) == len(set(all_ids))
    assert len(all_ids) == ec.diseases.COVID19.matcher.match(synth.claims).sum()
