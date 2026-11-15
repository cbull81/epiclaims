import pandas as pd
import pytest

from epiclaims import CodeMatcher
from epiclaims.matcher import any_match_in_window


def test_prefix_and_exact_codes(claims_factory):
    claims = claims_factory(
        [
            ("A", "2022-01-01", "carrier", ["J1100"]),
            ("A", "2022-01-02", "carrier", ["J12"]),
            ("A", "2022-01-03", "carrier", ["I10", "J09X2"]),
        ]
    )
    m = CodeMatcher(["J09", "J10", "J11"])
    assert m.match(claims).tolist() == [True, False, True]


def test_dotted_codes_normalized_on_both_sides(claims_factory):
    claims = claims_factory([("A", "2022-01-01", "carrier", ["j11.00"])])
    assert CodeMatcher(["J11.0"]).match(claims).all()


def test_full_code_does_not_match_sibling(claims_factory):
    claims = claims_factory(
        [("A", "2022-01-01", "carrier", ["U071"]), ("A", "2022-01-02", "carrier", ["U070"])]
    )
    assert CodeMatcher(["U071"]).match(claims).tolist() == [True, False]


def test_primary_position_only(claims_factory):
    claims = claims_factory(
        [("A", "2022-01-01", "carrier", ["I10", "A020"]), ("A", "2022-01-02", "carrier", ["A020"])]
    )
    assert CodeMatcher(["A02"], diagnosis_position="primary").match(claims).tolist() == [False, True]
    assert CodeMatcher(["A02"]).match(claims).tolist() == [True, True]


def test_claim_type_restriction(claims_factory):
    claims = claims_factory(
        [("A", "2022-01-01", "carrier", ["A020"]), ("A", "2022-01-02", "inpatient", ["A020"])]
    )
    assert CodeMatcher(["A02"], claim_types=["inpatient"]).match(claims).tolist() == [False, True]


def test_empty_diag_list_never_matches(claims_factory):
    claims = claims_factory([("A", "2022-01-01", "carrier", [])])
    assert not CodeMatcher(["A02"]).match(claims).any()


@pytest.mark.parametrize("bad", [[], [""], "J11"])
def test_invalid_prefixes(bad):
    with pytest.raises((ValueError, TypeError)):
        CodeMatcher(bad)


def test_window_endpoints():
    cases = pd.DataFrame({"beneficiary_id": ["B"], "case_anchor_date": [pd.Timestamp("2022-06-01")]})
    ev = lambda d: pd.DataFrame({"beneficiary_id": ["B"], "service_date": [pd.Timestamp(d)]})  # noqa: E731
    kw = dict(start_days=0, end_days=10, include_start=False, include_end=True)
    assert not any_match_in_window(cases, ev("2022-06-01"), **kw).iloc[0]
    assert any_match_in_window(cases, ev("2022-06-11"), **kw).iloc[0]
    assert not any_match_in_window(cases, ev("2022-06-12"), **kw).iloc[0]
    other = pd.DataFrame({"beneficiary_id": ["X"], "service_date": [pd.Timestamp("2022-06-05")]})
    assert not any_match_in_window(cases, other, **kw).iloc[0]
