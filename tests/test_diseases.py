import pytest

import epiclaims as ec
from epiclaims.diseases import BUILTIN_DISEASES

DISCLAIMER = "not a certified clinical product"

CASES = {
    # disease: (codes that must match, neighbouring codes that must not)
    "influenza": (["J09X1", "J1000", "J111", "J1189"], ["J129", "J189", "J069"]),
    "covid19": (["U071"], ["U070", "U099", "B9729"]),
    "chlamydia": (["A5600", "A562", "A564", "A55"], ["A740", "A5400", "A70"]),
    "salmonellosis": (["A020", "A021", "A0221", "A029"], ["A0100", "A011", "A030"]),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_builtin_code_matching(name, claims_factory):
    hits, misses = CASES[name]
    rows = [("A", "2022-01-01", "carrier", [c]) for c in hits + misses]
    result = BUILTIN_DISEASES[name].matcher.match(claims_factory(rows)).tolist()
    assert result == [True] * len(hits) + [False] * len(misses)


@pytest.mark.parametrize("name", sorted(CASES))
def test_builtin_documentation(name):
    d = BUILTIN_DISEASES[name]
    assert DISCLAIMER in d.description
    assert "ndc.services.cdc.gov" in d.source
    assert d.needs_review is None
    assert d.matcher.claim_types is None
    assert d.matcher.diagnosis_position == "any"


def test_cited_windows():
    assert ec.diseases.COVID19.reinfection_window_days == 90
    assert ec.diseases.CHLAMYDIA.reinfection_window_days == 30
    assert ec.diseases.SALMONELLOSIS.reinfection_window_days == 365
    assert ec.diseases.INFLUENZA.reinfection_window_days == 30


@pytest.mark.parametrize("d", [ec.diseases.CHLAMYDIA, ec.diseases.SALMONELLOSIS])
def test_no_immunity_disclaimer(d):
    assert "no lasting immunity" in d.description
    assert "NOT an immunity period" in d.description or "NOT an" in d.description


def test_influenza_cites_novel_flu_rule_and_caveat():
    assert "24-ID-09" in ec.diseases.INFLUENZA.source
    assert "extrapolation" in ec.diseases.INFLUENZA.description
