import pandas as pd

import epiclaims as ec
from epiclaims.schema import CLAIMS_COLUMNS


def test_schema_conformance(synth):
    claims = ec.validate_claims(synth.claims)
    assert list(claims.columns[: len(CLAIMS_COLUMNS)]) == list(CLAIMS_COLUMNS)
    ec.validate_chronic_conditions(synth.chronic_conditions)
    ec.validate_outcomes(synth.outcomes)
    assert set(synth.claims.claim_type.unique()) == {"carrier", "outpatient", "inpatient"}
    inpt = synth.claims[synth.claims.claim_type == "inpatient"]
    assert inpt.discharge_date.notna().all() and (inpt.discharge_date >= inpt.service_date).all()
    assert synth.claims[synth.claims.claim_type != "inpatient"].discharge_date.isna().all()
    assert synth.claims.zip.str.fullmatch(r"\d{5}").all()


def test_unmistakably_synthetic(synth):
    for df in (synth.claims, synth.chronic_conditions, synth.outcomes, synth.beneficiaries):
        assert df.attrs["synthetic"] is True
        assert df.beneficiary_id.str.startswith("SYNTH-").all()
    assert synth.claims.claim_id.str.startswith("SYNTH-").all()
    assert synth.claims.synthetic.all() and synth.outcomes.synthetic.all()


def test_reproducible():
    a = ec.synthetic.generate_synthetic_data(200, seed=7)
    b = ec.synthetic.generate_synthetic_data(200, seed=7)
    pd.testing.assert_frame_equal(a.claims, b.claims)


def test_optional_tables():
    d = ec.synthetic.generate_synthetic_data(100, include_chronic_conditions=False, include_outcomes=False)
    assert d.chronic_conditions is None and d.outcomes is None


def test_no_claims_after_death(synth):
    m = synth.claims.merge(synth.outcomes[["beneficiary_id", "date_of_death"]], on="beneficiary_id")
    assert not (m.service_date > m.date_of_death).any()


def test_age_correlated_comorbidity(synth):
    b = synth.beneficiaries.merge(synth.chronic_conditions, on="beneficiary_id")
    old = b.age_at_start >= 80
    assert b.loc[old, "heart_failure"].notna().mean() > 2 * b.loc[~old & (b.age_at_start < 70), "heart_failure"].notna().mean()
