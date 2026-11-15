"""Shared fixtures. All data here is synthetic: either from
epiclaims.synthetic or hand-built with SYNTH- identifiers. Real CMS data must
never appear in this repository."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

import epiclaims as ec


def make_claims(rows):
    """Build a canonical claims table from compact tuples:
    (beneficiary_id, service_date, claim_type, codes[, discharge_date[, zip]])."""
    records = []
    for k, r in enumerate(rows):
        bene, date, ctype, codes, *rest = r
        discharge = rest[0] if len(rest) > 0 else None
        zip_ = rest[1] if len(rest) > 1 else "48101"
        records.append(
            {
                "beneficiary_id": f"SYNTH-{bene}",
                "claim_id": f"SYNTH-C{k:04d}",
                "service_date": pd.Timestamp(date),
                "discharge_date": pd.Timestamp(discharge) if discharge else pd.NaT,
                "claim_type": ctype,
                "diag_codes": list(codes),
                "state": "MI",
                "county": "MI-001",
                "zip": zip_,
            }
        )
    return pd.DataFrame.from_records(records)


@pytest.fixture
def claims_factory():
    return make_claims


@pytest.fixture(scope="session")
def synth():
    return ec.synthetic.generate_synthetic_data(2000, seed=42)
