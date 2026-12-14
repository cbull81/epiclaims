"""CMS synthetic PUF adapter, tested on tiny hand-made files in the PUF layout.

The real PUF is never needed (or downloaded) by the test suite.
"""

import warnings

import pandas as pd
import pytest

import epiclaims as ec
from epiclaims.adapters import read_cms_synthetic_puf
from epiclaims.adapters.cms_rif import RIFLayoutError

BENE_COLS = ["BENE_ID", "STATE_CODE", "COUNTY_CD", "ZIP_CD", "BENE_BIRTH_DT", "BENE_DEATH_DT"]


def _write(path, columns, rows):
    pd.DataFrame(rows, columns=columns).to_csv(path, sep="|", index=False)


@pytest.fixture
def puf(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    # bene A in Alabama (SSA 01, county 500 stored as "1500"); bene B with a cross-state county
    for year in (2020, 2021):
        _write(
            raw / f"beneficiary_{year}.csv",
            BENE_COLS,
            [
                ["-1", "01", "1500", "361090000", "01-Jan-1950", ""],
                ["-2", "16", "14890", "52761", "01-Jan-1945", ""],
                ["-3", "05", "5200", "90001", "01-Jan-1940", ""],
                ["-4", "05", "5200", "90001", "01-Jan-1940", ""],
            ],
        )
    dx = [f"ICD_DGNS_CD{i}" for i in range(1, 4)]
    ip_cols = ["BENE_ID", "CLM_ID", "CLM_FROM_DT", "CLM_THRU_DT", "CLM_ADMSN_DT", "NCH_BENE_DSCHRG_DT", "PRNCPAL_DGNS_CD", *dx]
    _write(
        raw / "inpatient.csv",
        ip_cols,
        [  # two line rows for one claim
            ["-1", "-100", "03-Dec-2020", "08-Dec-2020", "02-Dec-2020", "08-Dec-2020", "U071", "J9601", "E119", ""],
            ["-1", "-100", "03-Dec-2020", "08-Dec-2020", "02-Dec-2020", "08-Dec-2020", "U071", "J9601", "E119", ""],
        ],
    )
    op_cols = ["BENE_ID", "CLM_ID", "CLM_FROM_DT", "CLM_THRU_DT", "PRNCPAL_DGNS_CD", *dx]
    _write(
        raw / "outpatient.csv",
        op_cols,
        [
            ["-1", "-200", "28-Nov-2020", "28-Nov-2020", "U071", "", "", ""],
            ["-2", "-201", "15-Jan-2021", "15-Jan-2021", "I10", "E119", "", ""],
        ],
    )
    car_cols = ["BENE_ID", "CLM_ID", "CLM_FROM_DT", "PRNCPAL_DGNS_CD", *dx, "LINE_ICD_DGNS_CD"]
    _write(
        raw / "carrier.csv",
        car_cols,
        [
            ["-2", "-300", "10-Mar-2021", "R05", "", "", "", "R05"],
            ["-2", "-300", "10-Mar-2021", "R05", "", "", "", "U071"],
        ],
    )
    return tmp_path


def _read(path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return read_cms_synthetic_puf(path, **kw)


def test_reads_all_claim_files(puf):
    data = _read(puf)
    c = data.claims.set_index("claim_id")
    assert sorted(c.index) == ["CAR--300", "IP--100", "OP--200", "OP--201"]  # line rows collapsed
    ip = c.loc["IP--100"]
    assert ip.claim_type == "inpatient"
    assert ip.service_date == pd.Timestamp("2020-12-02")  # admission date
    assert ip.discharge_date == pd.Timestamp("2020-12-08")
    assert list(ip.diag_codes) == ["U071", "J9601", "E119"]
    assert list(c.loc["CAR--300", "diag_codes"]) == ["R05", "U071"]  # line dx appended
    assert data.outcomes is None and data.chronic_conditions is None


def test_geography_from_beneficiary_file(puf):
    with pytest.warns(UserWarning, match="different state"):
        data = read_cms_synthetic_puf(puf / "raw")
    c = data.claims.set_index("claim_id")
    assert (c.loc["OP--200", ["state", "county", "zip"]] == ["01", "01-500", "36109"]).all()
    assert c.loc["OP--201", "state"] == "16" and pd.isna(c.loc["OP--201", "county"])


def test_claim_file_selection_and_cutoff(puf):
    data = _read(puf, claim_files=["outpatient"])
    assert set(data.claims.claim_type) == {"outpatient"}
    with pytest.raises(ValueError, match="claim_files"):
        _read(puf, claim_files=["medpar"])
    assert len(_read(puf, icd10_cutoff=True).claims) == 4  # all after Oct 2015


def test_rejects_wrong_layout(puf):
    _write(puf / "raw" / "outpatient.csv", ["BENE_ID", "CLM_ID"], [["-1", "-9"]])
    with pytest.raises(RIFLayoutError, match="missing column"):
        _read(puf, claim_files=["outpatient"])


def test_pipeline_runs_on_puf_layout(puf):
    data = _read(puf)
    cases = ec.build_episodes(data.claims, ec.diseases.COVID19)
    # bene -1: OP 28 Nov + IP 2 Dec = one case; bene -2: carrier U071 = one case
    assert len(cases) == 2
    a = cases.set_index("beneficiary_id").loc["-1"]
    assert a.case_anchor_date == pd.Timestamp("2020-11-28") and a.n_claims == 2


def test_raw_synthea_beneficiary_names_and_deaths(puf):
    raw = puf / "raw"
    for f in raw.glob("beneficiary_*.csv"):
        f.unlink()
    cols = ["DML_IND", "BENE_ID", "STATE_CODE", "BENE_COUNTY_CD", "BENE_ZIP_CD", "DEATH_DT"]
    _write(
        raw / "beneficiary_2020.csv",
        cols,
        [
            ["INSERT", "-1", "01", "1500", "36109", ""],
            ["UPDATE", "-1", "01", "1500", "36109", ""],  # repeated beneficiary row
            ["INSERT", "-2", "16", "16010", "52761", "20-Mar-2021"],
        ],
    )
    _write(raw / "beneficiary_2021.csv", cols, [["INSERT", "-2", "16", "16010", "52761", "20-Mar-2021"]])
    data = read_cms_synthetic_puf(raw)
    assert len(data.claims) == 4  # no duplication from repeated beneficiary rows
    assert data.claims.set_index("claim_id").loc["OP--201", "county"] == "16-010"
    dod = data.outcomes.set_index("beneficiary_id")["date_of_death"]
    assert dod["-2"] == pd.Timestamp("2021-03-20") and pd.isna(dod["-1"])
