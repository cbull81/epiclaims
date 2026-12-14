"""Adapter for the CMS *Synthetic* Medicare Claims PUF (2023 release).

CMS publishes a fully synthetic dataset (generated with Synthea by MITRE):
"Synthetic Medicare Enrollment, Fee-for-Service Claims, and Prescription Drug
Event". It covers 8,671 synthetic beneficiaries with claims from February 2015
to March 2023. It is public, contains no real beneficiaries, and needs no DUA,
which makes it a realistic end-to-end test bed for epiclaims.

    https://data.cms.gov/collection/synthetic-medicare-enrollment-fee-for-service-claims-and-prescription-drug-event

Usage::

    from epiclaims.adapters import download_cms_synthetic_puf, read_cms_synthetic_puf

    folder = download_cms_synthetic_puf("data/synthetic_cms")   # ~52 MB, once
    data = read_cms_synthetic_puf(folder)

How it differs from :func:`~epiclaims.adapters.read_cms_rif`
--------------------------------------------------------------
The files follow CCW RIF column names but are not the real research extracts:

* **Files.** Pipe-delimited ``beneficiary_<year>.csv`` (2015-2025), plus FFS
  ``inpatient.csv``, ``outpatient.csv`` and ``carrier.csv``. Inpatient is the
  FFS inpatient claims file, not MedPAR. Inpatient claims use the admission
  date (``CLM_ADMSN_DT``, falling back to ``CLM_FROM_DT``) and the discharge
  date (``NCH_BENE_DSCHRG_DT``, falling back to ``CLM_THRU_DT``).
* **Line rows.** A claim can span several rows (one per line item); these are
  collapsed to one row per ``CLM_ID``. Carrier line diagnoses
  (``LINE_ICD_DGNS_CD``) are appended after the claim-level codes.
* **Dates** are text such as ``25-Mar-2015``.
* **ICD-10 throughout.** All codes are ICD-10-CM, including claims before
  1 Oct 2015, so the real-data ICD-10 cutoff is off by default
  (``icd10_cutoff=False``).
* **Geography** comes from the beneficiary file for the claim's calendar year,
  because claims carry only *provider* state and ZIP. ``STATE_CODE`` is an SSA
  state code. ``COUNTY_CD`` holds the full 5-digit SSA state+county code with
  the leading zero dropped (e.g. ``2020`` = state ``02``, county ``020``). It is
  normalized to the same ``"<state>-<county>"`` form as the RIF adapter. About
  0.1% of rows carry a county from a neighboring state; their county is set to
  missing, with a warning.
* **No deaths in the PUF.** CMS exported only beneficiaries alive at the end of
  the simulation, so ``BENE_DEATH_DT`` is always empty. ``outcomes`` is then
  ``None`` (mortality reported as unavailable), not "nobody died".

Raw Synthea output
------------------
The same reader accepts the ``output/bfd/`` folder of a local Synthea run
(``--exporter.bfd.export=true``; tested with v3.4.0). Its beneficiary files use
the raw BFD names (``BENE_COUNTY_CD``, ``BENE_ZIP_CD``, ``DEATH_DT``) and can
repeat a beneficiary within a year. Synthea includes people who die by
default, so these runs do produce an ``outcomes`` table.
* **Disease content.** Synthea has a COVID-19 module but no influenza,
  chlamydia or salmonellosis claims, so only ``diseases.COVID19`` yields cases.

CMS warns that the files have "very limited inferential research value". Use
them to exercise the pipeline, not to draw conclusions.
"""

from __future__ import annotations

import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Sequence

import pandas as pd

from ..schema import INPATIENT, CanonicalData
from .base import combine_claims
from .cms_rif import (
    ICD10_EFFECTIVE,
    OUTPATIENT,
    RIFLayoutError,
    _build_outcomes,
    _diag_lists,
    _fill_geography,
    _zip5,
)

CARRIER = "carrier"

_BASE = "https://data.cms.gov/sites/default/files/2023-04"
#: Download URLs listed on the data.cms.gov collection page (as of the 2023 release).
SYNTHETIC_PUF_URLS = {
    "beneficiary.zip": f"{_BASE}/250e6ca0-3515-4767-957c-5528bfcee75c/All%20Beneficiary%20Years.zip",
    "ffs_claims.zip": f"{_BASE}/f67c2406-4413-4ace-817d-b170cbdd0a3e/All%20FFS%20Claims.zip",
}

_DATE_FORMAT = "%d-%b-%Y"
_CLAIM_FILES = ("inpatient", "outpatient", "carrier")


def download_cms_synthetic_puf(directory: str | Path, *, overwrite: bool = False) -> Path:
    """Download and unzip the beneficiary and FFS claims files (~52 MB zipped,
    ~0.9 GB unzipped) into ``directory/raw``. Returns that folder.

    Keep the folder out of version control: the data are public but large.
    """
    raw = Path(directory) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in SYNTHETIC_PUF_URLS.items():
        target = raw / name
        if overwrite or not target.exists():
            urllib.request.urlretrieve(url, target)  # noqa: S310 (fixed https URLs)
        with zipfile.ZipFile(target) as zf:
            for member in zf.namelist():
                if overwrite or not (raw / member).exists():
                    zf.extract(member, raw)
    return raw


def _read(path: Path, usecols=None, chunksize=None):
    return pd.read_csv(
        path, sep="|", dtype=str, usecols=usecols, chunksize=chunksize, keep_default_na=False, na_values=[""]
    )


def _dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.str.strip(), format=_DATE_FORMAT, errors="coerce")


def _header(path: Path) -> list[str]:
    return list(_read(path, chunksize=1).get_chunk().columns)


def _dx_cols(columns: Sequence[str]) -> list[str]:
    numbered = sorted(
        (int(c[len("ICD_DGNS_CD"):]), c) for c in columns if c.startswith("ICD_DGNS_CD") and c[11:].isdigit()
    )
    return ["PRNCPAL_DGNS_CD", *[c for _, c in numbered]]


def _institutional(path: Path, claim_type: str, prefix: str) -> pd.DataFrame:
    cols = _header(path)
    dx = _dx_cols(cols)
    date_cols = ["CLM_FROM_DT", "CLM_THRU_DT"]
    if claim_type == INPATIENT:
        date_cols += ["CLM_ADMSN_DT", "NCH_BENE_DSCHRG_DT"]
    missing = [c for c in ["BENE_ID", "CLM_ID", *date_cols, *dx] if c not in cols]
    if missing:
        raise RIFLayoutError(f"{path.name}: missing column(s) {missing}")
    df = _read(path, usecols=["BENE_ID", "CLM_ID", *date_cols, *dx]).drop_duplicates("CLM_ID")
    if claim_type == INPATIENT:
        service = _dates(df["CLM_ADMSN_DT"]).fillna(_dates(df["CLM_FROM_DT"]))
        discharge = _dates(df["NCH_BENE_DSCHRG_DT"]).fillna(_dates(df["CLM_THRU_DT"]))
    else:
        service, discharge = _dates(df["CLM_FROM_DT"]), pd.Series(pd.NaT, index=df.index)
    return pd.DataFrame(
        {
            "beneficiary_id": df["BENE_ID"].astype("string").to_numpy(),
            "claim_id": (prefix + df["CLM_ID"]).astype("string").to_numpy(),
            "service_date": service.to_numpy(),
            "discharge_date": discharge.to_numpy(),
            "claim_type": claim_type,
            "diag_codes": _diag_lists(df, dx),
        }
    )


def _carrier(path: Path, chunksize: int = 1_000_000) -> pd.DataFrame:
    cols = _header(path)
    dx = _dx_cols(cols)
    line = ["LINE_ICD_DGNS_CD"] if "LINE_ICD_DGNS_CD" in cols else []
    heads, lines = [], []
    for chunk in _read(path, usecols=["BENE_ID", "CLM_ID", "CLM_FROM_DT", *dx, *line], chunksize=chunksize):
        heads.append(chunk.drop_duplicates("CLM_ID")[["BENE_ID", "CLM_ID", "CLM_FROM_DT", *dx]])
        if line:
            lines.append(chunk[["CLM_ID", *line]].dropna())
    head = pd.concat(heads, ignore_index=True).drop_duplicates("CLM_ID")
    codes = _diag_lists(head, dx)
    if line:
        extra = pd.concat(lines, ignore_index=True).drop_duplicates()
        extra_by_claim = extra.groupby("CLM_ID", sort=False)["LINE_ICD_DGNS_CD"].agg(list)
        codes = [
            c + [x for x in extra_by_claim.get(cid, []) if x not in c] for c, cid in zip(codes, head["CLM_ID"])
        ]
    return pd.DataFrame(
        {
            "beneficiary_id": head["BENE_ID"].astype("string").to_numpy(),
            "claim_id": ("CAR-" + head["CLM_ID"]).astype("string").to_numpy(),
            "service_date": _dates(head["CLM_FROM_DT"]).to_numpy(),
            "discharge_date": pd.NaT,
            "claim_type": CARRIER,
            "diag_codes": codes,
        }
    )


#: Beneficiary columns: CCW names (CMS PUF) first, then raw Synthea BFD names.
_BENE_ALIASES = {
    "county": ("COUNTY_CD", "BENE_COUNTY_CD"),
    "zip": ("ZIP_CD", "BENE_ZIP_CD"),
    "death": ("BENE_DEATH_DT", "DEATH_DT"),
}


def _pick(columns: Sequence[str], field: str, file: str) -> str:
    for name in _BENE_ALIASES[field]:
        if name in columns:
            return name
    raise RIFLayoutError(f"{file}: none of {_BENE_ALIASES[field]} found")


def _beneficiaries(raw: Path) -> pd.DataFrame:
    files = sorted(raw.glob("beneficiary_*.csv"))
    if not files:
        raise FileNotFoundError(f"no beneficiary_<year>.csv files in {raw}")
    parts, bad_county = [], 0
    for f in files:
        year = int(f.stem.split("_")[1])
        cols = _header(f)
        county_col, zip_col, death_col = (_pick(cols, k, f.name) for k in ("county", "zip", "death"))
        b = _read(f, usecols=["BENE_ID", "STATE_CODE", county_col, zip_col, death_col])
        # Synthea's raw export can repeat a beneficiary within a year (INSERT/UPDATE rows)
        b = b.drop_duplicates("BENE_ID", keep="last").reset_index(drop=True)
        state = b["STATE_CODE"].astype("string").str.strip().str.zfill(2)
        full = b[county_col].astype("string").str.strip().str.zfill(5)
        mismatch = full.notna() & (full.str[:2] != state)
        if mismatch.mean() > 0.25:
            raise RIFLayoutError(f"{f.name}: {county_col} is not a 5-digit SSA state+county code")
        bad_county += int(mismatch.sum())
        parts.append(
            pd.DataFrame(
                {
                    "beneficiary_id": b["BENE_ID"].astype("string"),
                    "rif_year": year,
                    "zip": _zip5(b[zip_col]),
                    "state": state,
                    "county": (state + "-" + full.str[2:]).mask(mismatch),
                    "date_of_death": _dates(b[death_col].fillna("")),
                }
            )
        )
    if bad_county:
        warnings.warn(
            f"{bad_county} beneficiary-year rows have a COUNTY_CD from a different state than "
            "STATE_CODE (a simulation artifact); their county is set to missing",
            UserWarning,
            stacklevel=3,
        )
    return pd.concat(parts, ignore_index=True)


def read_cms_synthetic_puf(
    directory: str | Path,
    *,
    claim_files: Sequence[str] = _CLAIM_FILES,
    icd10_cutoff: bool = False,
) -> CanonicalData:
    """Read the CMS synthetic PUF into canonical tables.

    Parameters
    ----------
    directory
        Folder with the unzipped files (or its parent containing ``raw/``), as
        produced by :func:`download_cms_synthetic_puf`.
    claim_files
        Which claim files to load: any of ``"inpatient"``, ``"outpatient"``,
        ``"carrier"``. Carrier is the largest (~465 MB); skip it for speed.
    icd10_cutoff
        Drop claims before 1 Oct 2015, as for real RIFs. Off by default because
        the synthetic codes are ICD-10 throughout.

    Returns
    -------
    CanonicalData
        Claims carry ``rif_year`` (service calendar year) and ``source_file``.
        ``outcomes`` is ``None`` when no beneficiary has a death date (as in
        the 2023 PUF); otherwise it holds ``date_of_death``.
    """
    raw = Path(directory)
    if not any(raw.glob("beneficiary_*.csv")) and (raw / "raw").is_dir():
        raw = raw / "raw"
    unknown = sorted(set(claim_files) - set(_CLAIM_FILES))
    if unknown or not claim_files:
        raise ValueError(f"claim_files must be a non-empty subset of {_CLAIM_FILES}; got {list(claim_files)}")

    readers = {
        "inpatient": lambda p: _institutional(p, INPATIENT, "IP-"),
        "outpatient": lambda p: _institutional(p, OUTPATIENT, "OP-"),
        "carrier": _carrier,
    }
    parts, sources = [], []
    for name in claim_files:
        path = raw / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        part = readers[name](path)
        part = part[part["service_date"].notna()]
        if icd10_cutoff:
            coding = part["discharge_date"].fillna(part["service_date"])
            part = part[coding >= ICD10_EFFECTIVE]
        part = part.assign(state=pd.NA, county=pd.NA, zip=pd.NA, rif_year=part["service_date"].dt.year)
        parts.append(part.reset_index(drop=True))
        sources.append(name)
    claims = combine_claims(*parts, sources=sources)

    benes = _beneficiaries(raw)
    claims = _fill_geography(claims, benes)
    # The 2023 CMS PUF has no deaths (alive-only export): report mortality as
    # unknown rather than "nobody died". Synthea runs that include deaths get outcomes.
    outcomes = _build_outcomes(benes) if benes["date_of_death"].notna().any() else None
    return CanonicalData(claims=claims, chronic_conditions=None, outcomes=outcomes).validate()


__all__ = [
    "CARRIER",
    "SYNTHETIC_PUF_URLS",
    "download_cms_synthetic_puf",
    "read_cms_synthetic_puf",
]
