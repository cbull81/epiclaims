# Adapters and CMS RIFs

An adapter is any callable that reads a source format and returns
`ec.CanonicalData(claims, chronic_conditions=None, outcomes=None)`. The core engine never
depends on adapters. `epiclaims.adapters.combine_claims()` stacks per-file claims tables (for
example, inpatient stays plus physician line items) before episode construction, and checks
that claim IDs don't collide across files.

| Adapter | Source |
|---|---|
| `read_cms_rif` | Real CMS RIF extracts (MedPAR, Outpatient, MBSF, CCW), 2015–2021 |
| `read_cms_synthetic_puf` | The public CMS synthetic claims PUF, or raw Synthea output; see [Demo datasets](demo-datasets.md) |

## CMS RIF adapter

`read_cms_rif` translates MedPAR, Outpatient (OP) claims and MBSF extracts for **2015–2021**
(the ICD-10 era) using documented per-year layouts. Load each file in whatever format your
extract uses, then pass DataFrames keyed by file year:

```python
import pandas as pd
from epiclaims.adapters import read_cms_rif

data = read_cms_rif(
    medpar={2019: pd.read_sas("medpar_2019.sas7bdat")},
    op_claims={2019: pd.read_sas("op_claims_2019.sas7bdat")},
    mbsf={2019: pd.read_sas("mbsf_2019.sas7bdat")},      # optional
    ccw={2016: cc27_2016, 2019: chronic30_2019},         # optional
)
```

Column-name matching is case-insensitive.

### How the files are translated

- **Claim types.** MedPAR stays become `inpatient` claims, anchored on the admission date. OP
  claims become `outpatient` claims. Claim IDs are prefixed `MEDPAR-` / `OP-`.
- **Diagnosis order.** MedPAR uses `DGNS_1_CD`, `DGNS_2_CD`, … OP uses `PRNCPAL_DGNS_CD`
  first, then `ICD_DGNS_CD1`, … The MedPAR admitting diagnosis is excluded unless
  `include_admitting_dx=True`, because it is a reason for admission, not a confirmed
  diagnosis.
- **ICD-10 only.** Claims before 1 October 2015 are dropped using the CMS transition rule:
  discharge date for inpatient stays, date of service for outpatient claims.
- **Geography.** OP claims carry the beneficiary's ZIP and state. MedPAR stays take geography
  from the same year's MBSF, and county always comes from the MBSF. ZIPs are cut to 5 digits.
  State and county are **SSA codes**, not postal or FIPS codes. County is stored as
  `"<state>-<county>"` because SSA county codes are only unique within a state.
- **Death dates** come from MBSF `BENE_DEATH_DT`. When several years are supplied, the latest
  year's value is used. Without an MBSF, `outcomes` is `None`.

### CCW chronic conditions

Pass the 27-condition CC file for reference years before 2017 and the 30-condition CHRONIC
file from 2017 on. Then pass the returned periods to `add_comorbidities`:

```python
cases = ec.add_comorbidities(
    cases, data.claims, data.chronic_conditions,
    chronic_condition_periods=data.chronic_condition_periods,
)
```

- Only the `*_EVER` first-met dates are used, compared against the case anchor date. The
  end-of-year indicators are coded 0–3 (claims criteria × FFS coverage), not booleans, and
  the core rejects such coded columns.
- 26 conditions form one continuous column across 2017. Twenty-one have the same name in both
  versions. Five were renamed 1-to-1 and are merged under the 30-condition name: `hypert`→`htn`,
  `hyperl`→`hlp`, `hyperp`→`bph`, `hypoth`→`hypthyrd`, `chf`→`hf`. Definitions changed in 2017,
  so expect a possible discontinuity. `chf`→`hf` also broadens the condition, since `hf` adds
  non-ischemic heart disease.
- Version-only conditions are `NA` outside their era. Only in the 27-condition file:
  `alzh_demen`. Only in the 30-condition file: `nonalzh_demen`, `pneumo`, `prknsn`,
  `cancer_urologic`.
- 30-condition `*_EVER` dates start no earlier than 1 January 2016, because those algorithms
  use ICD-10 codes only.

Layouts live in `epiclaims/adapters/cms_rif_layouts.py`. Carrier claims are not supported by
the RIF adapter yet.

## Writing your own adapter

Return validated canonical tables:

```python
def read_my_source(path) -> ec.CanonicalData:
    claims = ...          # columns from the canonical claims table; diag_codes as lists
    outcomes = ...        # beneficiary_id, date_of_death, or None
    return ec.CanonicalData(claims=claims, outcomes=outcomes).validate()
```

`validate()` raises `SchemaError` with a specific message when a column is missing or has the
wrong type.
