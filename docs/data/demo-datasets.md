# Demo datasets

Real CMS data can't be shared, so `epiclaims` supports three sources of realistic-but-fake
data. None of them is suitable for inference about real populations.

| | Built-in generator | CMS synthetic PUF | Synthea (run locally) |
|---|---|---|---|
| Access | `ec.synthetic` | Public download (~52 MB) | Java simulator (~180 MB jar) |
| People | Any number | 8,671 (2022) | Any number (about 2 min per 1,000) |
| Diseases with cases | All four built-ins | COVID-19 only | COVID-19 only |
| Deaths | Yes | No | Yes |
| Chronic conditions | CCW-style table | None (Elixhauser fallback) | None (Elixhauser fallback) |
| Layout | Canonical tables | CMS RIF columns | CMS RIF columns (raw BFD names) |
| Best for | Seasonal patterns, all features, modeling | A realistic CMS file layout | A larger CMS-layout cohort with deaths |

## Built-in generator

```python
data = ec.synthetic.generate_synthetic_data(n_beneficiaries=5000, seed=0)
```

It returns a Medicare-like cohort with all three canonical tables plus a beneficiary roster,
designed to look epidemiologically plausible: winter influenza, COVID-19 waves, summer
salmonellosis, age-correlated chronic disease, and a Medicare-like claim-type mix. It is
**not** calibrated against real surveillance data.

All output is unmistakably marked: every ID starts with `SYNTH-`, tables carry
`synthetic=True`, and `DataFrame.attrs["synthetic"] = True`.

## CMS synthetic Medicare claims PUF

CMS publishes a fully synthetic, public dataset generated with Synthea by MITRE: the
[Synthetic Medicare Enrollment, Fee-for-Service Claims, and Prescription Drug Event PUF](https://data.cms.gov/collection/synthetic-medicare-enrollment-fee-for-service-claims-and-prescription-drug-event)
(2023 release). It uses CMS RIF column names and needs no DUA.

```python
from epiclaims.adapters import download_cms_synthetic_puf, read_cms_synthetic_puf

folder = download_cms_synthetic_puf("data/synthetic_cms")   # once; keep it out of git
data = read_cms_synthetic_puf(folder)                       # inpatient + outpatient + carrier
cases = ec.build_episodes(data.claims, ec.diseases.COVID19)
cases = cases[cases["case_anchor_date"] >= "2020-04-01"]    # see the COVID-19 note below
```

`examples/cms_synthetic_puf.py` runs the whole pipeline on it.

**Scope.** 514,000 claims (outpatient 403k, carrier 91k, inpatient 21k) from February 2015 to
March 2023; all 50 states plus DC and about 1,600 counties. Only 386 distinct ICD-10 codes
appear, dominated by chronic disease (kidney disease, diabetes, obesity, ischemic heart
disease).

**How the adapter handles the layout:**

- **Claim files.** FFS inpatient (not MedPAR), outpatient and carrier claims. A claim's line
  rows are collapsed into one claim, and carrier line diagnoses are added to it.
- **ICD-10 throughout,** so the 1 October 2015 cutoff is off by default
  (`icd10_cutoff=True` applies it).
- **Geography** comes from the beneficiary file for the claim's year, because claims carry only
  the provider's location. `COUNTY_CD` holds the full SSA state+county code and is normalized
  to `"<state>-<county>"`. About 0.1% of rows have a county from another state; their county
  is set to missing, with a warning.

**Limitations:**

- **No deaths.** Only beneficiaries alive at the end of the simulation were exported, so
  `outcomes` is `None` and `compl_death` is `NA`.
- **COVID-19 only.** There are no influenza, chlamydia or salmonellosis claims.
- **Early "COVID" codes.** U07.1 appears on some claims before April 2020, when the code took
  effect. Synthea maps its clinical codes to ICD-10 by a weighted random choice, and viral
  sepsis or ARDS can come out as U07.1. Restrict COVID-19 analyses to
  `case_anchor_date >= "2020-04-01"`.
- **Small counts.** About 170 COVID-19 cases from April 2020, at most 9 per week. CMS warns
  the data have "very limited inferential research value".

## Synthea, run locally

[Synthea](https://github.com/synthetichealth/synthea) is the open-source simulator behind the
PUF. Its CMS exporter writes the same file layout, so `read_cms_synthetic_puf` reads its
output directly. Unlike the PUF, Synthea keeps people who die, so `outcomes` is populated.

v3.4.0 runs on Java 11; v4 needs Java 17.

```bash
curl -LO https://github.com/synthetichealth/synthea/releases/download/v3.4.0/synthea-with-dependencies.jar
java -Xmx6g -jar synthea-with-dependencies.jar -p 1000 -a 65-95 -s 42 -cs 42 Michigan \
  --exporter.bfd.export=true --exporter.fhir.export=false \
  --exporter.hospital.fhir.export=false --exporter.practitioner.fhir.export=false \
  --exporter.baseDirectory=./synthea_out/
```

`-p` is the number of living people, `-a` the age range, `-s`/`-cs` the seeds, and the last
argument the state. Then:

```python
data = read_cms_synthetic_puf("synthea_out/bfd")
```

A 1,000-person Michigan run took about 2 minutes on a 10-core laptop and wrote about 250 MB.
It produced 1,350 beneficiaries (Synthea adds people who died), 350 of them with death dates,
and 77,000 claims from 2014 to the run date. It had 28 COVID-19 cases.

The adapter accepts Synthea's raw beneficiary column names (`BENE_COUNTY_CD`, `BENE_ZIP_CD`,
`DEATH_DT`) and collapses repeated beneficiary rows within a year. Synthea has no influenza,
chlamydia or salmonellosis modules.
