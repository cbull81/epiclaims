# epiclaims

**Granular, disclosure-aware disease surveillance from health insurance claims.**

📖 **Documentation:** <https://cbull81.github.io/epiclaims/>

📦 **PyPI:** <https://pypi.org/project/epiclaims/>

Claims data — including CMS Medicare Research Identifiable Files (RIFs) — already supports
standard surveillance: case counts over time at state or county level. `epiclaims` adds the
granularity standard surveillance doesn't provide:

- **Cases, not claims.** One hospitalization can generate a dozen claims; `epiclaims`
  collapses them into one case, while keeping genuine reinfections separate.
- **Comorbidities** (conditions present *before* the case), via AHRQ Elixhauser or
  pre-computed CCW-style flags.
- **Complications** (outcomes arising *after* the case): diagnosis codes, escalation to
  inpatient care, and mortality.
- **Fine geography**, down to ZIP code, stratified arbitrarily alongside comorbidity and
  complication status.
- **Explicit small-cell suppression** for when that granularity is published.

> Checking whether a claim carries a qualifying diagnosis code is a one-line SQL `WHERE`
> clause, and this package doesn't offer it as a standalone feature. `epiclaims` covers the
> parts that are hard to get right ad hoc.

> ⚠️ **Status:** alpha, built as a BIOSTAT 615 course project. Not a certified clinical or
> public-health product.

## Install

```bash
pip install epiclaims
```

Requires Python ≥ 3.10, `pandas`, and `matplotlib`. Model fitting is an optional extra:
`pip install 'epiclaims[models]'`. There is no command-line interface:
`epiclaims` is a library for notebooks and scripts.

## Quickstart (runs on synthetic data)

```python
import epiclaims as ec

data = ec.synthetic.generate_synthetic_data(n_beneficiaries=5000, seed=0)   # FAKE data

cases = ec.build_episodes(data.claims, ec.diseases.COVID19)        # claims -> cases
cases = ec.add_comorbidities(cases, data.claims)                   # Elixhauser (no CCW given)
cases = ec.add_complications(
    cases, data.claims,
    definitions={"resp_failure": ec.ComplicationDefinition(
        "resp_failure", ec.CodeMatcher(["J96"]), followup_days=30)},
    outcomes=data.outcomes,                                        # enables 30-day mortality
)

ts = ec.case_time_series(cases, freq="week", by=["zip", "comorb_elix_hf", "compl_death"])
ec.plot_time_series(ec.case_time_series(cases, freq="month", by="state"))
ec.plot_prevalence(cases, prefix="comorb_elix_")

public = ec.apply_cell_suppression(ts, threshold=11)   # only before external release
```

See [`examples/quickstart.py`](https://github.com/cbull81/epiclaims/blob/main/examples/quickstart.py) for a full script that writes a figure.

## Concepts

| Term | Meaning |
|---|---|
| **Claim** | One row of billing data: beneficiary, date, setting, diagnosis codes, geography. |
| **Case** | One real episode of disease in one beneficiary, reconstructed from ≥ 1 claims. |
| **Anchor date** | Service date (admission date if inpatient) of a case's earliest qualifying claim. Each case is counted on this date in the time series. |
| **Reinfection window** | Days after the anchor date during which further qualifying claims join the *same* case. A qualifying claim beyond it is a **new case**, never merged. |
| **Comorbidity** | Condition present **before** the anchor date (look-back window, default 365 days). |
| **Complication** | Outcome arising **after and because of** the case (follow-up window). |

### One matcher, three directions

Case, comorbidity and complication definitions all wrap the same `CodeMatcher`:

```python
ec.CodeMatcher(
    code_prefixes=["J09", "J10", "J11"],   # ICD-10-CM prefixes (or full codes)
    claim_types=None,                       # e.g. ["inpatient"]; None = any
    diagnosis_position="any",               # or "primary"
)
```

| Wrapper | Time parameter | Window relative to anchor |
|---|---|---|
| `CaseDefinition` | `reinfection_window_days` (**required**, no default) | `[anchor, anchor + w]` = same case |
| `ComorbidityDefinition` | `lookback_days=365` | `[anchor − 365, anchor)` (anchor day excluded) |
| `ComplicationDefinition` | `followup_days` | `(anchor, anchor + f]` (anchor day optional) |

## Canonical data model

The core engine works only on three canonical pandas tables. Source formats are handled by
adapters.

**Claims** (required), one row per claim: `beneficiary_id`, `claim_id`, `service_date`,
`discharge_date`, `claim_type` (the engine treats `"inpatient"` as inpatient care),
`diag_codes` (list of ICD-10-CM codes; position 0 is primary), `state`, `county`, `zip`.
Codes are matched without the decimal point, so both `J11.00` and `J1100` work.

**Chronic conditions** (optional), one row per beneficiary: one boolean or date column per
condition. A date column means "first known present" and is flagged only if it falls before
the anchor date.

**Outcomes** (optional), one row per beneficiary: `date_of_death`.

`ec.synthetic.generate_synthetic_data()` is the executable example of all three.

## Built-in disease definitions

> **Built-in definitions are a documented starting point citing CDC/CSTE guidance, not a
> certified clinical product — review before using for any purpose beyond this course
> project.**

CSTE case definitions use clinical and laboratory criteria, not ICD-10-CM codes. Each
built-in therefore combines two sources:
- an ICD-10-CM code set, checked against the official CMS/NCHS FY2026 code files and scoped
  to the NNDSS condition;
- the CSTE/NNDSS **new-case rule** for the reinfection window.

None of the four restricts claim type or diagnosis position.

| Name | ICD-10-CM | Window | Window source |
|---|---|---|---|
| `COVID19` | `U07.1` (not the `U07` prefix, which includes `U07.0` vaping disorder) | 90 d | CSTE 22-ID-01, COVID-19 2023 case definition: new case if > 90 days since previous |
| `CHLAMYDIA` | `A55`, `A56` | 30 d | CSTE 21-ID-06, *C. trachomatis* 2022 case definition: new case if > 30 days since prior |
| `SALMONELLOSIS` | `A02` (excludes `A01` typhoid/paratyphoid, separate NNDSS conditions since 2019) | 365 d | CSTE 16-ID-03, Salmonellosis 2017 case definition: not a new case within 365 days |
| `INFLUENZA` | `J09`, `J10`, `J11` | 30 d | CSTE 24-ID-09, Novel Influenza A 2024 case definition: new case if > 30 days since onset or first positive specimen ⚠️ |

⚠️ **Influenza caveat.** The 30-day rule comes from the *novel* influenza A definition, which
covers non-seasonal strains such as avian or variant viruses (ICD-10-CM `J09`). Seasonal
influenza has no national case definition with an enumeration rule, so applying 30 days to
`J10`/`J11` is an extrapolation.

**Chlamydia and salmonellosis confer no lasting immunity.** Their window is the CSTE
case-enumeration rule: how long trailing evidence of one infection counts as the same case.
It does not claim immunity. For COVID-19 (and influenza) the window approximates a period of
partial post-infection immunity.

**Custom definitions.** Use the
[CDC NNDSS / CSTE case definitions](https://ndc.services.cdc.gov/) as the authoritative
source, including for the reinfection window, which you must set explicitly:

```python
pertussis = ec.CaseDefinition(
    name="pertussis",
    matcher=ec.CodeMatcher(["A37"]),
    reinfection_window_days=...,   # required: an epidemiological judgment, cite your source
    source="CDC NNDSS ... case definition, CSTE position statement ...",
)
```

## Comorbidities

`ec.add_comorbidities(cases, claims, chronic_conditions=None)` picks the source
automatically:

1. **Chronic-conditions table supplied** (e.g. CMS CCW): those flags are used, as
   `comorb_ccw_<name>`. CMS has already validated them, so they are preferred.
2. **No table**: the package falls back to **AHRQ Elixhauser Comorbidity Software Refined for ICD-10-CM,
   v2027.1** (38 measures), derived from claims as `comorb_elix_<measure>` plus
   `comorb_elix_count`. This fallback is automatic and not an error.

`result.attrs["comorbidity_source"]` records which source was used.

**How `epiclaims` adapts AHRQ's record-level software:**
- AHRQ reads the secondary diagnoses on one discharge record. `epiclaims` reads **all
  diagnosis positions on all claims in the 365 days before the anchor date**.
- AHRQ uses present-on-admission (POA) flags to exclude in-stay conditions. Here, time
  direction does that job: lookback claims all precede the anchor date. So all 38 measures
  are assigned without POA.
- AHRQ's `CBVD_POA` and `CBVD_SQLA` code groups are merged into a single `cbvd` measure.
- AHRQ's exclusion hierarchies are applied (diabetes, hypertension, cancer, liver, renal).

The bundled mapping comes from AHRQ HCUP's
[Elixhauser Comorbidity Software Refined for ICD-10-CM](https://hcup-us.ahrq.gov/toolssoftware/comorbidityicd10/comorbidity_icd10.jsp).

## Complications

Three separate mechanisms, all looking forward from the anchor date:

| Function | Signal | Data |
|---|---|---|
| `flag_code_complications` | Diagnosis codes on claims in `(anchor, anchor + followup]` | claims |
| `flag_inpatient_escalation` | A case that was *not* inpatient at its anchor has an inpatient admission in the window | claims `claim_type` |
| `flag_mortality` | `date_of_death` in `[anchor, anchor + followup]` | outcomes table |

**Mortality without an outcomes table.** The mortality signal is reported as **unavailable**:
`compl_death` is `NA`, never `False`, and a warning is issued. It is not an error.

No complication code sets are built in for v1. Define your own, citing your source, e.g.
`CodeMatcher(["J12", "J13", "J14", "J15", "J16", "J17", "J18"])` for pneumonia after
influenza.

## Time series: counts only

`ec.case_time_series(cases, freq="week" | "day" | "month", by=[...])` counts cases per time
bin. Weeks are MMWR weeks (Sunday–Saturday), with `mmwr_year` and `mmwr_week` columns. Any
columns can be combined in `by`, and zero-count periods are filled in.

**Rates are out of scope.** `epiclaims` returns counts. To get rates, bring your own
enrollment denominator (e.g. person-time from the MBSF) and divide.

## Model fitting (optional)

```bash
pip install 'epiclaims[models]'   # adds numpy, statsmodels
```

`epiclaims.models` fits time-series forecasting models to the count series, and compares them
out of sample. The models are purely statistical, so they apply to any disease regardless of
how it spreads. See [`examples/modeling.py`](https://github.com/cbull81/epiclaims/blob/main/examples/modeling.py).

```python
from epiclaims import models as em

series = em.to_series(ec.case_time_series(cases), where={"state": "23"})  # one stratum

baseline = em.seasonal_naive(series)       # "same week last year" benchmark
arima = em.fit_arima(series)               # ARIMA errors + Fourier seasonality, AIC-selected
arima.forecast(8); arima.fitted(); arima.candidates

results, summary = em.compare_models(
    series,
    {"naive": em.seasonal_naive, "ARIMA": em.fit_arima},
    horizon=4, initial=len(series) - 52, step=2,
)
ec.plot_forecast(series, arima.forecast(8), fitted=arima.fitted())
```

### ARIMA with Fourier seasonality

`fit_arima` uses dynamic harmonic regression:
- `K` Fourier sine/cosine pairs at the annual frequency, with ARIMA(p, d, q) errors, fit on the
  `log1p` scale.
- Seasonal ARIMA with a 52-week period is slow and unstable with only a few seasons of
  data, and the true period (52.18 weeks) isn't a whole number. Fourier terms handle both.
- The differencing order `d` comes from a KPSS test on the deseasonalized series. Then
  `p`, `q` and `K` are chosen by AIC.
- `K = 0` (no seasonality) is always a candidate, so diseases without a seasonal pattern
  are not forced into one.
- Forecasts are back-transformed **medians**, with prediction intervals.

### ARIMAX: holidays, day of week, testing volume

Pass `exog=` (a DataFrame indexed by `period_start`) to add regressors alongside the Fourier
terms. Annual seasonality is already handled by `K`, and the builders cover the rest:

```python
H = em.holiday_regressors(series, steps_ahead=8)              # holiday_thanksgiving, _christmas, _new_years_day
tests = em.bin_regressor(daily_test_counts, series, "tests")   # any dated quantity, binned like the series
X = pd.concat([H, np.log1p(tests)], axis=1)

fit = em.fit_arima(series, exog=X)
fit.exog_effects()     # coef, CI, p-value, and % change in cases per unit of each regressor
fit.forecast(8)        # uses the future rows of X; pass exog= to override
```

| Builder | Use | Notes |
|---|---|---|
| `holiday_regressors` | Weeks or days with fewer visits | Weekly and daily series only; at monthly resolution a holiday duplicates the month's seasonality. `HOLIDAYS` lists the available ones. |
| `day_of_week_regressors` | Weekday/weekend reporting cycle | Daily series only; Monday is the reference. |
| `bin_regressor` | Testing volume or any other dated covariate | `how="sum"` for volumes, `"mean"` for rates. |

- On the `log1p` scale, a coefficient is approximately a log rate ratio. `pct_change` is
  `100·(e^coef − 1)`. Log-transform volume regressors (as above) so that their coefficient is
  an elasticity.
- **Forecasting needs future values of every regressor.** Holidays and day of week are known
  in advance. Testing volume is not: using observed future volume in a backtest is perfect
  foresight and flatters the model, so forecast testing volume separately, or use lagged
  volume.
- Constant or collinear regressors over the fit window raise an error, as do missing rows.

### Out-of-sample evaluation

`backtest` and `compare_models` run rolling-origin evaluation. At each origin, every model is
refit on data up to that week only, then scored on the next `horizon` weeks. Scores:
- MAE and RMSE of the median forecast;
- interval coverage;
- interval width;
- the Gneiting–Raftery interval score, a proper scoring rule.

All models are scored on identical origins. For an honest comparison, choose model orders
inside the forecaster (as `em.fit_arima` does by default), not once on the full series.

## Small-cell suppression is explicit and opt-in

```python
public = ec.apply_cell_suppression(ts, count_col="count", threshold=11)  # 1–10 -> "<11"
```

No aggregation function suppresses automatically. Your own IRB-approved internal analysis
legitimately needs true small counts. Suppress as a deliberate last step before sharing
output outside your DUA.

> ⚠️ **Threshold suppression is a baseline control, not a complete disclosure-avoidance
> solution.** It does **not** perform complementary (secondary) cell suppression: a
> suppressed cell can often be recovered from published totals. It also does not address
> linkage across releases. Follow your DUA (e.g. the CMS cell-size suppression policy) and
> your institution's disclosure review.

## Synthetic data

`ec.synthetic.generate_synthetic_data()` returns a fake, Medicare-like cohort with all three
canonical tables plus a beneficiary roster. It is designed to look epidemiologically
plausible: winter influenza, COVID-19 waves, summer salmonellosis, age-correlated chronic
disease, and a Medicare-like claim-type mix. It is **not** calibrated against real
surveillance data.

All output is unmistakably marked:
- every ID starts with `SYNTH-`;
- tables carry `synthetic=True`;
- `DataFrame.attrs["synthetic"] = True`.

## Data safety

**Real CMS data must never be committed to this repository** — not in tests, fixtures, CI or
notebooks. This is required by CMS DUA restrictions on research-identifiable files. The test
suite runs entirely on synthetic data.

## Adapters

An adapter is any callable that reads a source format and returns
`ec.CanonicalData(claims, chronic_conditions=None, outcomes=None)`. The core never depends on
adapters. `epiclaims.adapters.combine_claims()` stacks per-file claims tables, for example
inpatient stays plus physician line items, before episode construction.

### CMS RIF adapter

`read_cms_rif` translates MedPAR, Outpatient (OP) claims and MBSF extracts for **2015–2021**
(ICD-10 era) using documented per-year layouts. You load each file in whatever format your
extract uses, then pass DataFrames keyed by year:

```python
from epiclaims.adapters.cms_rif import read_cms_rif

data = read_cms_rif(
    medpar={2019: pd.read_sas("medpar_2019.sas7bdat")},
    op_claims={2019: pd.read_sas("op_claims_2019.sas7bdat")},
    mbsf={2019: pd.read_sas("mbsf_2019.sas7bdat")},      # optional
    ccw={2016: cc27_2016, 2019: chronic30_2019},         # optional
)
cases = ec.add_comorbidities(
    cases, data.claims, data.chronic_conditions,
    chronic_condition_periods=data.chronic_condition_periods,
)
```

How it translates the files:
- **Claim types.** MedPAR stays become `inpatient` claims, anchored on the admission date.
  OP claims become `outpatient` claims.
- **ICD-10 only.** Claims before 1 October 2015 are dropped using the CMS transition rule:
  discharge date for inpatient stays, date of service for outpatient claims.
- **Geography.** OP claims carry the beneficiary's ZIP and state. MedPAR stays take
  geography from the same year's MBSF. County always comes from the MBSF. ZIPs are cut to
  5 digits. State and county are **SSA codes**, not postal or FIPS codes. County is stored
  as `"<state>-<county>"` because SSA county codes are only unique within a state.
- **Death dates** come from MBSF `BENE_DEATH_DT`. When several years are supplied, the latest
  year's value is used.
- **CCW chronic conditions.** Pass the 27-condition CC file for reference years before 2017
  and the 30-condition CHRONIC file from 2017 on. Cases anchored before 2017 use the
  27-condition flags; cases from 2017 on use the 30-condition flags.
  - Only the `*_EVER` first-met dates are used, compared against the case anchor date. The
    end-of-year indicators are coded 0–3 (claims criteria × FFS coverage) and are not
    booleans; the core rejects such coded columns.
  - 26 conditions form one continuous column across 2017. Twenty-one have the same name in
    both versions. Five were renamed 1-to-1 and are merged under the 30-condition name:
    `hypert`→`htn`, `hyperl`→`hlp`, `hyperp`→`bph`, `hypoth`→`hypthyrd`, `chf`→`hf`.
    Definitions changed in 2017, so expect a possible discontinuity. `chf`→`hf` also
    broadens the condition, since `hf` adds non-ischemic heart disease.
  - Version-only conditions are `NA` outside their era. Only in the 27-condition file:
    `alzh_demen`. Only in the 30-condition file: `nonalzh_demen`, `pneumo`, `prknsn`,
    `cancer_urologic`.
  - 30-condition `*_EVER` dates start no earlier than 1 January 2016, because those
    algorithms use ICD-10 codes only.

Layouts live in `epiclaims/adapters/cms_rif_layouts.py`. Carrier claims are not supported
yet.

### CMS synthetic Medicare claims PUF

CMS publishes a fully synthetic, public dataset (generated with Synthea) in CCW RIF column
format: the [Synthetic Medicare Enrollment, Fee-for-Service Claims, and Prescription Drug
Event PUF](https://data.cms.gov/collection/synthetic-medicare-enrollment-fee-for-service-claims-and-prescription-drug-event).
It covers 8,671 beneficiaries with claims from 2015 to 2023, and needs no DUA. It is the
realistic end-to-end test bed for epiclaims:

```python
from epiclaims.adapters import download_cms_synthetic_puf, read_cms_synthetic_puf

folder = download_cms_synthetic_puf("data/synthetic_cms")   # ~52 MB, git-ignored
data = read_cms_synthetic_puf(folder)                       # inpatient + outpatient + carrier
```

See [`examples/cms_synthetic_puf.py`](https://github.com/cbull81/epiclaims/blob/main/examples/cms_synthetic_puf.py). How it differs from
real RIFs:
- **Claim files.** FFS inpatient (not MedPAR), outpatient and carrier claims. A claim's
  line rows are collapsed into one claim, and carrier line diagnoses are added to it.
- **ICD-10 throughout,** so the 1 October 2015 cutoff is off by default
  (`icd10_cutoff=True` applies it).
- **Geography** comes from the beneficiary file for the claim's year. `COUNTY_CD` holds the
  full SSA state+county code, normalized to `"<state>-<county>"`. About 0.1% of rows have a
  county from another state; their county is set to missing, with a warning.
- **No deaths.** The PUF contains only beneficiaries alive at the end of the simulation, so
  `outcomes` is `None` and `compl_death` is `NA`.
- **COVID-19 only.** There are no influenza, chlamydia or salmonellosis claims. U07.1 appears
  on some claims before April 2020, when the code took effect; these are code-mapping
  artifacts, so restrict COVID analyses to `case_anchor_date >= "2020-04-01"`.
- Weekly counts are small (at most 9 cases per week). CMS warns the data have "very limited
  inferential research value".

## Verification:

- This package was tested during development on real CMS data in a secure computing environment, which cannot be shared due to privacy reasons.
- Functionality was tested against existing code for extracting case information from CMS files.
- The developer drew upon professional experience in the healthcare payer consulting industry and current research experience with large claims data sets to orient the direction and goals of the package.

## Limitations (out of scope for v1)

- **ICD-10-CM only.** No ICD-9-CM, so claims before October 2015 are not supported.
- **Elixhauser only.** No Charlson index.
- **No maps.** No choropleth mapping; there is no geospatial dependency stack.
- **Counts only.** No rate computation.
- **No CLI**, and no `polars` support.

## Roadmap

- ICD-9-CM support, for pre-October-2015 Medicare claims
- Charlson comorbidity index as a second comorbidity option
- Choropleth mapping
- CMS RIF: Carrier file support

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

## License

MIT. The AHRQ HCUP Elixhauser mapping is redistributed with attribution to AHRQ; see the
source link above.
