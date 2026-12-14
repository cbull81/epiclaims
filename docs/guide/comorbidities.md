# Comorbidities

```python
cases = ec.add_comorbidities(cases, data.claims, chronic_conditions=None)
```

`add_comorbidities` picks its source automatically:

1. **Chronic-conditions table supplied** (e.g. CMS CCW). Those flags are used, as
   `comorb_ccw_<name>`. CMS has already validated them, so they are preferred.
2. **No table.** The package falls back to the **AHRQ Elixhauser Comorbidity Software
   Refined for ICD-10-CM, v2027.1** (38 measures), derived from claims as
   `comorb_elix_<measure>` plus `comorb_elix_count`. This fallback is automatic and not an
   error.

`result.attrs["comorbidity_source"]` records which source was used.

## How Elixhauser is adapted to claims

AHRQ's software is designed for one discharge record. `epiclaims` adapts it as follows:

- AHRQ reads the secondary diagnoses on one record. `epiclaims` reads **all diagnosis
  positions on all claims in the 365 days before the anchor date**.
- AHRQ uses present-on-admission (POA) flags to exclude in-stay conditions. Here, time
  direction does that job, because lookback claims all precede the anchor date. All 38
  measures are therefore assigned without POA.
- AHRQ's `CBVD_POA` and `CBVD_SQLA` code groups are merged into a single `cbvd` measure.
- AHRQ's exclusion hierarchies are applied (diabetes, hypertension, cancer, liver, renal).

The bundled mapping comes from AHRQ HCUP's
[Elixhauser Comorbidity Software Refined for ICD-10-CM](https://hcup-us.ahrq.gov/toolssoftware/comorbidityicd10/comorbidity_icd10.jsp)
and is redistributed with attribution.

## CCW chronic conditions

With CMS data, pass the CCW files through the [RIF adapter](../data/adapters.md#cms-rif-adapter),
then hand its condition periods to `add_comorbidities`:

```python
cases = ec.add_comorbidities(
    cases, data.claims, data.chronic_conditions,
    chronic_condition_periods=data.chronic_condition_periods,
)
```

Cases anchored before 2017 use the 27-condition file and cases from 2017 on use the
30-condition file. Conditions present in both form one continuous `comorb_ccw_<name>` column;
conditions that exist in only one version are `NA` in the other era.

## Custom comorbidities

`flag_comorbidities` adds one `comorb_<name>` column per definition, alongside or instead of
Elixhauser:

```python
cases = ec.flag_comorbidities(
    cases, data.claims,
    {"copd": ec.ComorbidityDefinition("copd", ec.CodeMatcher(["J44"]), lookback_days=730)},
)
```
