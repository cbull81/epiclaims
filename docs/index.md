# epiclaims

**Granular, disclosure-aware disease surveillance from health insurance claims.**

Claims data, including CMS Medicare Research Identifiable Files (RIFs), already supports
standard surveillance: case counts over time at state or county level. `epiclaims` adds the
granularity that standard surveillance doesn't provide.

<div class="grid cards" markdown>

- **Cases, not claims.** One hospitalization can generate a dozen claims. `epiclaims`
  collapses them into one case, while keeping genuine reinfections separate.
- **Comorbidities.** Conditions present *before* the case, via AHRQ Elixhauser or
  pre-computed CMS CCW flags.
- **Complications.** Outcomes arising *after* the case: diagnosis codes, escalation to
  inpatient care, and mortality.
- **Fine geography.** Down to ZIP code, stratified alongside comorbidity and complication
  status.
- **Forecasting.** ARIMA and ARIMAX models with rolling-origin backtesting.
- **Explicit small-cell suppression** for when that granularity is published.

</div>

```python
import epiclaims as ec

data = ec.synthetic.generate_synthetic_data(n_beneficiaries=5000, seed=0)  # fake data
cases = ec.build_episodes(data.claims, ec.diseases.COVID19)                 # claims -> cases
cases = ec.add_comorbidities(cases, data.claims)                            # Elixhauser
cases = ec.add_complications(cases, data.claims, outcomes=data.outcomes)    # death, escalation
ts = ec.case_time_series(cases, freq="week", by=["state", "compl_death"])
```

Checking whether a claim carries a qualifying diagnosis code is a one-line SQL `WHERE`
clause, and the package doesn't offer it as a standalone feature. `epiclaims` covers the
parts that are hard to get right ad hoc: episode construction, time-directed comorbidity and
complication windows, source-specific file layouts, and disclosure control.

![Elixhauser comorbidities and an ARIMA forecast on the CMS synthetic claims PUF](assets/synthetic_puf.png)

!!! warning "Status"
    Alpha, built as a BIOSTAT 615 course project. It is not a certified clinical or
    public-health product. Built-in disease definitions cite CDC/CSTE guidance but should be
    reviewed before any use beyond the course project.

## Where to go next

- [Getting started](getting-started.md): install and run the pipeline on synthetic data.
- [Concepts](concepts.md): cases, anchor dates, windows and the canonical tables.
- [Demo datasets](data/demo-datasets.md): three ways to get realistic test data without a DUA.
- [API reference](reference/core.md): every public function.
