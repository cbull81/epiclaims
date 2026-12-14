# Time series and suppression

## Counts over time

```python
ts = ec.case_time_series(cases, freq="week", by=["state", "comorb_elix_diab_cx", "compl_death"])
```

- `freq` is `"week"` (default), `"day"` or `"month"`. Weeks are **MMWR weeks**
  (Sunday–Saturday), with `mmwr_year` and `mmwr_week` columns.
- `by` takes any combination of case columns. Missing values form their own stratum.
- Zero-count periods are filled in for every stratum (`fill_zeros=True`), so plots and models
  see real zeros rather than gaps.

```python
ec.plot_time_series(ec.case_time_series(cases, freq="month", by="state"))
ec.plot_prevalence(cases, prefix="comorb_elix_")
```

!!! note "Counts only"
    `epiclaims` returns counts. To get rates, bring your own enrollment denominator (for
    example, person-time from the MBSF) and divide.

## Small-cell suppression

```python
public = ec.apply_cell_suppression(ts, count_col="count", threshold=11)   # 1–10 -> "<11"
```

Suppression is **explicit and opt-in**. No aggregation function suppresses automatically,
because your own IRB-approved internal analysis legitimately needs true small counts. Suppress
as a deliberate last step before sharing output outside your DUA.

!!! warning "Threshold suppression is a baseline control"
    It is not a complete disclosure-avoidance solution. It does **not** perform complementary
    (secondary) cell suppression, so a suppressed cell can often be recovered from published
    totals. It also does not address linkage across releases. Follow your DUA (for example,
    the CMS cell-size suppression policy) and your institution's disclosure review.
