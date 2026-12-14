# Complications

Complications look **forward** from the anchor date. There are three separate mechanisms:

| Function | Signal | Data needed |
|---|---|---|
| `flag_code_complications` | Diagnosis codes on claims in `(anchor, anchor + followup]` | claims |
| `flag_inpatient_escalation` | A case that was *not* inpatient at its anchor has an inpatient admission in the window | claims `claim_type` |
| `flag_mortality` | `date_of_death` in `[anchor, anchor + followup]` | outcomes table |

`add_complications` runs all three:

```python
cases = ec.add_complications(
    cases, data.claims,
    definitions={"resp_failure": ec.ComplicationDefinition(
        "resp_failure", ec.CodeMatcher(["J96"]), followup_days=30)},
    followup_days=30,          # for escalation and mortality
    outcomes=data.outcomes,
)
```

This adds `compl_resp_failure`, `compl_inpatient_escalation` and `compl_death`.

!!! note "Mortality without an outcomes table"
    The mortality signal is reported as **unavailable**: `compl_death` is `NA`, never
    `False`, and a warning is issued. It is not an error. This is the case for the CMS
    synthetic PUF, which contains no deaths.

A code-based complication excludes the anchor day by default, because a code on the anchor
claim usually describes the presentation rather than a later complication. Set
`include_anchor_date=True` on the definition to count it.

No complication code sets are built in. Define your own and cite your source, for example
`CodeMatcher(["J12", "J13", "J14", "J15", "J16", "J17", "J18"])` for pneumonia after
influenza.
