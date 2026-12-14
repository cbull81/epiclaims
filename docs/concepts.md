# Concepts

## Terms

| Term | Meaning |
|---|---|
| **Claim** | One row of billing data: beneficiary, date, setting, diagnosis codes, geography. |
| **Case** | One real episode of disease in one beneficiary, reconstructed from one or more claims. |
| **Anchor date** | Service date (admission date if inpatient) of a case's earliest qualifying claim. Each case is counted on this date in the time series. |
| **Reinfection window** | Days after the anchor date during which further qualifying claims join the *same* case. A qualifying claim beyond it starts a **new case**; it is never merged. |
| **Comorbidity** | Condition present **before** the anchor date (look-back window, default 365 days). |
| **Complication** | Outcome arising **after and because of** the case (follow-up window). |

The window is always measured from the anchor date, not chained from claim to claim. A run of
claims every 20 days under a 30-day window therefore splits into a new case once 30 days have
passed since the anchor. When several claims share the anchor date, an inpatient claim is
preferred as the anchor claim.

## One matcher, three directions

Case, comorbidity and complication definitions all wrap the same `CodeMatcher`:

```python
ec.CodeMatcher(
    code_prefixes=["J09", "J10", "J11"],   # ICD-10-CM prefixes (or full codes)
    claim_types=None,                       # e.g. ["inpatient"]; None = any
    diagnosis_position="any",               # or "primary"
)
```

Codes are matched without the decimal point, so `J11.00` and `J1100` are equivalent.

| Wrapper | Time parameter | Window relative to the anchor date |
|---|---|---|
| `CaseDefinition` | `reinfection_window_days` (**required**, no default) | `[anchor, anchor + w]` = same case |
| `ComorbidityDefinition` | `lookback_days=365` | `[anchor − 365, anchor)`; the anchor day is excluded |
| `ComplicationDefinition` | `followup_days` | `(anchor, anchor + f]`; the anchor day is optional |

## Canonical data model

The core engine works only on three canonical pandas tables. Source formats are translated by
[adapters](data/adapters.md), and the core never imports them.

**Claims** (required), one row per claim:

| Column | Type | Notes |
|---|---|---|
| `beneficiary_id` | string | |
| `claim_id` | string | Unique across all source files |
| `service_date` | date | Admission date for inpatient stays |
| `discharge_date` | date or missing | |
| `claim_type` | string | The engine treats `"inpatient"` as inpatient care |
| `diag_codes` | list of strings | ICD-10-CM; position 0 is the primary diagnosis |
| `state`, `county`, `zip` | string or missing | |

**Chronic conditions** (optional), one row per beneficiary, with one boolean or date column
per condition. A date column means "first known present" and is flagged only if it falls
before the anchor date.

**Outcomes** (optional), one row per beneficiary: `date_of_death`.

`CanonicalData(claims, chronic_conditions=None, outcomes=None).validate()` checks all three.
`ec.synthetic.generate_synthetic_data()` is an executable example of the full set.

## Missing inputs degrade gracefully

| Missing | Effect |
|---|---|
| Chronic-conditions table | Comorbidities fall back to Elixhauser, derived from claims |
| Outcomes table | `compl_death` is `NA` (unknown), never `False`, with a warning |
| Geography | Cases keep missing `state`/`county`/`zip`; stratifying by them gives a missing-value group |
