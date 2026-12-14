# Disease definitions

!!! warning
    Built-in definitions are a documented starting point citing CDC/CSTE guidance, not a
    certified clinical product. Review them before using them for any purpose beyond this
    course project.

CSTE case definitions use clinical and laboratory criteria, not ICD-10-CM codes. Each
built-in therefore combines two sources:

- an ICD-10-CM code set, checked against the official CMS/NCHS FY2026 code files and scoped
  to the NNDSS condition;
- the CSTE/NNDSS **new-case rule**, used as the reinfection window.

None of the four restricts claim type or diagnosis position.

| Name | ICD-10-CM | Window | Window source |
|---|---|---|---|
| `COVID19` | `U07.1` (not the `U07` prefix, which includes `U07.0` vaping disorder) | 90 days | CSTE 22-ID-01, COVID-19 2023: new case if > 90 days since previous |
| `CHLAMYDIA` | `A55`, `A56` | 30 days | CSTE 21-ID-06, *C. trachomatis* 2022: new case if > 30 days since prior |
| `SALMONELLOSIS` | `A02` (excludes `A01` typhoid/paratyphoid, separate NNDSS conditions since 2019) | 365 days | CSTE 16-ID-03, Salmonellosis 2017: not a new case within 365 days |
| `INFLUENZA` | `J09`, `J10`, `J11` | 30 days | CSTE 24-ID-09, Novel Influenza A 2024: new case if > 30 days since onset or first positive specimen |

```python
cases = ec.build_episodes(data.claims, ec.diseases.INFLUENZA)
```

!!! note "Influenza caveat"
    The 30-day rule comes from the *novel* influenza A definition, which covers non-seasonal
    strains such as avian or variant viruses (ICD-10-CM `J09`). Seasonal influenza has no
    national case definition with an enumeration rule, so applying 30 days to `J10`/`J11` is
    an extrapolation.

**Chlamydia and salmonellosis confer no lasting immunity.** Their window is the CSTE
case-enumeration rule: how long trailing evidence of one infection counts as the same case.
It makes no claim about immunity. For COVID-19 (and influenza) the window approximates a
period of partial post-infection immunity.

## Custom definitions

Use the [CDC NNDSS / CSTE case definitions](https://ndc.services.cdc.gov/) as the
authoritative source, including for the reinfection window, which you must always set
explicitly:

```python
pertussis = ec.CaseDefinition(
    name="pertussis",
    matcher=ec.CodeMatcher(["A37"]),
    reinfection_window_days=...,   # required: an epidemiological judgment; cite your source
    source="CDC NNDSS ... case definition, CSTE position statement ...",
)
cases = ec.build_episodes(data.claims, pertussis)
```

To count only inpatient or primary-diagnosis claims, restrict the matcher:

```python
ec.CodeMatcher(["U071"], claim_types=["inpatient"], diagnosis_position="primary")
```
