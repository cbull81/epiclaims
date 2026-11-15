"""Built-in disease case definitions (spec Section 7).

.. warning::

   **Built-in definitions are a documented starting point citing CDC/CSTE
   guidance, not a certified clinical product — review before using for any
   purpose beyond this course project.**

How these were sourced
----------------------
CDC NNDSS / CSTE surveillance case definitions are written in terms of clinical
and laboratory criteria, not ICD-10-CM codes. Each built-in therefore combines
two citable sources:

* **Code set** – the ICD-10-CM categories for the condition, verified against
  the official CMS/NCHS *FY2026 ICD-10-CM code descriptions in tabular order*
  (https://www.cms.gov/files/zip/2026-code-descriptions-tabular-order.zip),
  scoped to match the NNDSS condition (e.g. salmonellosis excludes typhoid and
  paratyphoid, which NNDSS counts as separate conditions).
* **Reinfection window** – the CSTE/NNDSS new-case (case-enumeration) rule for
  that condition, where one exists.

Claim-type restriction: none of the CSTE definitions below restrict the care
setting, so all four accept any claim type. Diagnosis position: all four accept
a code in any position (secondary-position coding of these infections is common,
e.g. influenza coded secondary to a pneumonia or sepsis principal diagnosis).

A note on the reinfection window for chlamydia and salmonellosis
-----------------------------------------------------------------
For diseases with meaningful post-infection immunity (influenza, COVID-19) the
window approximates a reinfection-free period. **Chlamydia and salmonellosis do
not confer lasting immunity.** Their window is the CSTE case-enumeration rule:
how long after an index infection further evidence is treated as the *same*
reported case. It must not be read as a claim of immunity.

For your own custom case definitions, use the same CDC NNDSS / CSTE case
definitions (https://ndc.services.cdc.gov/) as the authoritative source.
"""

from __future__ import annotations

from .definitions import CaseDefinition
from .matcher import CodeMatcher

_DISCLAIMER = (
    "Built-in definitions are a documented starting point citing CDC/CSTE "
    "guidance, not a certified clinical product — review before using for any "
    "purpose beyond this course project."
)

_ICD10CM_SOURCE = (
    "Codes verified against CMS/NCHS ICD-10-CM FY2026 code descriptions "
    "(https://www.cms.gov/files/zip/2026-code-descriptions-tabular-order.zip)."
)


COVID19 = CaseDefinition(
    name="covid19",
    matcher=CodeMatcher(code_prefixes=["U071"]),
    reinfection_window_days=90,
    source=(
        "CDC NNDSS, Coronavirus Disease 2019 (COVID-19) 2023 Case Definition, "
        "CSTE Position Statement 22-ID-01 "
        "(https://ndc.services.cdc.gov/case-definitions/coronavirus-disease-2019-2023/): "
        "a person is enumerated as a new case if most recently enumerated as a "
        "case with onset / first positive specimen >90 days prior. "
        + _ICD10CM_SOURCE
    ),
    description=(
        "U07.1 COVID-19 only. Note that the U07 category also contains U07.0 "
        "(vaping-related disorder), so the prefix must be the full code U071, "
        "never U07. U09.9 (post COVID-19 condition) is deliberately excluded: "
        "it is a sequela, not an acute case. The 90-day window reflects partial "
        "post-infection immunity per the CSTE enumeration rule; the CSTE rule "
        "also allows a new case <90 days apart on sequencing evidence of a "
        "different lineage, which claims cannot capture. " + _DISCLAIMER
    ),
)

CHLAMYDIA = CaseDefinition(
    name="chlamydia",
    matcher=CodeMatcher(code_prefixes=["A55", "A56"]),
    reinfection_window_days=30,
    source=(
        "CDC NNDSS, Chlamydia trachomatis Infection 2022 Case Definition, CSTE "
        "Position Statement 21-ID-06 "
        "(https://ndc.services.cdc.gov/case-definitions/chlamydia-trachomatis-infection-2022/): "
        "new case if the prior infection's specimen collection or treatment "
        "date was >30 days before. " + _ICD10CM_SOURCE
    ),
    description=(
        "A55 chlamydial lymphogranuloma (venereum) and A56 other sexually "
        "transmitted chlamydial diseases. LGV (A55) is included because the "
        "2022 definition reports LGV as chlamydia rather than as a separate "
        "condition. A74 (other chlamydial diseases, e.g. chlamydial "
        "conjunctivitis) is not included and should be reviewed. "
        "IMPORTANT: chlamydia confers no lasting immunity; the 30-day window is "
        "the CSTE case-enumeration rule for how long trailing claims from one "
        "treatment episode are folded into one case, NOT an immunity period. "
        + _DISCLAIMER
    ),
)

SALMONELLOSIS = CaseDefinition(
    name="salmonellosis",
    matcher=CodeMatcher(code_prefixes=["A02"]),
    reinfection_window_days=365,
    source=(
        "CDC NNDSS, Salmonellosis 2017 Case Definition, CSTE Position Statement "
        "16-ID-03 (https://ndc.services.cdc.gov/case-definitions/salmonellosis-2017/): "
        "a case should not be counted as a new case if laboratory results were "
        "reported within 365 days of a previous infection in the same person. "
        "Scope per NNDSS salmonellosis condition page "
        "(https://ndc.services.cdc.gov/conditions/salmonellosis/): from MMWR "
        "year 2019, salmonellosis excludes S. Typhi and S. Paratyphi infection. "
        + _ICD10CM_SOURCE
    ),
    description=(
        "A02 other salmonella infections. A01 typhoid and paratyphoid fevers is "
        "excluded (separate NNDSS conditions). The CSTE rule also counts "
        "different serotypes within 365 days as separate cases, which claims "
        "cannot capture. IMPORTANT: salmonellosis confers no lasting immunity; "
        "the 365-day window is the CSTE case-enumeration rule, NOT an immunity "
        "period. " + _DISCLAIMER
    ),
)

INFLUENZA = CaseDefinition(
    name="influenza",
    matcher=CodeMatcher(code_prefixes=["J09", "J10", "J11"]),
    reinfection_window_days=30,
    source=(
        "Reinfection window: CDC NNDSS, Novel Influenza A Virus Infections 2024 "
        "Case Definition, CSTE Position Statement 24-ID-09 "
        "(https://ndc.services.cdc.gov/case-definitions/novel-influenza-a-virus-infections/): "
        "a person is enumerated as a new case if >30 days have passed since "
        "symptom onset or first positive specimen collection. Code set: ICD-10-CM "
        "J09 (influenza due to certain identified influenza viruses), J10 (other "
        "identified influenza virus), J11 (unidentified influenza virus). "
        + _ICD10CM_SOURCE
    ),
    description=(
        "Influenza J09-J11, any setting, any position. CAVEAT: the cited 30-day "
        "rule comes from the *novel* influenza A definition (non-seasonal strains "
        "such as avian or variant viruses, ICD-10-CM J09). Seasonal influenza "
        "(J10/J11) has no nationally notifiable case definition with an "
        "enumeration rule, so applying 30 days to seasonal influenza is an "
        "extrapolation chosen by the project author. The window reflects partial "
        "post-infection immunity within a season. The CSTE rule also allows a "
        "new case within 30 days if the virus is distinguishable from the prior "
        "infection or the person has returned to baseline health; claims cannot "
        "capture either. " + _DISCLAIMER
    ),
)

#: All built-in case definitions, keyed by name.
BUILTIN_DISEASES: dict[str, CaseDefinition] = {
    d.name: d for d in (INFLUENZA, COVID19, CHLAMYDIA, SALMONELLOSIS)
}
