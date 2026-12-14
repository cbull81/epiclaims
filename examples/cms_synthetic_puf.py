"""End-to-end run on the public CMS Synthetic Medicare Claims PUF.

Downloads ~52 MB on first run into data/synthetic_cms/ (git-ignored), then:
claims -> COVID-19 cases -> Elixhauser comorbidities -> complications ->
weekly counts -> ARIMA forecast. Writes synthetic_puf.png.

The PUF is fully synthetic (no real beneficiaries), but CMS warns it has very
limited inferential value: use it to exercise the pipeline, not for findings.
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import epiclaims as ec  # noqa: E402
from epiclaims import models as em  # noqa: E402
from epiclaims.adapters import download_cms_synthetic_puf, read_cms_synthetic_puf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "data" / "synthetic_cms"
if not (ROOT / "raw" / "inpatient.csv").exists():
    print("Downloading the CMS synthetic PUF (~52 MB)...")
    download_cms_synthetic_puf(ROOT)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)  # known cross-state county artifact
    data = read_cms_synthetic_puf(ROOT)
print(f"{len(data.claims):,} claims:", data.claims["claim_type"].value_counts().to_dict())

cases = ec.build_episodes(data.claims, ec.diseases.COVID19)
# U07.1 took effect 1 Apr 2020. Earlier "COVID" claims in the PUF are Synthea
# code-mapping artifacts, so drop them.
cases = cases[cases["case_anchor_date"] >= "2020-04-01"].reset_index(drop=True)
cases = ec.add_comorbidities(cases, data.claims)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)  # no deaths in the PUF -> compl_death is NA
    cases = ec.add_complications(
        cases,
        data.claims,
        definitions={
            "resp_failure": ec.ComplicationDefinition("resp_failure", ec.CodeMatcher(["J96"]), followup_days=30)
        },
    )
print(f"{len(cases)} COVID-19 cases in {cases['beneficiary_id'].nunique()} beneficiaries")
print("inpatient escalation:", round(cases["compl_inpatient_escalation"].mean(), 3))

series = em.to_series(ec.case_time_series(cases, freq="week"))
fit = em.fit_arima(series, max_p=1, max_q=1, max_K=1)
print(f"ARIMA{fit.order}, K={fit.K}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
ec.plot_prevalence(cases, prefix="comorb_elix_", ax=axes[0])
axes[0].set_title("Elixhauser comorbidities among COVID-19 cases (synthetic)")
ec.plot_forecast(series, fit.forecast(8), fitted=fit.fitted(), ax=axes[1], label="ARIMA")
axes[1].set_title("Weekly COVID-19 cases, CMS synthetic PUF")
fig.tight_layout()
fig.savefig("synthetic_puf.png", dpi=120)
print("wrote synthetic_puf.png")
