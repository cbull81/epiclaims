"""epiclaims quickstart — runs entirely on SYNTHETIC data.

    python examples/quickstart.py            # writes quickstart.png
"""

import matplotlib.pyplot as plt

import epiclaims as ec

# 1. Canonical tables. Here: synthetic. With real data: your adapter.
data = ec.synthetic.generate_synthetic_data(n_beneficiaries=5000, seed=0)

# 2. Episodes: collapse qualifying claims into cases (90-day CSTE window).
cases = ec.build_episodes(data.claims, ec.diseases.COVID19)

# 3. Comorbidities (before the anchor date). With no chronic-conditions table
#    this derives AHRQ Elixhauser from claims; pass one to use it instead.
cases = ec.add_comorbidities(cases, data.claims)

# 4. Complications (after the anchor date): a code-based definition of your
#    own, inpatient escalation, and 30-day mortality.
resp_failure = ec.ComplicationDefinition(
    name="resp_failure",
    matcher=ec.CodeMatcher(code_prefixes=["J96"]),  # ICD-10-CM J96 respiratory failure
    followup_days=30,
)
cases = ec.add_complications(
    cases, data.claims,
    definitions={"resp_failure": resp_failure},
    followup_days=30,
    outcomes=data.outcomes,
)

# 5. Time series, stratified by any combination of columns.
weekly = ec.case_time_series(cases, freq="week")
by_state_hf = ec.case_time_series(cases, freq="month", by=["state", "comorb_elix_hf"])
print(by_state_hf.tail())

# 6. Only before sharing externally: explicit, opt-in small-cell suppression.
public = ec.apply_cell_suppression(by_state_hf, threshold=11)
print(public.tail())

# 7. Plots return Axes, so they compose.
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), layout="constrained")
ec.plot_time_series(weekly, ax=axes[0], title="Synthetic COVID-19 cases per MMWR week")
ec.plot_time_series(
    ec.case_time_series(cases, freq="month", by="state"),
    ax=axes[1], title="By state (monthly)",
)
ec.plot_prevalence(
    cases, prefix="comorb_elix_", top_n=10, ax=axes[2],
    labels={f"comorb_elix_{k}": v for k, v in ec.ELIXHAUSER_MEASURES.items()},
    title="Top Elixhauser comorbidities",
)
fig.suptitle("SYNTHETIC DATA — not real beneficiaries", color="firebrick", fontsize=10)
fig.savefig("quickstart.png", dpi=110)
