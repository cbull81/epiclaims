"""Time-series modeling on SYNTHETIC data: ARIMA vs a seasonal-naive benchmark.

    pip install 'epiclaims[models]'
    python examples/modeling.py          # writes modeling.png

The same workflow applies to any disease. Model orders, including whether
seasonal terms are needed at all, are chosen by AIC from the data.
"""

import matplotlib.pyplot as plt

import epiclaims as ec
from epiclaims import models as em

data = ec.synthetic.generate_synthetic_data(n_beneficiaries=5000, seed=0)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), layout="constrained")
summaries = {}
for ax, disease in zip(axes[:2], [ec.diseases.INFLUENZA, ec.diseases.COVID19]):
    cases = ec.build_episodes(data.claims, disease)
    series = em.to_series(ec.case_time_series(cases, freq="week"))

    # Fit on the full series and forecast 12 weeks ahead.
    fit = em.fit_arima(series)
    print(f"{disease.name}: ARIMA{fit.order}, K={fit.K} Fourier pairs, AIC={fit.aic:.1f}")
    ec.plot_forecast(series, fit.forecast(12), fitted=fit.fitted(), ax=ax, label="ARIMA",
                     title=f"{disease.name}: ARIMA{fit.order} + {fit.K} Fourier pairs")

    # Out-of-sample comparison: forecast 1-4 weeks ahead from every 2nd week
    # of the last year, refitting on data up to each origin only. Orders are
    # re-selected inside every fold, so no future information leaks in.
    _, summary = em.compare_models(
        series,
        {
            "seasonal naive": em.seasonal_naive,
            "ARIMA": lambda train: em.fit_arima(train, max_p=1, max_q=1, max_K=3),
        },
        horizon=4,
        initial=len(series) - 52,
        step=2,
    )
    print(summary.round(2))
    summaries[disease.name] = summary["MAE"].unstack("model")

for disease, mae in summaries.items():
    for model in mae.columns:
        axes[2].plot(mae.index, mae[model], marker="o", ls="-" if model == "ARIMA" else "--",
                     label=f"{disease}: {model}")
axes[2].set_xticks([1, 2, 3, 4])
axes[2].set_title("Backtest MAE by horizon (lower is better)")
axes[2].set_xlabel("Weeks ahead")
axes[2].set_ylabel("Mean absolute error")
axes[2].legend(fontsize="small", frameon=False)
axes[2].spines[["top", "right"]].set_visible(False)
fig.suptitle("SYNTHETIC DATA — not real beneficiaries", color="firebrick", fontsize=10)
fig.savefig("modeling.png", dpi=110)
