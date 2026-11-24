"""Model fitting on SYNTHETIC data: ARIMA baseline vs SIR, with backtesting.

    pip install 'epiclaims[models]'
    python examples/modeling.py          # writes modeling.png
"""

import matplotlib.pyplot as plt

import epiclaims as ec
from epiclaims import models as em

N = 5000  # population at risk: here, the synthetic cohort size
# ILLUSTRATIVE value only. Replace with an infectious period cited from the literature.
INFECTIOUS_PERIOD_DAYS = 4

data = ec.synthetic.generate_synthetic_data(n_beneficiaries=N, seed=0)
cases = ec.build_episodes(data.claims, ec.diseases.INFLUENZA)
series = em.to_series(ec.case_time_series(cases, freq="week"))

# 1. Baseline: ARIMA errors + Fourier seasonality, orders chosen by AIC.
arima = em.fit_arima(series)
print(f"ARIMA{arima.order} with K={arima.K} Fourier pairs, AIC={arima.aic:.1f}")

# 2. Mechanistic: SIR fit to one influenza season.
start, end = em.season_window(2022)  # MMWR week 40 to week 20
sir = em.fit_sir(series, N, INFECTIOUS_PERIOD_DAYS, start=start, end=end)
print(sir.conf_int().round(4))
print(sir.summary())

# 3. Out-of-sample comparison: forecast 1-4 weeks ahead from each week of the
#    2022-23 season, refitting each model on data up to the origin only.
#    ARIMA orders are re-selected inside every fold, so nothing about the
#    future (not even model choice) leaks into training.
origins = series.loc["2022-11-20":"2023-02-26"].index
forecasters = {
    "seasonal naive": em.seasonal_naive,
    "ARIMA": lambda train: em.fit_arima(train, max_p=1, max_q=1, max_K=3),
    "SIR": lambda train: em.fit_sir(train, N, INFECTIOUS_PERIOD_DAYS, start=start),
}
results, summary = em.compare_models(series, forecasters, horizon=4, origins=origins)
print(summary.round(2))

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), layout="constrained")
ec.plot_forecast(series, arima.forecast(12), fitted=arima.fitted(), ax=axes[0], label="ARIMA",
                 title="ARIMA + Fourier: fit and 12-week forecast")
ec.plot_forecast(sir.series, fitted=sir.fitted(), ax=axes[1], label="SIR",
                 title=f"SIR fit, 2022-23 season (R0={sir.params['R0']:.2f})")
mae = summary["MAE"].unstack("model")
mae.plot(ax=axes[2], marker="o", title="Backtest MAE by horizon (lower is better)")
axes[2].set_xticks(mae.index)
axes[2].set_xlabel("Weeks ahead"); axes[2].set_ylabel("Mean absolute error")
axes[2].spines[["top", "right"]].set_visible(False)
fig.suptitle("SYNTHETIC DATA — not real beneficiaries", color="firebrick", fontsize=10)
fig.savefig("modeling.png", dpi=110)
