"""Model-fitting tests (synthetic data only). Skipped without the models extra."""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytest.importorskip("statsmodels")

import epiclaims as ec  # noqa: E402
from epiclaims import models as em  # noqa: E402
from epiclaims.models.evaluation import interval_score  # noqa: E402
from epiclaims.models.sir import sir_cumulative_infections  # noqa: E402


@pytest.fixture(scope="module")
def flu_series(synth):
    cases = ec.build_episodes(synth.claims, ec.diseases.INFLUENZA)
    return em.to_series(ec.case_time_series(cases))


# --- series helpers ----------------------------------------------------------------


def test_to_series_selection_and_errors(synth):
    cases = ec.build_episodes(synth.claims, ec.diseases.COVID19)
    ts = ec.case_time_series(cases, by="state")
    with pytest.raises(ValueError, match="several strata"):
        em.to_series(ts)
    mi = em.to_series(ts, {"state": "MI"})
    total = em.to_series(ts, aggregate=True)
    assert mi.attrs["freq"] == "week" and (total >= mi).all()
    assert total.sum() == len(cases)
    assert (total.index.to_series().diff().dropna() == pd.Timedelta(days=7)).all()
    with pytest.raises(TypeError, match="unsuppressed"):
        em.to_series(ec.apply_cell_suppression(ts), {"state": "MI"})


def test_season_window_mmwr():
    start, end = em.season_window(2022)
    assert start == pd.Timestamp("2022-10-02")  # MMWR 2022 week 40 starts Sunday Oct 2
    assert end == pd.Timestamp("2023-05-20")  # MMWR 2023 week 20 ends Saturday May 20
    assert ec.mmwr_week(pd.Series([start])).iloc[0].mmwr_week == 40


# --- baselines -------------------------------------------------------------------------


def test_seasonal_naive_repeats_last_season(flu_series):
    fc = em.seasonal_naive(flu_series).forecast(3)
    assert np.allclose(fc["median"], flu_series.iloc[-52:-49].to_numpy())
    assert (fc["lower"] <= fc["median"]).all() and (fc["median"] <= fc["upper"]).all()


def test_fit_arima_selects_seasonal_terms(flu_series):
    fit = em.fit_arima(flu_series, max_p=1, max_q=1, max_K=2)
    assert fit.K >= 1  # strong winter seasonality should be picked up
    assert fit.candidates.aic.is_monotonic_increasing
    fc = fit.forecast(6, level=0.8)
    assert len(fc) == 6 and (fc["lower"] <= fc["median"]).all() and (fc["upper"] >= fc["median"]).all()
    assert (fc["lower"] >= 0).all()
    assert fc["period_start"].iloc[0] == flu_series.index[-1] + pd.Timedelta(days=7)
    assert len(fit.fitted()) == len(flu_series)


def test_fit_arima_fixed_order():
    s = em.simulate_sir(1e5, 1.8, 4, 0.05, 2e-4, start="2022-10-02", periods=40)
    fit = em.fit_arima(s, order=(1, 0, 0), K=0)
    assert fit.order == (1, 0, 0) and fit.K == 0 and len(fit.candidates) == 1


# --- SIR --------------------------------------------------------------------------------


def test_sir_integrator_final_size():
    # final-size relation for SIR: z = 1 - exp(-R0 z); R0 = 2 -> z ~= 0.7968
    c = sir_cumulative_infections(R0=2.0, gamma=1 / 5, i0=1e-6, susceptible_fraction=1.0, n_days=600)
    assert c[-1] == pytest.approx(0.7968, abs=2e-3)
    assert np.all(np.diff(c) >= 0)


@pytest.mark.parametrize("k", [20.0, 1e9])
def test_sir_parameter_recovery(k):
    truth = dict(R0=1.8, rho=0.05, i0=2e-4)
    y = em.simulate_sir(100_000, infectious_period_days=4, k=k, seed=3, **truth)
    fit = em.fit_sir(y, 100_000, 4)
    ci = fit.conf_int()
    for name, value in truth.items():
        assert ci.loc[name, "lower"] <= value <= ci.loc[name, "upper"], name
    assert fit.observation == ("negbin" if k == 20.0 else "poisson")


def test_sir_requires_population_and_infectious_period():
    y = em.simulate_sir(1e5, 1.8, 4, 0.05, 2e-4)
    with pytest.raises(TypeError):
        em.fit_sir(y)  # no defaults for N or 1/gamma
    with pytest.raises(ValueError):
        em.fit_sir(y, 0, 4)


def test_sir_on_synthetic_flu_season(flu_series):
    start, end = em.season_window(2022)
    fit = em.fit_sir(flu_series, 2000, 4, start=start, end=end)
    assert fit.series.index[0] >= start and fit.series.index[-1] <= end
    assert 1.0 < fit.params["R0"] < 3.0
    f = fit.fitted()
    assert ((f.observed >= f.lower) & (f.observed <= f.upper)).mean() >= 0.8
    fc = fit.forecast(4)
    assert len(fc) == 4 and (fc["upper"] >= fc["lower"]).all()
    summ = fit.summary()
    assert summ["peak_period"] in fit.series.index.to_list()
    assert 0 < summ["final_infection_attack_rate"] <= 1


# --- evaluation ------------------------------------------------------------------------


def test_interval_score():
    assert interval_score([5], [4], [6], 0.9)[0] == pytest.approx(2)
    assert interval_score([10], [4], [6], 0.9)[0] == pytest.approx(2 + 20 * 4)


def test_backtest_uses_only_past_data(flu_series):
    seen = []

    def spy(train):
        seen.append(train.index[-1])
        return em.seasonal_naive(train)

    res = em.backtest(flu_series, spy, horizon=3, initial=80, step=10)
    assert set(res.origin) == set(seen)
    assert (res.period_start > res.origin).all()
    assert res.horizon.max() == 3
    assert {"abs_error", "covered", "interval_score"} <= set(res.columns)


def test_compare_models_and_summary(flu_series):
    results, summary = em.compare_models(
        flu_series,
        {"naive": em.seasonal_naive, "arima": lambda t: em.fit_arima(t, order=(0, 0, 0), K=2)},
        horizon=2, initial=100, step=12,
    )
    assert set(results.model) == {"naive", "arima"}
    assert results.groupby("model").origin.nunique().nunique() == 1  # same origins
    assert {"MAE", "RMSE", "coverage", "interval_score"} <= set(summary.columns)
    assert summary.loc["arima", "MAE"].mean() < summary.loc["naive", "MAE"].mean()


def test_backtest_skips_failing_origins(flu_series):
    calls = {"n": 0}

    def flaky(train):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")
        return em.seasonal_naive(train)

    with pytest.warns(UserWarning, match="failed at origin"):
        res = em.backtest(flu_series, flaky, horizon=1, initial=100, step=20)
    assert res.origin.nunique() == calls["n"] - 1


def test_plot_forecast(flu_series):
    from matplotlib.axes import Axes

    fit = em.fit_arima(flu_series, order=(0, 0, 0), K=2)
    ax = ec.plot_forecast(flu_series, fit.forecast(8), fitted=fit.fitted(), label="ARIMA")
    assert isinstance(ax, Axes)
