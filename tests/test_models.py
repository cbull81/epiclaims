"""Model-fitting tests (synthetic data only). Skipped without the models extra."""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

import epiclaims as ec  # noqa: E402
from epiclaims import models as em  # noqa: E402
from epiclaims.models.evaluation import interval_score  # noqa: E402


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
    rng = np.random.default_rng(0)
    s = pd.Series(rng.poisson(10, 40), index=pd.date_range("2022-10-02", periods=40, freq="W-SUN"))
    s.attrs["freq"] = "week"
    fit = em.fit_arima(s, order=(1, 0, 0), K=0)
    assert fit.order == (1, 0, 0) and fit.K == 0 and len(fit.candidates) == 1


def test_fit_arima_works_without_seasonality():
    # e.g. an STI with flat incidence: AIC should not force seasonal terms
    rng = np.random.default_rng(1)
    s = pd.Series(rng.poisson(20, 156), index=pd.date_range("2021-01-03", periods=156, freq="W-SUN"))
    s.attrs["freq"] = "week"
    fit = em.fit_arima(s, max_p=1, max_q=1, max_K=2)
    assert fit.K == 0
    assert abs(fit.forecast(4)["median"].mean() - 20) < 4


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


# --- ARIMAX regressors -------------------------------------------------------------


def _weekly(n=260, start="2018-01-07", values=None):
    idx = pd.date_range(start, periods=n, freq="W-SUN")
    s = pd.Series(values if values is not None else 0, index=idx)
    s.attrs["freq"] = "week"
    return s


def test_holiday_regressors_weekly_and_daily():
    weekly = _weekly(n=60, start="2021-10-03")
    h = em.holiday_regressors(weekly, steps_ahead=4)
    assert len(h) == 64 and list(h.columns) == [
        "holiday_thanksgiving",
        "holiday_christmas",
        "holiday_new_years_day",
    ]
    # Thanksgiving 2021 = Thu Nov 25 -> MMWR week starting Sun Nov 21
    assert h.loc["2021-11-21", "holiday_thanksgiving"] == 1
    assert h["holiday_thanksgiving"].sum() == 2  # 2021 and 2022
    daily = pd.Series(0, index=pd.date_range("2022-12-20", periods=20, freq="D"))
    daily.attrs["freq"] = "day"
    hd = em.holiday_regressors(daily, holidays=["christmas"])
    assert hd["holiday_christmas"].sum() == 1 and hd.loc["2022-12-25", "holiday_christmas"] == 1


def test_holiday_regressors_rejects_monthly_and_unknown():
    monthly = pd.Series(0, index=pd.date_range("2020-01-01", periods=24, freq="MS"))
    monthly.attrs["freq"] = "month"
    with pytest.raises(ValueError, match="monthly"):
        em.holiday_regressors(monthly)
    with pytest.raises(KeyError, match="unknown holiday"):
        em.holiday_regressors(_weekly(n=10), holidays=["festivus"])


def test_day_of_week_regressors():
    daily = pd.Series(0, index=pd.date_range("2022-01-03", periods=14, freq="D"))  # Monday
    daily.attrs["freq"] = "day"
    d = em.day_of_week_regressors(daily, steps_ahead=7)
    assert len(d) == 21
    assert d.iloc[0].sum() == 0  # Monday is the reference
    assert (d.sum(axis=1).iloc[1:7] == 1).all()
    with pytest.raises(ValueError, match="daily"):
        em.day_of_week_regressors(_weekly(n=10))


def test_bin_regressor_sum_and_mean():
    like = _weekly(n=10, start="2022-01-02")
    daily = pd.Series(2.0, index=pd.date_range("2022-01-02", periods=14, freq="D"), name="tests")
    s = em.bin_regressor(daily, like)
    assert list(s["tests"]) == [14.0, 14.0]
    m = em.bin_regressor(daily, like, name="rate", how="mean")
    assert list(m["rate"]) == [2.0, 2.0]
    with pytest.raises(ValueError, match="how"):
        em.bin_regressor(daily, like, how="max")


@pytest.fixture(scope="module")
def arimax_setup():
    """Weekly counts with a known holiday dip (x0.6) and testing elasticity (0.5)."""
    rng = np.random.default_rng(0)
    base = _weekly()
    hol = em.holiday_regressors(base, steps_ahead=8).max(axis=1).rename("holiday_week")
    tests = pd.Series(np.exp(6 + 0.3 * rng.standard_normal(len(hol))), index=hol.index)
    X = pd.concat([hol, np.log1p(tests).rename("log_tests")], axis=1)
    t = np.arange(len(base))
    mu = np.exp(
        np.log(20)
        + 0.8 * np.cos(2 * np.pi * t / 52.18)
        + np.log(0.6) * hol.loc[base.index].to_numpy()
        + 0.5 * (np.log(tests.loc[base.index].to_numpy()) - 6)
    )
    y = _weekly(values=rng.poisson(mu))
    return y, X


def test_fit_arima_exog_recovers_effects(arimax_setup):
    y, X = arimax_setup
    fit = em.fit_arima(y, exog=X, max_p=1, max_q=1, max_K=2)
    assert fit.exog_names == ["holiday_week", "log_tests"]
    eff = fit.exog_effects()
    assert eff.loc["holiday_week", "lower"] < np.log(0.6) < eff.loc["holiday_week", "upper"]
    assert eff.loc["log_tests", "lower"] < 0.5 < eff.loc["log_tests", "upper"]
    assert eff.loc["holiday_week", "pct_change"] < 0
    with pytest.raises(ValueError, match="no exogenous"):
        em.fit_arima(y, order=(0, 0, 0), K=1).exog_effects()


def test_arimax_forecast_needs_future_exog(arimax_setup):
    y, X = arimax_setup
    fit = em.fit_arima(y, exog=X, order=(0, 0, 0), K=1)
    fc = fit.forecast(8)  # future rows stored at fit time
    assert len(fc) == 8 and fc["median"].notna().all()
    with pytest.raises(ValueError):
        fit.forecast(9)
    fc2 = fit.forecast(8, exog=X)  # explicit exog gives the same answer
    np.testing.assert_allclose(fc["median"], fc2["median"])


def test_fit_arima_rejects_collinear_exog(arimax_setup):
    y, X = arimax_setup
    bad = X.assign(dup=2 * X["log_tests"])
    with pytest.raises(ValueError, match="collinear"):
        em.fit_arima(y, exog=bad, order=(0, 0, 0), K=1)
    with pytest.raises(ValueError):
        em.fit_arima(y, exog=X.iloc[10:], order=(0, 0, 0), K=1)  # missing fit rows


def test_backtest_with_exog(arimax_setup):
    y, X = arimax_setup
    bt = em.backtest(
        y,
        lambda tr: em.fit_arima(tr, exog=X, order=(0, 0, 0), K=1),
        horizon=4,
        initial=200,
        step=10,
    )
    assert len(bt) > 0 and bt["median"].notna().all()
