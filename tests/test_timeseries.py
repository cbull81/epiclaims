import pandas as pd
import pytest

import epiclaims as ec


@pytest.mark.parametrize(
    "date,year,week",
    [
        ("2021-01-03", 2021, 1),
        ("2021-01-02", 2020, 53),
        ("2024-12-29", 2025, 1),
        ("2025-01-01", 2025, 1),
        ("2022-01-01", 2021, 52),
        ("2023-12-31", 2024, 1),
    ],
)
def test_mmwr_week(date, year, week):
    r = ec.mmwr_week(pd.Series([pd.Timestamp(date)])).iloc[0]
    assert (r.mmwr_year, r.mmwr_week) == (year, week)
    assert r.mmwr_week_start.day_of_week == 6  # Sunday


def _cases():
    return pd.DataFrame(
        {
            "case_anchor_date": pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-20", "2022-02-15"]),
            "zip": ["48101", "48102", "48101", "48101"],
            "comorb_x": [True, False, True, True],
            "compl_y": [False, False, True, False],
        }
    )


def test_weekly_with_zero_fill():
    ts = ec.case_time_series(_cases())
    assert ts["count"].sum() == 4
    assert (ts.period_start.diff().dropna() == pd.Timedelta(days=7)).all()
    assert (ts["count"] == 0).any()
    assert {"mmwr_year", "mmwr_week"} <= set(ts.columns)


def test_arbitrary_multi_dimension_stratification():
    ts = ec.case_time_series(_cases(), freq="month", by=["zip", "comorb_x", "compl_y"])
    assert ts["count"].sum() == 4
    combos = ts[["zip", "comorb_x", "compl_y"]].drop_duplicates()
    assert len(combos) == 3  # observed strata
    assert len(ts) == 3 * 2  # x two months, zero-filled
    jan = ts[(ts.period_start == "2022-01-01") & (ts.zip == "48101") & ts.comorb_x & ~ts.compl_y]
    assert jan["count"].item() == 1


def test_no_zero_fill_and_day_freq():
    ts = ec.case_time_series(_cases(), freq="day", fill_zeros=False)
    assert len(ts) == 4 and (ts["count"] == 1).all()


def test_explicit_range():
    ts = ec.case_time_series(_cases(), freq="month", start="2021-12-01", end="2022-03-31")
    assert ts.period_start.dt.month.tolist() == [12, 1, 2, 3]


def test_missing_values_form_their_own_stratum():
    c = _cases()
    c["compl_death"] = pd.array([True, pd.NA, False, pd.NA], dtype="boolean")
    ts = ec.case_time_series(c, freq="month", by="compl_death", fill_zeros=False)
    assert ts["count"].sum() == 4
    assert ts.compl_death.isna().any()


def test_bad_inputs():
    with pytest.raises(KeyError):
        ec.case_time_series(_cases(), by="nope")
    with pytest.raises(ValueError):
        ec.case_time_series(_cases(), freq="year")


def test_flu_seasonality_on_synthetic(synth):
    cases = ec.build_episodes(synth.claims, ec.diseases.INFLUENZA)
    ts = ec.case_time_series(cases, freq="month")
    by_month = ts.groupby(ts.period_start.dt.month)["count"].sum()
    assert by_month[[12, 1, 2]].sum() > 3 * by_month[[6, 7, 8]].sum()
