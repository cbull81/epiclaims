import pandas as pd
import pytest

import epiclaims as ec


def _df():
    return pd.DataFrame({"zip": list("abcdef"), "count": [0, 1, 10, 11, 12, 500]})


def test_threshold_behaviour():
    out = ec.apply_cell_suppression(_df())
    assert out["count"].tolist() == ["0", "<11", "<11", "11", "12", "500"]
    assert out.suppressed.tolist() == [False, True, True, False, False, False]


def test_options():
    out = ec.apply_cell_suppression(_df(), threshold=5, placeholder="*", suppress_zero=True)
    assert out["count"].tolist() == ["*", "*", "10", "11", "12", "500"]


def test_input_not_modified():
    df = _df()
    ec.apply_cell_suppression(df)
    assert df["count"].tolist() == [0, 1, 10, 11, 12, 500]


def test_aggregation_never_suppresses_automatically(synth):
    cases = ec.build_episodes(synth.claims, ec.diseases.SALMONELLOSIS)
    ts = ec.case_time_series(cases, by="zip")
    assert pd.api.types.is_integer_dtype(ts["count"])
    assert ((ts["count"] > 0) & (ts["count"] < 11)).any()  # small cells visible


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_bad_threshold(bad):
    with pytest.raises(ValueError):
        ec.apply_cell_suppression(_df(), threshold=bad)


def test_missing_column():
    with pytest.raises(KeyError):
        ec.apply_cell_suppression(_df(), count_col="n")
