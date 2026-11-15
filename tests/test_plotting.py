import pytest
from matplotlib.axes import Axes

import epiclaims as ec


@pytest.fixture(scope="module")
def cases(synth):
    c = ec.build_episodes(synth.claims, ec.diseases.COVID19)
    c = ec.add_comorbidities(c, synth.claims)
    return ec.add_complications(c, synth.claims, outcomes=synth.outcomes)


def test_time_series_plot(cases):
    assert isinstance(ec.plot_time_series(ec.case_time_series(cases)), Axes)
    ax = ec.plot_time_series(ec.case_time_series(cases, by="state"))
    assert len(ax.get_lines()) == cases.state.nunique()


def test_time_series_refuses_suppressed_and_spaghetti(cases):
    ts = ec.case_time_series(cases, by="state")
    with pytest.raises(TypeError):
        ec.plot_time_series(ec.apply_cell_suppression(ts), by="state")
    with pytest.raises(ValueError):
        ec.plot_time_series(ec.case_time_series(cases, by="zip"), max_groups=2)


def test_prevalence_plot(cases):
    ax = ec.plot_prevalence(cases, prefix="comorb_elix_", top_n=10)
    assert isinstance(ax, Axes) and len(ax.patches) == 10
    ax = ec.plot_prevalence(cases, ["compl_death", "compl_inpatient_escalation"])
    assert len(ax.patches) == 2
