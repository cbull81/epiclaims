"""epiclaims — granular, disclosure-aware disease surveillance from claims.

Typical pipeline::

    import epiclaims as ec
    data = ec.synthetic.generate_synthetic_data()          # or your adapter
    cases = ec.build_episodes(data.claims, ec.diseases.COVID19)
    cases = ec.add_comorbidities(cases, data.claims, data.chronic_conditions)
    cases = ec.add_complications(cases, data.claims, outcomes=data.outcomes)
    ts = ec.case_time_series(cases, freq="week", by=["state", "compl_death"])
    public = ec.apply_cell_suppression(ts)                  # explicit, opt-in
"""

from . import diseases, synthetic
from .comorbidities import (
    ELIXHAUSER_MEASURES,
    add_comorbidities,
    elixhauser_definitions,
    flag_chronic_conditions,
    flag_comorbidities,
    flag_elixhauser,
)
from .complications import (
    add_complications,
    flag_code_complications,
    flag_inpatient_escalation,
    flag_mortality,
)
from .definitions import CaseDefinition, ComorbidityDefinition, ComplicationDefinition
from .episodes import build_episodes
from .matcher import CodeMatcher
from .plotting import plot_forecast, plot_prevalence, plot_time_series
from .schema import (
    CanonicalData,
    SchemaError,
    validate_chronic_conditions,
    validate_claims,
    validate_outcomes,
)
from .suppression import apply_cell_suppression
from .timeseries import case_time_series, mmwr_week

__version__ = "0.1.0.dev0"

__all__ = [
    "CanonicalData",
    "CaseDefinition",
    "CodeMatcher",
    "ComorbidityDefinition",
    "ComplicationDefinition",
    "ELIXHAUSER_MEASURES",
    "SchemaError",
    "add_comorbidities",
    "add_complications",
    "apply_cell_suppression",
    "build_episodes",
    "case_time_series",
    "diseases",
    "elixhauser_definitions",
    "flag_chronic_conditions",
    "flag_code_complications",
    "flag_comorbidities",
    "flag_elixhauser",
    "flag_inpatient_escalation",
    "flag_mortality",
    "mmwr_week",
    "plot_forecast",
    "plot_prevalence",
    "plot_time_series",
    "synthetic",
    "validate_chronic_conditions",
    "validate_claims",
    "validate_outcomes",
]
