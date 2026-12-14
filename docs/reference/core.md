# Core API

Everything on this page is available from the top-level package (`import epiclaims as ec`).

## Data model

::: epiclaims.schema.CanonicalData

::: epiclaims.schema.SchemaError

::: epiclaims.schema.validate_claims

## Definitions

::: epiclaims.matcher.CodeMatcher

::: epiclaims.definitions.CaseDefinition

::: epiclaims.definitions.ComorbidityDefinition

::: epiclaims.definitions.ComplicationDefinition

## Built-in diseases

`ec.diseases.COVID19`, `CHLAMYDIA`, `SALMONELLOSIS` and `INFLUENZA` are `CaseDefinition`
instances. Their codes, windows and sources are documented in
[Disease definitions](../guide/diseases.md).

## Episodes

::: epiclaims.episodes.build_episodes

## Comorbidities

::: epiclaims.comorbidities.add_comorbidities

::: epiclaims.comorbidities.flag_comorbidities

::: epiclaims.comorbidities.flag_elixhauser

::: epiclaims.comorbidities.flag_chronic_conditions

::: epiclaims.comorbidities.elixhauser_definitions

## Complications

::: epiclaims.complications.add_complications

::: epiclaims.complications.flag_code_complications

::: epiclaims.complications.flag_inpatient_escalation

::: epiclaims.complications.flag_mortality

## Time series and suppression

::: epiclaims.timeseries.case_time_series

::: epiclaims.timeseries.mmwr_week

::: epiclaims.suppression.apply_cell_suppression

## Plotting

::: epiclaims.plotting.plot_time_series

::: epiclaims.plotting.plot_prevalence

::: epiclaims.plotting.plot_forecast

## Synthetic data

::: epiclaims.synthetic.generate_synthetic_data
