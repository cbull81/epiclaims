# Limitations and roadmap

## Out of scope for v1

- **ICD-10-CM only.** No ICD-9-CM, so claims before October 2015 are not supported.
- **Elixhauser only.** No Charlson index.
- **No maps.** No choropleth mapping; there is no geospatial dependency stack.
- **Counts only.** No rate computation; bring your own enrollment denominator.
- **No CLI**, and no `polars` support.
- **CMS Carrier RIFs** are not yet supported by the real-data adapter (the synthetic-PUF
  adapter does read carrier claims).

## Roadmap

- ICD-9-CM support, for pre-October-2015 Medicare claims
- Charlson comorbidity index as a second comorbidity option
- Choropleth mapping
- CMS RIF: Carrier file support
