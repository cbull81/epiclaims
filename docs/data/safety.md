# Data safety

!!! danger "Real CMS data must never be committed"
    Real CMS data must never appear in the repository: not in tests, fixtures, CI or example
    notebooks. This is required by CMS DUA restrictions on research-identifiable files.

How the project enforces this:

- The test suite runs entirely on synthetic data. Adapter tests use tiny hand-made files in
  the CMS layout, never real extracts or downloads.
- `.gitignore` excludes `*.rif`, `*.dua` and `data/real/`, plus the folders where the CMS
  synthetic PUF and Synthea output are stored (`data/synthetic_cms/`, `data/synthea/`).
- Data from the built-in generator is marked synthetic in every ID and table.

When you work with real RIFs:

- Keep extracts in your DUA-approved environment, outside the repository.
- Treat case-level output (one row per beneficiary episode) as identifiable.
- Apply [small-cell suppression](../guide/time-series.md#small-cell-suppression) and your
  institution's disclosure review before any output leaves the DUA environment.
