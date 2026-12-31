# Public reproducibility edition, v7.4

This edition provides the author-created analysis code, manuscript tables, fitted model coefficients, verification score panels, and derived numerical results. Original input providers and retrieval steps are documented in [the archive workflow](ARCHIVE_WORKFLOW.md), [source-data instructions](data_access/README.md), and [provider notices](external/DATA_NOTICES.md).

The original project workflow uses additional source inputs for some analyses and plots. This release omits the two DWD station arrays under `dwd/local/`, the two ERA5 field arrays under `events/data/`, the individual precipitation values in `qc/tables/amount_exceptions.csv`, and the station-by-time reporting mask in `qc/tables/record_mask.csv.gz`. Recover upstream data from the provider archives using the relevant instructions before running scripts that need those inputs.

The two Parquet panels in `package/inputs_local/results/` contain calculated losses, probabilities, thresholds and event labels. They do not contain the original precipitation amounts or forecast member values. The compressed CSV panels for the regional and reporting analyses contain calculated verification scores.

Figure and source data acknowledgements are described in [the methodological workflow](ARCHIVE_WORKFLOW.md) and the [data notices](external/DATA_NOTICES.md). The third-party data notices are retained with the relevant files and documentation.
