# Ensemble size and the apparent skill of postprocessed six-hour precipitation forecasts

Wanfeng Ding, Pengxin Lin, Kaicheng Huang, and Hanif Bhuiyan

This repository accompanies the manuscript *Ensemble Size and the Apparent Skill of Postprocessed Six-Hour Precipitation Forecasts*. It complements the earlier [EarthArXiv preprint](https://doi.org/10.31223/X53N65).

## Version 7.4

Use the [v7.4 release](https://github.com/WillisDin/jmr-ensemble-size-precipitation/releases/tag/v7.4) for the version cited in the manuscript. The release includes the author's analysis scripts, the reported [article and supplementary tables](article_tables/), the [26 fitted censored, shifted gamma regression coefficients](baseline/results/parameters.csv), and derived verification scores and diagnostics. See [the public-edition notes](EDITION.md) for data provenance, setup, and input requirements.

## Reproduce the tables

With Python 3.12 and NumPy, pandas, SciPy and PyArrow installed, run the following at the repository root in a writable copy.

```sh
python -B check.py
```

The script regenerates the tabulated outputs from stored scores and runs the individual numerical checks. The regenerated tables are written to `rebuilt_tables/`. The figure scripts require Matplotlib. Replaying the full source-data experiments and plots also requires inputs from the original providers.

## Source data

See the [data access instructions](data_access/README.md), [archive workflow](ARCHIVE_WORKFLOW.md), and [provider notices](external/DATA_NOTICES.md). This edition includes analysis outputs and input-retrieval instructions. Obtain original observations, forecast fields, and reanalysis data from the providers under their terms. The compact release omits the packaged observation and reanalysis arrays and the station-level reporting extracts listed in the edition notes.
