# Station checks and Dutch transfer

This directory covers the earlier Dutch exercise. For the extension see [regional](../regional/README.md).

This is the numerical supplement. The daily 2021 transfer scores are in reference/. The complete forecast and observation extracts are excluded. See DATA_NOTICES.md, LICENSE_TIGGE.txt and LICENSE_EUPPBench.txt for attribution and usage conditions. The analysis plan and the two object manifests document this version of the study.

## Restoring the inputs

These steps are only for rebuilding the compact inputs from their upstream sources. Use the external/ directory in a clean copy after preparing package/inputs_local/evidence as described in EDITION.md. The scripts are already in place. Work in a disposable copy because ingestion rewrites the local sources.csv manifest. Keep the original ZIP for comparison. Review source conditions first. The online scripts require curl and a system LZ4 library. The original WeatherBench reads amounted to approximately 35.5 GB of compressed data ranges. GCS generation numbers and access times can change independently of numerical values.

```sh
python knmi.py
python historical_knmi.py
python bridge_fetch.py
python fetch_wb.py 4
python ingest.py
python hourly.py
python slice_north.py
python transfer.py
```

The source refresh scripts use the original public URLs, day and lead indices, partial Zarr reads, generation checks and Blosc decoding. They will create missing directories as needed. Verify the two download summaries report zero misses before ingestion. `ingest.py` builds `stations.npz` only when it is absent. `slice_north.py` checks the complete 2021 station extraction and writes a new northern-cell slice. The refresh was not repeated during offline verification. If the upstream schema or station series change, retain both versions and investigate any differences.

The GCS range decoder needs liblz4. The shell downloaders need curl. For the KNMI reconstruction alone, run `python -B knmi.py`, `python -B historical_knmi.py` and `python -B hourly.py` in that order after restoring the EUPPBench inputs. The WeatherBench downloads are unnecessary for this step. The joint refit uses the new external/knmi_replacement.csv.gz file.

## Verification after restoration

Once source retrieval and extraction are complete, run `python -B run_offline.py` from this folder. It compares eight output tables against the study tables, checks the unique keys, row count, annual counts and annual totals of the KNMI replacement series, and validates the object paths and member indices. This version omits the original station-day replacement series, so the annual check cannot establish identity at individual hours. Retrieval timestamps can change. An updated remote generation or a revised national series can cause a difference from this archive.
