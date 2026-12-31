# Data provenance and notices

## ECMWF ensemble forecasts distributed via WeatherBench 2

We acknowledge the TIGGE archive and the European Centre for Medium-Range Weather Forecasts (ECMWF). The extracted IFS ensemble data were accessed through the WeatherBench 2 public collection `gs://weatherbench2/datasets/ifs_ens/2018-2022-1440x721.zarr`. The CSV source lists here and in regional/results provide the actual object URLs and acquisition timestamps. The accompanying archive notice is reproduced in `LICENSE_TIGGE.txt`.

Copyright © 2018–2022 European Centre for Medium-Range Weather Forecasts (ECMWF). Years identify the forecast initializations used here.

Source [www.ecmwf.int](https://www.ecmwf.int). This data is published under a Creative Commons Attribution Non-Commercial 4.0 International (CC BY NC 4.0). [Licence text](https://creativecommons.org/licenses/by-nc/4.0/legalcode).

ECMWF does not accept any liability whatsoever for any error or omission in the data, their availability, or for any loss or damage arising from their use.

WeatherBench 2 distributes an archive prepared from ECMWF forecasts. The author-side extracts retain selected times, members, grid cells and metadata. The scripts difference accumulated precipitation, convert units, test alternative quality-control settings, select member subsets and calculate scores. The distributed extracts retain the conditions in `LICENSE_TIGGE.txt`, including attribution, non-commercial use and the TIGGE acknowledgement. Do not assign an unrestricted blanket licence to this bundle.

## KNMI hourly observations

Source [Royal Netherlands Meteorological Institute, KNMI](https://daggegevens.knmi.nl/klimatologie/uurgegevens). After source restoration the KNMI headers, measurement definitions and caveats are preserved in the full 2018 and 2021 monthly files. The historical evening subset retains the station, date, UTC hour and RH value, including trace codes and missing entries. Six-hour totals and matching flags are derived by the authors. KNMI warns that station relocations and changes to observational methods can render these series inhomogeneous. This analysis does not estimate climate trends.

## EUPPBench

[Demaeyer et al., EUPPBench v1.0](https://doi.org/10.5194/essd-15-2635-2023) and [station archive](https://doi.org/10.5281/zenodo.7708362). EUPPBench data used here are read from the separate parent reproduction package. Their provider notice is in `LICENSE_EUPPBench.txt`. Its terms apply to those sources independently of the WeatherBench 2 TIGGE notice.

See also [DWD](../dwd/README.md) for the German source, modifications and CC BY 4.0 attribution, and [KNMI](../knmi/README.md) for Dutch totals during the extension.
