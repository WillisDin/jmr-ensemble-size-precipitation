# Annual changes and influence of individual forecasts

[Annual estimates](annual.csv) use all available stations in the 126-site network and separate the three later initialization years. The [original regional analysis](../regional/README.md) defined a block of four consecutive starts, sampled four days apart. The two- and seven-start blocks used here for each year are retrospective sensitivity checks. The 5000 paired circular resamples preserve the number of initializations within each quarter, with sites fixed. The reported 95% percentile intervals are pointwise. The annual estimates and the pooled analysis share cases.

* The column delta is the change in mean threshold-weighted CRPS in mm when 50 inputs are reduced to 11. Ratio divides this change by the expected empirical score increment. The columns skill_pp and fixed_pp give skill changes in percentage points using the same-size and fixed full-size empirical references, respectively. D is the full-input loss minus the adjusted raw score in mm. Suffixes lo and hi give interval limits.
* All 18 annual same-size skill point estimates follow the corresponding pooled direction. For CSG at +48 h in 2019, the shift was +0.527 percentage points. The lower limits were +0.005, −0.028 and +0.021 for blocks of two, four and seven starts. Evidence for a gain that year is sensitive to block length. The four-start intervals for the analog loss change include zero at +24 h in 2020 and +48 h in 2019.
* [Single-start omissions](influence.csv) rank the 275 initializations by the absolute change in pooled +24 h CSG D after each omission. Omission of 9 August 2019 reduced the magnitude from 0.004462 to 0.002305 mm. The forecast remains in the pooled analysis.
* The [station file](../regional/results/stations.csv) places all 51 added German sites east of 10.60°E and all 47 previously used German sites west of 10.45°E. The transfer test jointly changes site membership and geography.

Run from the extracted archive root with Python, pandas and NumPy. The first command verifies both tables and checks the four-start estimates and single-omission range against the original regional results. The optional second command writes both tables to a new directory. The calculations require the two compressed station score files in regional/scores, summary.csv and leave_one.csv in regional/inference, and the scripts regional/common.py and regional/extract.py.

```sh
python -B year7/check.py
python -B year7/check.py rebuilt_annual
```
