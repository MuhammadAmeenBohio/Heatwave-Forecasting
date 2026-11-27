# Heatwave Forecasting for Pakistan with Google Earth Engine

**Predict** which Pakistani districts will have a heatwave month 1–5 months ahead, **using**
Google Earth Engine climate data, **so that** disaster authorities **can** prepare the right
districts early. The study covers 119 districts of Pakistan, 1990–2025.

---

## Contents

| File | What it is |
|---|---|
| `Heatwave_Seasonal_Forecast.ipynb` | **Main notebook**: label, features, 4 models, 2 baselines, 2 evaluation protocols, plots, SHAP |
| `pak_climate_full_1990_2025.parquet` | Merged daily dataset: 119 districts × 36 years × 365 days = 1,563,660 rows |
| `pak_districts_gaul2015_clean.geojson` | District boundaries (FAO GAUL 2015) |

## How to run

1. Upload `pak_climate_full_1990_2025.parquet` to Google Drive, either at `MyDrive/` or
   `MyDrive/gee_exports_full/`.
2. Open `Heatwave_Seasonal_Forecast.ipynb` in Google Colab and run all cells. The first cell
   installs `imbalanced-learn`, `shap` and `lightgbm` and mounts Drive.
3. Runtime is about 30–40 minutes on a standard Colab CPU. SVM is the slowest model.

The notebook also runs locally if the parquet file sits next to it.

---

## Data (all from Google Earth Engine)

| Source | Earth Engine collection | Used for |
|---|---|---|
| ERA5-Land daily | `ECMWF/ERA5_LAND/DAILY_AGGR` | temperature, dewpoint, skin temperature, soil moisture, precipitation, evaporation, radiation, heat fluxes |
| MERRA-2 | `NASA/GSFC/MERRA/slv/2` | 500 and 850 hPa geopotential height, 500 hPa vertical velocity, sea-level pressure, total column water vapour |
| SRTM | SRTM digital elevation model | district mean elevation and slope |
| MODIS land cover | MODIS land cover type | urban fraction |

Values are averaged over each district polygon (GAUL 2015, 119 districts; Gilgit-Baltistan and
AJK are not in this boundary set).

## The prediction task

**Unit:** one district in one month, April to September.

**Label:** `heatwave = 1` if the month contains a heatwave, defined with the
Pakistan NDMA criteria:

- **hot day:** daily maximum temperature ≥ 40 °C in the plains, or ≥ 30 °C in hilly districts
  (district mean elevation ≥ 600 m; 44 hilly, 75 plains)
- **heatwave:** 3 or more consecutive hot days

About 54% of district-months are heatwave months.

**Lead time:** how many months ahead the forecast is made. At lead *k*, the model sees only data
from month *m − k*. For example, a lead-3 forecast for June uses data up to the end of March.

**Predictors (22):**

| Group | Features |
|---|---|
| Weather (16) | monthly anomalies of the GEE variables from month *m − k*: `(value − district-month mean) / district-month std`, with the normals from 1990–2012 |
| Persistence (1) | `hw_days_lag`: heatwave days in month *m − k* |
| Climatology (1) | `clim`: how often this district had a heatwave in this calendar month, 1990–2012 |
| Static (3) | elevation, slope, urban fraction |
| Season (1) | target month |

`clim` uses only 1990–2012 labels, and each training row leaves its own year out, so it carries
no information from the validation or test years.

## Models and baselines

| Model | Imbalance handling |
|---|---|
| Logistic Regression | `class_weight='balanced'` |
| SVM (RBF) | `class_weight='balanced'` |
| Balanced Random Forest | balanced bootstrap samples |
| LightGBM | `is_unbalance=True` |

Every model outputs a probability. The yes/no threshold is chosen on the validation years to
maximise balanced accuracy, then applied unchanged to the test years.

**Baselines** (not trained):

- **Climatology:** predict from the district-month historical heatwave frequency.
- **Persistence:** predict from last month's heatwave days.

A model is only useful if it beats climatology.

## Evaluation protocols

Splits are always by year, never random. A random split would put the same physical heatwave in
both training and test.

| | Train | Validation | Test |
|---|---|---|---|
| **Protocol A** (temporal) | all 119 districts, 1990–2012 | all districts, 2013–2018 | all districts, 2019–2025 |
| **Protocol B** (spatial + temporal) | North-West Frontier, FATA, Punjab, Islamabad, 1990–2012 (72 districts) | Balochistan, 2013–2018 (26) | **Sindh, 2019–2025 (21)** |

Protocol B tests whether a model trained in the north transfers to a province it has never seen.
Its years are also disjoint from training, because neighbouring provinces share the same weather
on the same day. Protocol B is run twice: with and without the static features.

**Metrics:** balanced accuracy (main), ROC-AUC, recall, precision, F1, false negative rate (missed
heatwaves) and false positive rate (false alarms).

---

## Results

Balanced accuracy on the test years:

**Protocol A: all districts, 2019–2025**

| Model | Lead 1 | Lead 2 | Lead 3 | Lead 4 | Lead 5 |
|---|---|---|---|---|---|
| LightGBM | **0.884** | 0.850 | 0.870 | 0.853 | 0.866 |
| Balanced Random Forest | 0.878 | 0.863 | 0.862 | 0.863 | 0.869 |
| Logistic Regression | 0.876 | **0.868** | 0.864 | 0.864 | **0.873** |
| SVM | 0.867 | 0.831 | 0.852 | 0.853 | 0.869 |
| *Climatology* | *0.867* | *0.867* | *0.867* | *0.867* | *0.867* |
| *Persistence* | *0.747* | *0.565* | *0.528* | *0.497* | *0.500* |

**Protocol B: trained in the north, tested on Sindh 2019–2025**

| Model | Lead 1 | Lead 2 | Lead 3 | Lead 4 | Lead 5 |
|---|---|---|---|---|---|
| Logistic Regression | **0.890** | **0.890** | **0.888** | 0.854 | 0.875 |
| Balanced Random Forest | 0.873 | 0.873 | 0.869 | 0.870 | 0.871 |
| LightGBM | 0.870 | 0.865 | 0.867 | 0.846 | 0.866 |
| SVM | 0.862 | 0.819 | 0.870 | 0.826 | 0.868 |
| *Climatology* | *0.878* | *0.878* | *0.878* | *0.881* | *0.881* |
| *Persistence* | *0.740* | *0.573* | *0.498* | *0.473* | *0.464* |

## Key findings

1. **All four models predict heatwave months well** (balanced accuracy about 0.85–0.89).
2. **Most of that skill is climatology.** Under fixed thresholds, heatwave occurrence is largely
   set by location and season, so the climatology baseline alone reaches about 0.87. The models
   add a small amount at a 1-month lead and are roughly level with climatology at 2–5 months.
3. **Persistence fails beyond one month**, so the models are not just repeating the previous month.
4. **The models transfer to an unseen province.** Trained without Sindh, Logistic Regression reaches
   0.89 on Sindh at leads 1–3. Year-bootstrap confidence intervals on Sindh are wide (about
   ±0.06 on the false negative rate), so the test set cannot detect a transfer cost smaller than
   about 0.05.
5. **Robustness:** Logistic Regression and LightGBM keep their skill across protocols and without
   static features. SVM is the least robust, and Balanced Random Forest loses about 0.02 without
   the static features.
6. **What the models rely on (SHAP):** `clim`, previous-month heatwave days and the calendar month
   dominate. Among weather predictors, a wet preceding month lowers heatwave risk and a warm one
   raises it. The Protocol B LightGBM also leans on elevation, because Sindh lies below the
   elevation range of the training provinces. This shifts all Sindh predictions upward without
   changing their ranking.

## Limitations
- **Short test period.** Seven test years give coarse confidence intervals. Differences of about
  0.01 between models are within year-to-year noise.
- **District averages.** Values are district means, so they read lower than single weather
  stations (Jacobabad's well-known 51 °C+ readings come from its station).
- **Hilly/plains split.** Districts are classed by mean elevation, so a district can count as hilly
  while its main town is on a hot plain (for example Sibi, mean elevation 912 m).
- **Label meaning.** The fixed NDMA thresholds make many summer months near-certain heatwaves in
  the southern plains. This is why climatology is such a strong baseline.
