# Predicting Urban Noise in Princeton from the Built Environment

> **Key question:** *Can characteristics of the built environment explain measurable variation in urban noise?*

![Website](princeton_noise_website_screenshot.png)

This project combines **217 hand-collected noise measurements** around Princeton, NJ with GIS data on roads,
traffic, buildings, parking, green space, trees, water and railways, then trains and tests models that predict noise
at places that were **not** measured.

**Headline result.** A one-feature **Traffic Index** (traffic volume spread over distance from nearby roads) explains
about **45% of the variation in noise at places the model has never seen** (R² ≈ 0.45), cutting the typical error from
**7.7 dB to 5.7 dB**. That is a big win for a problem this hard: the recorder stores no timestamps, the same spot swings
by several dB with who walks by, and the data covers only about 1.9 km × 1.3 km. Sites a few metres apart already
differ by 3–4 dB, which caps what *any* model can reach at roughly R² 0.7–0.8.

| Model | Random 80/20 split (median of 1,000) | Spatial hold-out (8 regions) | Typical error on unseen regions |
|---|---|---|---|
| Predict the average | 0.00 | 0.00 | 7.7 dB |
| **Traffic Index (1 feature)** | **0.45** | **0.45** (0.43–0.49 across all layouts) | **5.7 dB** |
| Ridge, 47 features (the proposal's model) | 0.67 | 0.03 (−0.10 to 0.33 across layouts) | 7.5 dB |
| Ridge, 45 built-environment features, no traffic | 0.66 | 0.22 (−0.04 to 0.41 across layouts) | 6.8 dB |

"Skill" is an out-of-sample R² measured against simply predicting the average level (0 = no better than the average, 1 = perfect).

![Random vs spatial validation](figures/png/fig06_random_vs_spatial.png)

What the comparison shows:

1. **The Traffic Index is robust.** About 0.45 under every splitting scheme (95% interval on the primary spatial test 0.15–0.63; label-shuffle test p ≈ 0.005).
2. **The two-way validation design from the proposal did its job.** The 47-feature Ridge looks excellent on a random split (0.67) because a random test site almost always has a training site a few metres away. On genuinely unseen regions it falls to between −0.10 and 0.33 depending on where the region borders fall.
3. **Traffic and roads are the signal that transfers.** Ridge on traffic features alone scores 0.32 and on road features 0.24; buildings, parking, green space and water/rail do not yet transfer at this sample size.

---

## Contents

- [How this maps to the project proposal](#how-this-maps-to-the-project-proposal)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Data](#data)
- [Method in brief](#method-in-brief)
- [Results and figures](#results-and-figures)
- [Interpretation](#interpretation)
- [Limitations and next steps](#limitations-and-next-steps)
- [Reproducibility](#reproducibility)

## How this maps to the project proposal

| Proposal item | Where it lives |
|---|---|
| Combine hand-collected noise data with environmental data: roads, parking, buildings, trees, green space, land use | `src/princeton_noise/features.py` builds 47 features from OpenStreetMap plus traffic data; feature dictionary in [`docs/FEATURES.md`](docs/FEATURES.md) |
| Investigate whether OpenStreetMap, supplemented by Mercer County / NJ data, is the best fit | `scripts/00_audit_data.py` → `results/data_audit.csv`; discussion in [`docs/DATA.md`](docs/DATA.md) |
| Linear / Ridge regression as the first model | `src/princeton_noise/models.py` (`make_ridge`), penalty tuned by nested cross-validation |
| Random split, about 80% train / 20% test | `splits.random_splits`, repeated 1,000 times plus a single seed-42 split and 5-fold × 20 |
| Spatial cross-validation on unseen geographic regions | `splits.kmeans_regions`, `grid_regions`, `leave_one_region_out` (k = 5/8/12, grids, buffered variants) |
| Compare random vs. geographic hold-out | Figure 6 and the results table above |
| Key question: does the built environment explain noise variation? | Results below: yes for traffic and roads, with a clear ceiling; the other groups need more data |
| Stretch goal: predict beyond measured places | `scripts/04_predict_surface.py` predicts across the surveyed area (Figure 18); county-wide steps in [Next steps](#limitations-and-next-steps) |
| Also requested: a one-feature Traffic-Index model | `traffic.TrafficIndex` and `models.traffic_index` |

## Quick start

```bash
git clone <your-repo-url> && cd princeton-noise-prediction
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                                       # about 3 minutes; or: python run_all.py --quick
pytest                                                  # 15 unit tests
```

`run_all.py` executes the numbered scripts in order. Each can also be run alone:

| Step | Script | Produces |
|---|---|---|
| 0 | `scripts/00_audit_data.py` | `results/data_audit.csv` |
| 1 | `scripts/01_build_features.py` | `results/features.csv`, `results/roads_with_traffic.gpkg` |
| 2 | `scripts/02_evaluate_models.py` | `results/evaluation_results.json`, `primary_predictions.csv`, `per_region_metrics.csv`, `headline_table.md` |
| 3 | `scripts/03_robustness_checks.py` | `results/robustness_results.json` |
| 4 | `scripts/04_predict_surface.py` | `results/prediction_surface.csv` |
| 5 | `figures/code/run_all_figures.py` | `figures/png/*.png`, `figures/svg/*.svg` |

## Repository layout

```
princeton-noise-prediction/
├── README.md
├── run_all.py                  one command, whole pipeline
├── requirements.txt, pyproject.toml
├── data/
│   ├── Princeton_Noise_Data.json       your 217 measurements (the only file outside external_data/)
│   └── external_data/                  every dataset used for features
│       ├── osm_princeton.gpkg                  OpenStreetMap: roads, buildings, parking, green, trees, railways, water, land use
│       ├── njdot_traffic_counts_aadt_mercer.csv   NJDOT count stations (vehicles/day) with coordinates
│       ├── mercer_njdot_functional_class.geojson  NJDOT road functional class
│       ├── dvrpc_traffic_count_locations.csv      DVRPC counts by street name
│       └── mercer_county_boundary.geojson         county outline
├── src/princeton_noise/        the library (one responsibility per module)
│   ├── config.py               paths and constants
│   ├── io.py                   readers for every dataset
│   ├── traffic.py              traffic volume per road + the Traffic Index
│   ├── features.py             feature engineering and feature groups
│   ├── splits.py               random and spatial train/test schemes
│   ├── models.py               mean baseline, Traffic-Index, Ridge, random forest
│   ├── metrics.py              skill, RMSE, region bootstrap, within-tolerance
│   ├── evaluation.py           cross-validation driver, permutation test
│   ├── diagnostics.py          semivariogram, session effects, coefficient stability
│   ├── dataset.py              loads the feature table and the model line-up
│   └── plotting.py             palette, basemap, PNG+SVG saving
├── scripts/                    numbered pipeline steps (thin wrappers around the library)
├── figures/
│   ├── code/                   one script per figure (+ run_all_figures.py)
│   ├── png/                    rendered figures
│   └── svg/                    editable vector versions
├── results/                    all generated tables and JSON
├── docs/                       METHODOLOGY.md, FEATURES.md, DATA.md
└── tests/                      unit tests (splits, metrics, models, traffic)
```

## Data

| Dataset | Used for |
|---|---|
| Hand-collected noise (217 sites, average dB, min/max dB, GPS) | Prediction target |
| OpenStreetMap (roads, buildings, parking, green space, woodland, trees, water, railway) | Distances, area shares and road lengths around each site |
| NJDOT AADT count stations | Traffic volume on nearby roads |
| NJDOT functional class | Default traffic volume for roads without a count |
| DVRPC counts | Traffic volume by street name |
| Mercer County boundary | Study-area context (Figure 1) and frame for the county-wide extension |

Details, coverage numbers and the OpenStreetMap suitability review: [`docs/DATA.md`](docs/DATA.md).

## Method in brief

1. **Features.** Around each site: distances to roads, buildings, parking, green space, woodland, trees, water, rail; shares of buildings / parking / green / woodland and road length within 30, 60, 120 and 250 m; tree counts; nearest-road class and traffic. 47 model features in total.
2. **Traffic Index (one feature).** For every road vertex within 1 km, add *vehicles per day ÷ (distance² + 5²)*; take 10·log10 of the sum. This is the line-source idea that many independent vehicles spread sound energy as 1/d². No parameters are tuned; the model is a straight-line fit of noise on the index (slope 1.29 dB per index dB, 95% interval 0.78–1.61, bracketing the physical value of about 1).
3. **Ridge.** Features standardised on training data only; penalty chosen by inner cross-validation that mirrors the outer scheme (random inner folds for random splits, geographic inner folds for spatial splits).
4. **Validation.** Random: 80/20 × 1,000, one seed-42 split, 5-fold × 20. Spatial: hold out whole regions (k-means k = 5/8/12 with 30 layouts each, 250/400/600 m grids with random offsets, and 100–300 m buffers). Primary scheme, fixed in advance: 8 k-means regions, seed 0.
5. **Uncertainty.** Bootstrap over regions (respecting spatial dependence) and a 200-shuffle permutation test.

Full description: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Results and figures

All figures exist as PNG (`figures/png`) and editable SVG (`figures/svg`); each has its own script in `figures/code`.

### The study and the data

| | |
|---|---|
| ![](figures/png/fig01_study_area_context.png) **Fig 1** study area within Mercer County | ![](figures/png/fig02_measurement_map_regions.png) **Fig 2** measurements and the 8 spatial hold-out regions |
| ![](figures/png/fig03_noise_distribution_and_floor.png) **Fig 3** noise distribution and the noise floor | ![](figures/png/fig04_traffic_volume_inputs.png) **Fig 4** traffic volume inputs and their sources |

### The Traffic Index model

![](figures/png/fig05_traffic_index_vs_noise.png)

**Fig 5.** Traffic Index vs. measured noise (r = 0.67 over all sites).

![](figures/png/fig09_traffic_index_maps.png)

**Fig 9.** Measured noise next to the traffic-only prediction, made for regions the model never saw. 59% of sites are predicted within 5 dB, against 44% for guessing the average (median error 3.9 dB vs 5.8 dB; Figs 10 and 11 show the scatter and the hit rate).

![](figures/png/fig08_skill_by_region.png)

**Fig 8.** Skill region by region. Strong in regions 0, 1, 2, 4 and 5 (0.44–0.79), moderate in region 3, below the average-guess in the two smallest campus-edge regions (6 and 7).

### Random vs. geographic validation (the proposal's central comparison)

![](figures/png/fig07_predicted_vs_measured.png)

**Fig 7.** Predicted vs. measured for held-out regions (primary 8-region split). Fig 6 above shows the full distributions.

| Scheme | Traffic Index | Ridge (47) | Ridge, no traffic (45) |
|---|---|---|---|
| Random 80/20, median of 1,000 | 0.45 | 0.67 | 0.66 |
| Random 80/20, single split (seed 42) | 0.43 | 0.56 | 0.52 |
| Random 5-fold × 20 | 0.45 | 0.67 | 0.66 |
| Spatial, 8 regions (primary) | 0.45 | 0.03 | 0.22 |
| Spatial, mean of 30 layouts: 5 / 8 / 12 regions | 0.47 / 0.45 / 0.45 | −0.10 / −0.07 / 0.29 | −0.04 / 0.01 / 0.27 |
| Spatial grids 250 / 400 / 600 m | 0.44 / 0.45 / 0.45 | 0.33 / 0.31 / 0.13 | 0.41 / 0.32 / 0.24 |
| Spatial with 100 / 200 / 300 m buffer | 0.44 / 0.46 / 0.49 | −0.07 / −0.18 / −0.17 | 0.00 / −0.10 / −0.05 |

### Robustness

| | |
|---|---|
| ![](figures/png/fig12_permutation_test.png) **Fig 12** shuffled-label test | ![](figures/png/fig13_feature_groups_and_single_features.png) **Fig 13** feature groups and single features |
| ![](figures/png/fig14_exploratory_variants.png) **Fig 14** Ridge variants | ![](figures/png/fig15_ridge_coefficients.png) **Fig 15** Ridge coefficients |
| ![](figures/png/fig16_learning_curve.png) **Fig 16** learning curve | ![](figures/png/fig17_residuals_in_collection_order.png) **Fig 17** residuals in collection order |

Highlights:

- The physically complete index (all nearby roads, 1/d²) scores 0.44; a 250 m radius gives 0.43; cruder proxies such as nearest-road traffic alone do not transfer (see Fig 13).
- A traffic-line-plus-Ridge hybrid matches the Traffic Index (0.44) rather than beating it; a random forest on all features reaches 0.31.
- After the Traffic Index, leftover errors run in long streaks along the recording order (lag-1 autocorrelation 0.57) and about 48% of the remaining variance sits *between* walks. That is the signature of time of day, weather and passers-by, which an untimestamped recorder cannot capture.

### Prediction surface

![](figures/png/fig18_prediction_surface.png)

**Fig 18.** The Traffic-Index model applied across the surveyed area. Solid cells lie within 250 m of a measured site; faint cells are untested extrapolation.

## Interpretation

- **Built environment does explain noise variation, mostly through road traffic.** One physically motivated number captures about 45% of the variation on unseen ground.
- **Why this is a big win.** The target is hard on every axis: no timestamps (time-of-day swings are unexplained noise), a noise floor of about 3–4 dB between near-identical sites, only 217 sites on about 17 walks, and traffic volumes that are mostly class-level estimates. Reaching R² ≈ 0.45 against a realistic ceiling near 0.7–0.8 under strict geographic hold-out is a strong result.
- **The multi-feature Ridge is a starting point, not yet an improvement.** With 47 correlated features and limited independent information, it transfers less well than the Traffic Index. Its random-split score (0.67) sits close to the noise ceiling, which is the pattern expected when neighbouring sites leak information; the spatial test is what shows true transfer.

## Limitations and next steps

**Limitations**

- Small area and sample: 217 sites, mostly campus and edges. Regions 5–7 hold only 5–37 sites each, so per-region numbers are noisy.
- Traffic volumes are coarse: most road segments use a road-class median; counts date from 2012–2020.
- The target is an average level without timestamps, so time-of-day variation is irreducible here.
- The site mix has no rural, highway or dense-downtown conditions, so county-wide prediction would extrapolate.

## Reproducibility

- Python 3.10+; developed with numpy 2.x, pandas 3.x, scikit-learn 1.9, geopandas 1.2.
- All randomness is seeded; rerunning `python run_all.py` reproduces every number and figure.
- Data credits: map data © OpenStreetMap contributors (ODbL). NJDOT and DVRPC data are used under their publishers' terms.
