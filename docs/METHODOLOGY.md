# Methodology

## 1. Question and target

Can characteristics of the built environment explain variation in urban noise? The target is `averageDecibels` at each of
217 sites. A model is judged by how well it predicts sites that were not used to fit it.

## 2. Features

See [FEATURES.md](FEATURES.md). Everything is computed in UTM 18N from the layers described in [DATA.md](DATA.md) by
`src/princeton_noise/features.py`. Buffers are discs of 30, 60, 120 and 250 m. Distances and counts enter the models on a
log(1 + x) scale.

## 3. Traffic volume and the Traffic Index

`traffic.assign_traffic_volume` gives every OSM road segment a vehicles-per-day value (source order in DATA.md).
`traffic.TrafficIndex` densifies roads to vertices at most 10 m apart and sums

```
TI = 10 · log10( Σ_v  AADT_v · 10 m / (d_v² + 5²) )
```

over vertices within 1 km. Many independent vehicles behave like an incoherent line source whose energy spreads as 1/d²;
the 5 m floor prevents a singularity on the road. The index has no fitted parameters. The **Traffic-Index model** is
`noise = a + b · TI`, fitted by least squares on the training sites only (2 parameters).

## 4. Ridge regression

`models.make_ridge` standardises features with training-set statistics and fits Ridge regression. The penalty comes from
28 values between 0.01 and ~3,000, chosen by a 5-fold inner cross-validation *inside the training set*. The inner folds
mirror the outer scheme: random folds for random splits, k-means geographic folds for spatial splits. Test sites never
influence tuning or standardisation. Two Ridge models are reported: all 47 features, and 45 features without the two
traffic features (to see what OSM geometry alone can do).

## 5. Validation schemes (`splits.py`)

| Scheme | Description |
|---|---|
| Random 80/20 | 1,000 independent splits; the distribution is reported, plus one seed-42 split for reference |
| Random 5-fold | 20 repeats |
| Spatial: k-means regions | k = 5, 8, 12 regions from site coordinates; each region held out in turn; 30 different layouts per k |
| Spatial: grid blocks | 250, 400, 600 m squares with 15 random offsets; each block held out in turn |
| Spatial with buffer | As the 8-region scheme, additionally removing training sites within 100, 200 or 300 m of the held-out region |

**Primary scheme (fixed before running):** 8 k-means regions, seed 0.

## 6. Metrics and uncertainty (`metrics.py`, `evaluation.py`)

- **Skill** = 1 − SSE(model) / SSE(training-set mean), pooled over all held-out sites. Same baseline in every scheme, so
  results are comparable. RMSE, MAE, Pearson r and Spearman ρ are also stored.
- **Region bootstrap:** whole regions are resampled with replacement (4,000 draws) for 95% intervals, which respects spatial
  dependence. A paired version compares two models.
- **Permutation test:** noise labels are shuffled 200 times and the whole spatial cross-validation repeated. This is a
  lenient null for spatial data, so the region bootstrap interval is the main uncertainty statement.
- **Within-5-dB rate:** share of sites predicted within 5 dB.

## 7. Robustness analyses (`scripts/03_robustness_checks.py`)

- Single feature groups alone, and each group removed.
- Single-feature models using alternative index definitions and other simple features.
- Ridge variants: winsorised features with clipped predictions, an unpenalised Traffic Index, a two-stage model (Traffic
  Index line then Ridge on the residual), a compact 6-feature set; plus a random forest and a model with elevation added.
  These were run after the headline results and are exploratory.
- Learning curve: spatial skill using 25–100% of the training sites.
- Standardised Ridge coefficients with 500-draw bootstrap intervals.

## 8. Diagnostics (`diagnostics.py`)

- **Semivariogram:** half the mean squared difference between site pairs by separation. At 0–10 m it is about 9–16 dB² against
  a total variance of 52.7 dB², so even identical-looking places differ; this puts the realistic R² ceiling near 0.7–0.8.
- **Session effects:** consecutive sites are grouped into continuous walks (a jump over 150 m starts a new walk). About 48%
  of the Traffic Index's remaining variance lies between walks, which points to time of day, weather and passers-by.

## 9. Prediction surface

`scripts/04_predict_surface.py` applies the fitted Traffic-Index line on a 40 m grid for every cell within 600 m of a site
and marks cells within 250 m of a measured site as supported. It is the surveyed-area version of the stretch goal.
