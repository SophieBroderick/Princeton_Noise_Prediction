# Feature dictionary

All distances are metres in UTM zone 18N. The model uses `log(1 + distance)` for distances and for tree counts; shares and
road lengths are used as they are. `results/features.csv` holds the raw (untransformed) values.

## Target and bookkeeping columns

| Column | Meaning |
|---|---|
| `averageDecibels` | Average level at the site (dB). **The prediction target.** |
| `minDecibels`, `maxDecibels` | Lowest / highest level during the recording. Not used as inputs (they come from the same recording as the target). |
| `latitude`, `longitude`, `x`, `y` | Location (WGS84, and metres in UTM 18N) |
| `elevationMeters` | Phone-reported elevation. Not a model input; tested separately in the robustness step. |
| `file_idx` | Row order in the data file (≈ collection order). Used only for session-effect diagnostics. |

## Model features (47)

| Feature(s) | Group | Meaning |
|---|---|---|
| `d_road_any`, `d_road_major`, `d_road_tertiary`, `d_road_local` | roads | Distance to nearest road of any / major (trunk, primary, secondary) / tertiary / local class |
| `road_major_len{30,60,120,250}`, `road_tertiary_len…`, `road_local_len…` | roads | Road length inside a disc of that radius ÷ the disc diameter (1 = a road crosses the disc centre-line) |
| `nearest_is_major`, `nearest_is_tertiary` | roads | Class flags of the nearest road |
| `TI` | traffic | **Traffic Index**: 10·log10 Σ AADT·10 m / (d² + 5²) over road vertices within 1 km |
| `nearest_aadt_log` | traffic | log10 of the traffic volume on the nearest road |
| `d_building`, `bldg_f{30,60,120,250}` | buildings | Distance to nearest building; share of the disc covered by buildings |
| `d_parking`, `park_f…` | parking | Distance to nearest parking area; share covered by parking |
| `d_green`, `d_wood`, `green_f…`, `wood_f…` | green & trees | Distance to green space / woodland; shares of the disc covered |
| `d_tree`, `trees_n{30,60,120,250}` | green & trees | Distance to nearest mapped tree; number of mapped trees in the disc |
| `d_water`, `d_rail` | water & rail | Distance to nearest water body / railway |

## Variants kept for sensitivity checks (not Ridge inputs)

| Column | Meaning |
|---|---|
| `TI_exp1` | Traffic Index with 1/d decay instead of 1/d² |
| `TI_r250` | Traffic Index using only roads within 250 m |
| `TI_nearest_aadt_over_d` | log10 of nearest-road traffic ÷ distance to it |
