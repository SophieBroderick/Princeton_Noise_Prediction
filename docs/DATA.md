# Data sources, roles and suitability

Everything the models use as input lives in `data/external_data/`; the hand-collected noise file is
`data/Princeton_Noise_Data.json`. `results/data_audit.csv` (from `scripts/00_audit_data.py`) lists how many records each
source contributes inside the study area (the area within 1.5 km of any site).

## Noise measurements

217 sites, one row each: average / minimum / maximum level (dB), GPS location and phone elevation. Sites are walked
transects (median spacing to the nearest neighbour 15 m) covering about 1.9 km × 1.3 km around the Princeton University
campus. Rows follow the recording order. There are no timestamps.

## OpenStreetMap (`osm_princeton.gpkg`)

Layers: `roads`, `buildings`, `parking`, `green`, `trees`, `railways`, `water`, `landuse`, `boundary`.

Why OSM is a good primary source here, and where it is thin:

| Aspect | Assessment |
|---|---|
| Roads | Complete and classified (trunk to residential); 1,415 segments in the study area. Lanes tag on 512 and speed limit on 532, so those attributes are too patchy to use directly. |
| Buildings | Dense (4,531 footprints). Heights are not tagged, so shielding by tall buildings cannot be modelled yet. |
| Parking, green space, water, railway | Good coverage for the shape-based features used. |
| Trees | Sparse (259 mapped trees in the study area), so tree features carry little information. Canopy data would improve this. |
| Land use | Mostly grass and residential polygons already captured by the green-space layer. |

## Traffic data (supplements to OSM)

| Source | What it adds | How it is used |
|---|---|---|
| NJDOT AADT stations (`njdot_traffic_counts_aadt_mercer.csv`) | Measured daily traffic at 25 stations in the study area, with coordinates | Matched to the nearest OSM road within 25 m; also shared with same-named roads |
| DVRPC counts (`dvrpc_traffic_count_locations.csv`) | 310 Princeton daily volume counts (2005 onward) listed by street name | Matched to OSM roads by normalised street name |
| NJDOT functional class (`mercer_njdot_functional_class.geojson`) | Road hierarchy (1–7) for the county | Median traffic of each class fills roads with no count |

Each road segment takes the first available value in the order: NJDOT station on the segment (17 segments), NJDOT count
on a same-named street (254), DVRPC count by name (193), NJDOT class median (880), OSM class median (71). Figure 4 maps
the result.

## Mercer County boundary (`mercer_county_boundary.geojson`)

Shows the study area's place in the county (Figure 1) and is the frame for the county-wide extension.

## Attribution

Map data © OpenStreetMap contributors, available under the Open Database License. NJDOT and DVRPC data are used under the
terms of their publishers.
