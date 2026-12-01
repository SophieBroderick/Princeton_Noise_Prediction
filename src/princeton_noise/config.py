"""Central configuration: file locations and analysis constants.

Everything that another module might need to know about *where* data lives or
*which numbers define the analysis* is defined here once.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
EXTERNAL_DIR = DATA_DIR / "external_data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

NOISE_FILE = DATA_DIR / "Princeton_Noise_Data.json"      # hand-collected measurements
OSM_FILE = EXTERNAL_DIR / "osm_princeton.gpkg"            # roads, buildings, parking, green, trees ...
FUNCTIONAL_CLASS_FILE = EXTERNAL_DIR / "mercer_njdot_functional_class.geojson"
AADT_FILE = EXTERNAL_DIR / "njdot_traffic_counts_aadt_mercer.csv"
DVRPC_FILE = EXTERNAL_DIR / "dvrpc_traffic_count_locations.csv"
COUNTY_BOUNDARY_FILE = EXTERNAL_DIR / "mercer_county_boundary.geojson"

# ---------------------------------------------------------------- geometry
CRS_LONLAT = 4326          # as stored in the files
CRS_METRIC = 32618         # UTM zone 18N (metres); every distance is computed here

# Only environment within this distance of a measurement site is processed.
STUDY_BUFFER_M = 1500.0

# Radii (metres) for "share of area" / "length of road" / "tree count" features.
BUFFERS_M = (30, 60, 120, 250)

# ---------------------------------------------------------------- traffic index
TI_VERTEX_SPACING_M = 10.0   # roads are densified so vertices are at most this far apart
TI_DISTANCE_FLOOR_M = 5.0    # avoids a singularity when a site sits on a road
TI_RADIUS_M = 1000.0         # roads farther than this contribute nothing

# ---------------------------------------------------------------- validation
RANDOM_TEST_FRACTION = 0.20
N_RANDOM_SPLITS = 1000
N_RANDOM_KFOLD_REPEATS = 20
PRIMARY_K_REGIONS = 8        # headline spatial scheme: 8 k-means regions
PRIMARY_REGION_SEED = 0
N_REGION_LAYOUTS = 30        # different k-means seeds per k, for robustness
GRID_SIZES_M = (250, 400, 600)
N_GRID_OFFSETS = 15
BUFFER_DISTANCES_M = (100, 200, 300)
N_PERMUTATIONS = 200
N_BOOTSTRAP = 4000
