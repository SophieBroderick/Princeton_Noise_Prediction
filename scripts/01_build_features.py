"""Step 1 - Build the feature table.

1. Load measurements and the OSM layers around them.
2. Assign a traffic volume (vehicles/day) to every road segment.
3. Compute environmental features and the Traffic Index for every site.

Writes ``results/features.csv`` and ``results/roads_with_traffic.gpkg``.
"""
import _bootstrap  # noqa: F401
from princeton_noise import config as C
from princeton_noise import io as IO
from princeton_noise.features import build_feature_table
from princeton_noise.traffic import assign_traffic_volume


def main():
    C.RESULTS_DIR.mkdir(exist_ok=True)
    sites = IO.load_noise()
    env = IO.load_environment(sites)
    stations_all = IO.load_aadt_stations()
    roads = assign_traffic_volume(
        env["roads"], IO.load_aadt_stations(env["area"]), IO.load_dvrpc_princeton(),
        IO.load_functional_class(), stations_all)
    print("traffic volume source per road segment:\n", roads.aadt_src.value_counts().to_string())

    table = build_feature_table(sites, env, roads)
    table.to_csv(C.RESULTS_DIR / "features.csv", index=False)
    keep = ["name", "highway", "cls", "aadt", "aadt_src", "geometry"]
    roads[keep].to_file(C.RESULTS_DIR / "roads_with_traffic.gpkg", driver="GPKG")
    print(f"feature table: {table.shape[0]} sites x {table.shape[1]} columns -> results/features.csv")


if __name__ == "__main__":
    main()
