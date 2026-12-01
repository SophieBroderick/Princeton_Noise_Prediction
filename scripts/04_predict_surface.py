"""Step 4 - Apply the Traffic-Index model across the surveyed area.

Predicts noise on a 40 m grid for every cell within 600 m of a measurement site
and flags cells that are close (<= 250 m) to a measured site.  Cells farther
away are shown for context only: the model has not been tested there.

This is the small-scale version of the proposal's stretch goal.  Predicting
across Mercer County needs the same ingredients for the whole county (an
OpenStreetMap road extract with traffic volumes) and noise measurements in the
land-use types found there.

Writes ``results/prediction_surface.csv``.
"""
import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree

from princeton_noise import config as C
from princeton_noise import io as IO
from princeton_noise.dataset import load_json
from princeton_noise.traffic import TrafficIndex, road_vertices

GRID_M, DOMAIN_M, SUPPORTED_M = 40.0, 600.0, 250.0


def main():
    sites = IO.load_noise()
    roads = gpd.read_file(C.RESULTS_DIR / "roads_with_traffic.gpkg")
    fit = load_json("robustness_results.json")["traffic_index_fit"]
    xy = np.c_[sites.x, sites.y]
    gx = np.arange(xy[:, 0].min() - DOMAIN_M, xy[:, 0].max() + DOMAIN_M, GRID_M)
    gy = np.arange(xy[:, 1].min() - DOMAIN_M, xy[:, 1].max() + DOMAIN_M, GRID_M)
    G = np.array([(x, y) for x in gx for y in gy])
    dist = cKDTree(xy).query(G)[0]
    G, dist = G[dist <= DOMAIN_M], dist[dist <= DOMAIN_M]
    ti = TrafficIndex(road_vertices(roads))(G)
    out = pd.DataFrame({"x": G[:, 0], "y": G[:, 1], "dist_to_nearest_site_m": dist, "TI": ti,
                        "predicted_db": fit["intercept"] + fit["slope"] * ti,
                        "near_measured_sites": dist <= SUPPORTED_M})
    out.to_csv(C.RESULTS_DIR / "prediction_surface.csv", index=False)
    print(f"{len(out)} grid cells; {int(out.near_measured_sites.sum())} within {SUPPORTED_M:.0f} m of a site")


if __name__ == "__main__":
    main()
