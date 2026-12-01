"""Environmental feature engineering around each measurement site.

For every site we describe its surroundings with simple, interpretable numbers
derived from the GIS layers:

* **distance features** (``d_*``): metres to the nearest road (any / major /
  tertiary / local), building, parking lot, green space, woodland, tree, water
  and railway.
* **area-share features** (``bldg_f``, ``park_f``, ``green_f``, ``wood_f``):
  fraction of a disc of radius 30/60/120/250 m covered by that land cover.
* **road-length features** (``road_<class>_len``): road length inside the disc
  divided by its diameter (so 1 means a road passes straight through).
* **tree counts** (``trees_n``): OSM-mapped trees inside the disc.
* **nearest road**: its class flags and traffic volume.
* **traffic indices** (``TI`` and variants): see :mod:`traffic`.

:func:`build_feature_table` returns the raw table; :func:`model_matrix`
applies the transformations used by the models (log of distances and counts).
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.ops import unary_union

from . import config as C
from .traffic import TrafficIndex, road_vertices


def _distance(points, geom):
    return points.apply(lambda p: p.distance(geom))


def build_feature_table(sites: gpd.GeoDataFrame, env: dict, roads: gpd.GeoDataFrame) -> pd.DataFrame:
    """Compute every environmental feature for every site.

    Parameters
    ----------
    sites : measurements (metric CRS) from :func:`io.load_noise`
    env   : OSM layers from :func:`io.load_environment`
    roads : OSM roads with ``aadt`` and ``cls`` from :func:`traffic.assign_traffic_volume`
    """
    pts = sites.geometry
    xy = np.c_[sites.x, sites.y]
    F = pd.DataFrame(index=sites.index)

    # ---- merged geometries for fast distance / overlap queries
    by_class = {c: unary_union(roads[roads.cls == c].geometry) for c in ("major", "tertiary", "local")}
    roads_all = unary_union(roads.geometry)
    buildings = unary_union(env["buildings"].geometry)
    parking = unary_union(env["parking"].geometry)
    green = unary_union(env["green"].geometry)
    wood = unary_union(env["green"][env["green"].natural.astype(str) == "wood"].geometry)
    water = unary_union(env["water"].geometry)
    rail = unary_union(env["railways"].geometry)

    # ---- distances
    F["d_road_any"] = _distance(pts, roads_all)
    F["d_road_major"] = _distance(pts, by_class["major"])
    F["d_road_tertiary"] = _distance(pts, by_class["tertiary"])
    F["d_road_local"] = _distance(pts, by_class["local"])
    F["d_building"] = _distance(pts, buildings)
    F["d_parking"] = _distance(pts, parking)
    F["d_green"] = _distance(pts, green)
    F["d_wood"] = _distance(pts, wood)
    F["d_water"] = _distance(pts, water)
    F["d_rail"] = _distance(pts, rail)
    tree_xy = np.c_[env["trees"].geometry.x, env["trees"].geometry.y]
    tree_d = np.sqrt(((xy[:, None, :] - tree_xy[None, :, :]) ** 2).sum(2))
    F["d_tree"] = tree_d.min(1)

    # ---- nearest road attributes
    nearest = (gpd.sjoin_nearest(sites[["geometry"]], roads[["geometry", "cls", "aadt"]], distance_col="dist")
               .reset_index().drop_duplicates("index").set_index("index").reindex(sites.index))
    F["nearest_aadt_log"] = np.log10(nearest.aadt.values)
    F["nearest_is_major"] = (nearest.cls.values == "major").astype(float)
    F["nearest_is_tertiary"] = (nearest.cls.values == "tertiary").astype(float)

    # ---- buffered features
    for r in C.BUFFERS_M:
        discs, area = pts.buffer(r), np.pi * r ** 2
        for tag, geom in (("bldg", buildings), ("park", parking), ("green", green), ("wood", wood)):
            F[f"{tag}_f{r}"] = [shapely.intersection(b, geom).area / area for b in discs]
        for cls, geom in by_class.items():
            F[f"road_{cls}_len{r}"] = [shapely.intersection(b, geom).length / (2 * r) for b in discs]
        F[f"trees_n{r}"] = (tree_d <= r).sum(1)

    # ---- traffic indices
    ti = TrafficIndex(road_vertices(roads))
    F["TI"] = ti(xy)                                   # primary: 1/d^2, 1 km radius
    F["TI_exp1"] = ti(xy, exponent=1.0)                # variant: 1/d decay
    F["TI_r250"] = ti(xy, radius=250.0)                # variant: 250 m radius
    F["TI_nearest_aadt_over_d"] = np.log10(10 ** F.nearest_aadt_log / np.maximum(F.d_road_any, 5))
    return pd.concat([sites.drop(columns="geometry"), F], axis=1)


# ---------------------------------------------------------------- model inputs
def model_matrix(table: pd.DataFrame) -> pd.DataFrame:
    """Transform raw features into model inputs (distances and counts on a log scale)."""
    X = pd.DataFrame(index=table.index)
    for c in table.columns:
        if c.startswith(("d_", "trees_n")):
            X[c] = np.log1p(table[c])
        elif c.startswith(("bldg_f", "park_f", "green_f", "wood_f", "road_")) or c in (
                "nearest_is_major", "nearest_is_tertiary", "nearest_aadt_log", "TI"):
            X[c] = table[c]
    return X


TRAFFIC_FEATURES = ("TI", "nearest_aadt_log")


def feature_groups(columns) -> dict:
    """Group model features by theme (used for ablation studies)."""
    groups = {}
    for c in columns:
        if c in TRAFFIC_FEATURES:
            g = "traffic"
        elif c.startswith(("d_road", "road_", "nearest_is")):
            g = "roads"
        elif c.startswith(("d_building", "bldg_f")):
            g = "buildings"
        elif c.startswith(("d_parking", "park_f")):
            g = "parking"
        elif c.startswith(("d_green", "d_wood", "d_tree", "green_f", "wood_f", "trees_n")):
            g = "green_trees"
        elif c.startswith(("d_water", "d_rail")):
            g = "water_rail"
        else:
            g = "other"
        groups.setdefault(g, []).append(c)
    return groups
