"""Traffic volume per road segment and the Traffic Index.

Two ideas live here.

1. **Assigning traffic volume (vehicles/day) to every OSM road segment.**
   Counts exist for only some roads, so each segment takes the first available
   of, in order of specificity:

   ``njdot_station``  an NJDOT count station within 25 m of the segment
   ``njdot_name``     an NJDOT station on a same-named road
   ``dvrpc_name``     DVRPC daily counts matched by street name
   ``njdot_fc``       median count of the NJDOT functional class of the segment
   ``osm_class``      median count of the OSM road class (major / tertiary / local)

2. **The Traffic Index (TI).**  A road carrying many independent vehicles acts
   like an incoherent line source whose sound energy spreads roughly as 1/d^2.
   For a site, TI sums that energy over every nearby road vertex and expresses
   it on a dB-like scale::

       TI = 10 * log10( sum_v  AADT_v * 10 m / (d_v^2 + 5^2) )

   It has no tunable parameters; the noise model is a straight-line fit on it.
"""
import re
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from scipy.spatial import cKDTree

from . import config as C

_ABBREV = {"street": "st", "road": "rd", "avenue": "ave", "drive": "dr", "lane": "la",
           "place": "pl", "court": "ct", "boulevard": "blvd", "highway": "hwy",
           "terrace": "ter", "circle": "cir", "north": "n", "south": "s",
           "east": "e", "west": "w", "the ": "", "saint": "st"}


def normalize_street_name(name):
    """Lower-case and abbreviate a street name so OSM and DVRPC spellings match."""
    if not isinstance(name, str):
        return None
    s = name.lower().strip().replace(".", "")
    for long, short in _ABBREV.items():
        s = re.sub(r"\b" + re.escape(long) + r"\b", short, s)
    return re.sub(r"\s+", " ", s).strip()


def classify_osm_road(highway: str) -> str:
    """Collapse OSM ``highway`` values to ``major`` / ``tertiary`` / ``local``."""
    if any(k in highway for k in ("trunk", "primary", "secondary")):
        return "major"
    return "tertiary" if "tertiary" in highway else "local"


def assign_traffic_volume(roads, stations, dvrpc, functional_class, aadt_all):
    """Add ``aadt`` (vehicles/day) and ``aadt_src`` columns to an OSM road table.

    Parameters
    ----------
    roads : GeoDataFrame of OSM roads (metric CRS)
    stations : NJDOT count stations inside the study area (points)
    dvrpc : DVRPC Princeton volume table (see :func:`io.load_dvrpc_princeton`)
    functional_class : NJDOT functional-class lines
    aadt_all : all NJDOT stations in the county (used for class medians)
    """
    roads = roads.copy()
    roads["hw"] = roads.highway.astype(str)
    roads["cls"] = roads.hw.map(classify_osm_road)
    roads["nname"] = roads["name"].map(normalize_street_name)

    # 1) NJDOT stations -> nearest road within 25 m
    j = gpd.sjoin_nearest(stations, roads[["geometry"]].reset_index(names="rid"),
                          max_distance=25, distance_col="dd").drop_duplicates("si_station_num")
    roads["aadt_station"] = roads.index.map(j.groupby("rid").ev_aadt_tot.median())
    # 2) same-named roads inherit the station value
    by_name = roads.dropna(subset=["aadt_station"]).groupby("nname").aadt_station.median()
    roads["aadt_stname"] = roads.nname.map(by_name)
    # 3) DVRPC daily counts by street name (directional counts are doubled)
    dv = dvrpc.copy()
    dv["nname"] = dv.road.map(normalize_street_name)
    dv["vol_both"] = np.where(dv.cntdir.str.lower() == "both", dv.volume, 2 * dv.volume)
    roads["aadt_dvrpc"] = roads.nname.map(dv.groupby("nname").vol_both.median())
    # 4) NJDOT functional class median
    jf = gpd.sjoin_nearest(aadt_all, functional_class[["f_system_code", "geometry"]],
                           max_distance=25, distance_col="dd").drop_duplicates("si_station_num")
    fc_median = jf.groupby("f_system_code").ev_aadt_tot.median()
    jr = gpd.sjoin_nearest(roads[["geometry"]].reset_index(names="rid"),
                           functional_class[["f_system_code", "geometry"]],
                           max_distance=15).drop_duplicates("rid").set_index("rid")
    roads["fc"] = roads.index.map(jr.f_system_code)
    roads["aadt_fc"] = roads.fc.map(fc_median)

    observed = roads[["aadt_station", "aadt_stname", "aadt_dvrpc"]].bfill(axis=1).iloc[:, 0]
    roads["aadt"] = observed
    roads["aadt_src"] = np.select(
        [roads.aadt_station.notna(), roads.aadt_stname.notna(), roads.aadt_dvrpc.notna()],
        ["njdot_station", "njdot_name", "dvrpc_name"], default="")
    need = roads.aadt.isna()
    roads.loc[need, "aadt"] = roads.loc[need, "aadt_fc"]
    roads.loc[need & roads.aadt_fc.notna(), "aadt_src"] = "njdot_fc"
    need = roads.aadt.isna()
    class_median = observed.groupby(roads.cls).median()
    roads.loc[need, "aadt"] = roads.loc[need, "cls"].map(class_median)
    roads.loc[need, "aadt_src"] = "osm_class"
    roads["aadt"] = roads.aadt.fillna(500.0)
    return roads


def road_vertices(roads) -> np.ndarray:
    """Array ``(n, 3)`` of ``x, y, aadt`` for road vertices at most 10 m apart."""
    dens = shapely.segmentize(roads.geometry.values, C.TI_VERTEX_SPACING_M)
    out = []
    for aadt, geom in zip(roads.aadt, dens):
        c = np.asarray(geom.coords)
        out.append(np.c_[c[:, 0], c[:, 1], np.full(len(c), aadt)])
    return np.vstack(out)


class TrafficIndex:
    """Vectorised Traffic Index calculator over a fixed set of road vertices."""

    def __init__(self, vertices: np.ndarray):
        self.v = vertices
        self.tree = cKDTree(vertices[:, :2])

    def __call__(self, xy, exponent=2.0, radius=C.TI_RADIUS_M, floor=C.TI_DISTANCE_FLOOR_M):
        xy = np.atleast_2d(xy)
        out = np.empty(len(xy))
        for i, p in enumerate(xy):
            idx = self.tree.query_ball_point(p, radius)
            d2 = ((self.v[idx, :2] - p) ** 2).sum(1)
            e = (self.v[idx, 2] * C.TI_VERTEX_SPACING_M / (d2 + floor ** 2) ** (exponent / 2)).sum()
            out[i] = 10 * np.log10(e + 1e-9)
        return out
