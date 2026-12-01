"""Readers for the noise measurements and the external GIS datasets.

All spatial data is returned in the metric CRS defined in :mod:`config`.
"""
import json
import numpy as np
import pandas as pd
import geopandas as gpd

from . import config as C


def load_noise() -> gpd.GeoDataFrame:
    """Hand-collected measurements as points in metric coordinates.

    Adds ``x``/``y`` (metres) and ``file_idx`` (row order in the file, which
    follows the order in which sites were recorded).
    """
    df = pd.DataFrame(json.load(open(C.NOISE_FILE)))
    df["file_idx"] = np.arange(len(df))
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude),
                         crs=C.CRS_LONLAT).to_crs(C.CRS_METRIC)
    g["x"], g["y"] = g.geometry.x, g.geometry.y
    return g


def study_area(sites: gpd.GeoDataFrame, buffer_m: float = C.STUDY_BUFFER_M):
    """Union of discs of radius ``buffer_m`` around every site."""
    return sites.buffer(buffer_m).union_all()


def load_osm_layer(layer: str, within=None) -> gpd.GeoDataFrame:
    """One layer of the OpenStreetMap GeoPackage, optionally clipped by intersection."""
    g = gpd.read_file(C.OSM_FILE, layer=layer).to_crs(C.CRS_METRIC)
    return g[g.intersects(within)].copy() if within is not None else g


OSM_LAYERS = ("roads", "buildings", "parking", "green", "trees", "railways", "water", "landuse")


def load_environment(sites: gpd.GeoDataFrame) -> dict:
    """All OSM layers restricted to the study area around the sites."""
    area = study_area(sites)
    return {name: load_osm_layer(name, area) for name in OSM_LAYERS} | {"area": area}


def load_functional_class() -> gpd.GeoDataFrame:
    """NJDOT road functional classification (1 = interstate ... 7 = local)."""
    return gpd.read_file(C.FUNCTIONAL_CLASS_FILE).to_crs(C.CRS_METRIC)


def load_aadt_stations(area=None) -> gpd.GeoDataFrame:
    """NJDOT traffic count stations, latest count per station, as points."""
    a = pd.read_csv(C.AADT_FILE)
    a["year"] = a.count_year.str[:4].astype(int)
    a = a[a.ev_aadt_tot > 0].sort_values("year").drop_duplicates("si_station_num", keep="last")
    g = gpd.GeoDataFrame(a, geometry=gpd.points_from_xy(a.si_lon, a.si_lat),
                         crs=C.CRS_LONLAT).to_crs(C.CRS_METRIC)
    return g[g.intersects(area)] if area is not None else g


def load_dvrpc_princeton() -> pd.DataFrame:
    """DVRPC daily volume counts for Princeton (2005 onward), keyed by street name.

    The DVRPC table lists counts per named road (no coordinates), so it is used
    through street-name matching in :mod:`traffic`.
    """
    d = pd.read_csv(C.DVRPC_FILE, low_memory=False)
    m = (d.co_name.str.contains("Mercer", na=False) & (d.mun_name == "Princeton")
         & (d.type == "Volume") & (d.setyear >= 2005) & (d.volume > 0))
    return d[m].copy()


def load_county_boundary() -> gpd.GeoDataFrame:
    return gpd.read_file(C.COUNTY_BOUNDARY_FILE).to_crs(C.CRS_METRIC)
