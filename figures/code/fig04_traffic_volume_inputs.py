"""Figure 4 - Traffic volume assigned to each road, and where each value came from."""
import geopandas as gpd
from matplotlib.colors import LogNorm
from _common import *

def make():
    roads = gpd.read_file(C.RESULTS_DIR / "roads_with_traffic.gpkg")
    d = load_table()
    xlim, ylim = site_extent(d[["x", "y"]].values, 300)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [2.2, 1], "wspace": .55})
    sub = roads.cx[xlim[0]:xlim[1], ylim[0]:ylim[1]]
    sub.plot(ax=ax[0], column="aadt", cmap="viridis_r", norm=LogNorm(100, 30000), linewidth=1.6)
    ax[0].scatter(d.x, d.y, s=5, c="k", zorder=3)
    sm = plt.cm.ScalarMappable(norm=LogNorm(100, 30000), cmap="viridis_r")
    fig.colorbar(sm, ax=ax[0], shrink=.6, location="bottom", pad=.02, label="Assumed traffic (vehicles/day, log scale)")
    ax[0].set_aspect("equal"); ax[0].axis("off"); ax[0].set_title("Traffic volume per road segment (black dots = sites)")
    src = roads.aadt_src.value_counts()
    labels = {"njdot_fc": "NJDOT class median", "njdot_name": "NJDOT count, same street", "dvrpc_name": "DVRPC count, by street name",
              "osm_class": "OSM class median", "njdot_station": "NJDOT station on segment"}
    ax[1].barh([labels[k] for k in src.index][::-1], src.values[::-1], color=PALETTE["traffic"])
    ax[1].set(xlabel="Road segments", title="Source of the value")
    save_figure(fig, "fig04_traffic_volume_inputs")

if __name__ == "__main__":
    make()
