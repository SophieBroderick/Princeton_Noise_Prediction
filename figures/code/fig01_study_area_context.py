"""Figure 1 - Where the study sits: Mercer County, the Princeton OSM extent and the surveyed area."""
from _common import *
from princeton_noise import io as IO

def make():
    county = IO.load_county_boundary()
    osm_box = IO.load_osm_layer("boundary")
    sites = IO.load_noise()
    fig, ax = plt.subplots(figsize=(6.4, 6))
    county.boundary.plot(ax=ax, color="#444", lw=1.2)
    osm_box.plot(ax=ax, facecolor="#e8eef4", edgecolor=PALETTE["traffic"], lw=1.2)
    ax.scatter(sites.x, sites.y, s=6, c=PALETTE["ridge"], zorder=3)
    ax.annotate("Surveyed sites\n(217)", (sites.x.mean(), sites.y.mean()), xytext=(15, -70),
                textcoords="offset points", arrowprops=dict(arrowstyle="-", color="#444"), fontsize=9)
    ax.set_title("Mercer County (outline), Princeton OpenStreetMap extent (blue) and surveyed sites (orange)", fontsize=9)
    ax.set_aspect("equal"); ax.axis("off")
    save_figure(fig, "fig01_study_area_context")

if __name__ == "__main__":
    make()
