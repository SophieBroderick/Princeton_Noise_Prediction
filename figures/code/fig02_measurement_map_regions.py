"""Figure 2 - Measured noise levels and the 8 geographic regions used for spatial hold-out."""
from _common import *

def make():
    d, p = load_table(), predictions()
    xy = d[["x", "y"]].values
    xlim, ylim = site_extent(xy, 250)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    for a in ax:
        draw_basemap(a, xlim, ylim)
    s = ax[0].scatter(xy[:, 0], xy[:, 1], c=d.averageDecibels, cmap="magma_r", s=22, edgecolor="k", lw=.3)
    plt.colorbar(s, ax=ax[0], shrink=.7, label="Average level (dB)")
    ax[0].set_title("217 measurements (dark lines = major roads, grey = local)")
    ax[1].scatter(xy[:, 0], xy[:, 1], c=p.region, cmap="tab10", s=22, edgecolor="k", lw=.3, vmin=0, vmax=9)
    for r in sorted(p.region.unique()):
        c = xy[p.region == r].mean(0)
        ax[1].text(c[0], c[1], str(r), fontsize=14, weight="bold", ha="center", va="center",
                   bbox=dict(fc="w", alpha=.8, ec="none", pad=1))
    ax[1].set_title("The 8 geographic regions used for spatial hold-out")
    save_figure(fig, "fig02_measurement_map_regions")

if __name__ == "__main__":
    make()
