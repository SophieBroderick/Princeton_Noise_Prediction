"""Figure 9 - Measured noise next to what the traffic index predicted for unseen regions."""
from matplotlib.colors import Normalize
from _common import *

def make():
    d, p = load_table(), predictions()
    xy = d[["x", "y"]].values
    xlim, ylim = site_extent(xy, 150)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5.2))
    norm = Normalize(38, 70)
    for a, vals, t in zip(ax, (p.measured_db, p.pred_traffic),
                          ("What I measured", "What the traffic index predicted\n(for regions it had never seen)")):
        draw_basemap(a, xlim, ylim)
        s = a.scatter(xy[:, 0], xy[:, 1], c=vals, cmap="magma_r", norm=norm, s=34, edgecolor="k", lw=.3)
        a.set_title(t)
    fig.colorbar(s, ax=ax, shrink=.6, location="bottom", pad=.02, label="Noise level (dB): quiet → loud")
    save_figure(fig, "fig09_traffic_index_maps")

if __name__ == "__main__":
    make()
