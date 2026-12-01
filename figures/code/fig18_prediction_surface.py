"""Figure 18 - Traffic-index prediction surface over the surveyed area (stretch-goal preview)."""
from matplotlib.colors import Normalize
from _common import *

def make():
    g = pd.read_csv(C.RESULTS_DIR / "prediction_surface.csv")
    d = load_table()
    xlim = (g.x.min() - 20, g.x.max() + 20); ylim = (g.y.min() - 20, g.y.max() + 20)
    fig, ax = plt.subplots(figsize=(9, 6.4))
    draw_basemap(ax, xlim, ylim)
    near = g[g.near_measured_sites]; far = g[~g.near_measured_sites]
    norm = Normalize(38, 70)
    ax.scatter(far.x, far.y, c=far.predicted_db, cmap="magma_r", norm=norm, marker="s", s=24, alpha=.25, lw=0)
    s = ax.scatter(near.x, near.y, c=near.predicted_db, cmap="magma_r", norm=norm, marker="s", s=24, alpha=.85, lw=0)
    ax.scatter(d.x, d.y, s=3, c="k")
    fig.colorbar(s, ax=ax, shrink=.65, label="Predicted noise (dB)")
    ax.set_title("Traffic-index prediction: solid = within 250 m of a measured site; faint = untested extrapolation", fontsize=9)
    save_figure(fig, "fig18_prediction_surface")

if __name__ == "__main__":
    make()
