"""Shared plotting helpers: palette, style, basemap and PNG+SVG saving."""
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C

PALETTE = {"traffic": "#1b6ca8", "ridge": "#d95f02", "ridge_built": "#7570b3",
           "grey": "#8a8a8a", "teal": "#2a9d8f"}
MODEL_LABELS = {"traffic": "Traffic-index\n(1 feature)", "ridge": "Ridge\n(47 features)",
                "ridge_built": "Ridge, no traffic\n(45 features)"}


def apply_style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 200,
                         "savefig.bbox": "tight", "svg.fonttype": "none"})   # keep SVG text editable


def save_figure(fig, name):
    """Write ``figures/png/<name>.png`` and ``figures/svg/<name>.svg``."""
    for ext in ("png", "svg"):
        out = C.FIGURES_DIR / ext
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def draw_basemap(ax, xlim, ylim, roads=None, buildings=None):
    """Light buildings + roads (darker = bigger) clipped to the view window."""
    from .io import load_osm_layer
    roads = load_osm_layer("roads") if roads is None else roads
    buildings = load_osm_layer("buildings") if buildings is None else buildings
    buildings.cx[xlim[0]:xlim[1], ylim[0]:ylim[1]].plot(ax=ax, color="#e6e2da", lw=0)
    for hw, lw, col in (("residential", .5, "#c4c4c4"), ("tertiary", 1, "#9a9a9a"),
                        ("secondary", 1.6, "#666"), ("primary", 2, "#444"), ("trunk", 2, "#444")):
        roads[roads.highway.astype(str).str.contains(hw)].cx[xlim[0]:xlim[1], ylim[0]:ylim[1]].plot(ax=ax, color=col, lw=lw)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal")
    ax.axis("off")


def site_extent(xy, margin=150):
    return ((xy[:, 0].min() - margin, xy[:, 0].max() + margin),
            (xy[:, 1].min() - margin, xy[:, 1].max() + margin))
