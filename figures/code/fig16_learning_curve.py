"""Figure 16 - Spatial skill as the number of training sites grows."""
from _common import *

def make():
    lc = robustness()["learning_curve"]
    fr = (.25, .5, .75, 1.0)
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, label in (("traffic", "Traffic-index"), ("ridge", "Ridge (47)")):
        ax.plot([f * 100 for f in fr], [lc[f"{k}|{f}"] for f in fr], "o-", color=PALETTE[k], label=label)
    ax.axhline(0, color="k", lw=.8)
    ax.set(xlabel="% of available training sites used", ylabel="Spatial-CV skill", title="Learning curve")
    ax.legend(frameon=False)
    save_figure(fig, "fig16_learning_curve")

if __name__ == "__main__":
    make()
