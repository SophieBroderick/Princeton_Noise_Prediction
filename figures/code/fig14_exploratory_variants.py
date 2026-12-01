"""Figure 14 - Ridge variants and the traffic index under random and spatial validation."""
from _common import *

def make():
    V = robustness()["variants"]
    names = list(V)
    xs, w = np.arange(len(names)), .38
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.bar(xs - w / 2, [V[n]["random5fold"] for n in names], w, color=PALETTE["grey"], label="Random 5-fold")
    ax.bar(xs + w / 2, np.clip([V[n]["kmeans8"][0] for n in names], -.5, 1), w, color=PALETTE["traffic"],
           label="Spatial (8 regions, mean of 30 layouts)")
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([n.replace(": ", ":\n").replace(", ", ",\n").replace(" (", "\n(") for n in names], fontsize=7)
    ax.set_ylabel("Skill (spatial bars cut at −0.5)")
    ax.set_title("Ridge variants vs. the traffic index")
    ax.legend(frameon=False, fontsize=8)
    save_figure(fig, "fig14_exploratory_variants")

if __name__ == "__main__":
    make()
