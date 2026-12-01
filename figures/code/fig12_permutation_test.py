"""Figure 12 - Real skill vs. skill obtained from shuffled noise labels."""
from _common import *

def make():
    R = evaluation()["permutation"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for a, k, title in zip(ax, ("traffic", "ridge"), ("Traffic-index", "Ridge")):
        p = R[k]
        a.hist(p["null"], bins=25, color=PALETTE["grey"], edgecolor="w")
        a.axvline(p["observed"], color=PALETTE[k], lw=2.5)
        a.set_title(f"{title}: observed {p['observed']:.2f}, p = {p['p_value']:.3f}", fontsize=9)
        a.set_xlabel("Skill with shuffled noise labels (200 shuffles)")
    ax[0].set_ylabel("Shuffles")
    save_figure(fig, "fig12_permutation_test")

if __name__ == "__main__":
    make()
