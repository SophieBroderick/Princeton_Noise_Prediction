"""Figure 6 - The proposal's key comparison: random split vs. geographic hold-out."""
from _common import *

def make():
    R = evaluation()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for j, key in enumerate(("traffic", "ridge", "ridge_built")):
        c = PALETTE[key]
        rnd = np.array(R["random8020"][key]["skill"])
        spa = np.array([q["skill"] for q in R["spatial"][f"kmeans8|{key}"]] + [q["skill"] for q in R["spatial"][f"grid400|{key}"]])
        for off, arr, alpha in ((0, rnd, .9), (1, spa, .35)):
            bp = ax.boxplot(arr, positions=[j * 3 + off], widths=.8, showfliers=False, patch_artist=True,
                            medianprops=dict(color="k"))
            bp["boxes"][0].set(facecolor=c, alpha=alpha, edgecolor=c)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks([.5, 3.5, 6.5]); ax.set_xticklabels([MODEL_LABELS[k] for k in ("traffic", "ridge", "ridge_built")])
    ax.set_ylabel("Out-of-sample skill (R² vs. predicting the mean)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="#555", alpha=.9), plt.Rectangle((0, 0), 1, 1, fc="#555", alpha=.35)],
              labels=["Random 80/20 (1,000 splits)", "Spatial hold-out (45 region layouts)"], frameon=False,
              loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2)
    ax.set_title("Random splits flatter the 47-feature model; the traffic index is unaffected")
    save_figure(fig, "fig06_random_vs_spatial")

if __name__ == "__main__":
    make()
