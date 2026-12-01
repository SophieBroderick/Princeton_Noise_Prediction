"""Figure 8 - Skill in each held-out region, traffic index vs. 47-feature Ridge."""
from _common import *

def make():
    pr = pd.read_csv(C.RESULTS_DIR / "per_region_metrics.csv")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w, xs = .38, np.arange(len(pr))
    ax.bar(xs - w / 2, pr.traffic_skill, w, color=PALETTE["traffic"], label="Traffic-index")
    ax.bar(xs + w / 2, pr.ridge_skill.clip(lower=-1), w, color=PALETTE["ridge"], label="Ridge (47 features)")
    ax.axhline(0, color="k", lw=.8)
    for i, v in enumerate(pr.ridge_skill):
        if v < -1:
            ax.text(i + w / 2, -.95, f"{v:.2f}", ha="center", fontsize=8, color=PALETTE["ridge"])
    ax.set_xticks(xs)
    ax.set_xticklabels([f"R{int(r)}\nn={n}\n{m:.0f} dB" for r, n, m in zip(pr.region, pr.n, pr.mean_db)])
    ax.set_ylabel("Skill in held-out region (clipped at −1)")
    ax.set_title("Region by region (labels: region, sites, mean level)")
    ax.legend(frameon=False)
    save_figure(fig, "fig08_skill_by_region")

if __name__ == "__main__":
    make()
