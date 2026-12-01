"""Figure 7 - Predicted vs. measured noise for held-out regions, all three models."""
from _common import *

def make():
    R, p = evaluation(), predictions()
    keys = ("traffic", "ridge", "ridge_built")
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.3), sharex=True, sharey=True)
    for a, k in zip(ax, keys):
        a.scatter(p.measured_db, p[f"pred_{k}"], s=16, c=PALETTE[k], alpha=.75, edgecolor="none")
        a.plot([36, 72], [36, 72], "k--", lw=.8)
        m = R["primary"][k]
        a.set_title(f"{MODEL_LABELS[k].replace(chr(10), ' ')}\nskill {m['skill']:.2f}, RMSE {m['rmse']:.1f} dB (mean-only: {m['rmse_base']:.1f})", fontsize=9)
        a.set_xlabel("Measured (dB)"); a.set_ylim(30, 80)
    ax[0].set_ylabel("Predicted for held-out region (dB)")
    save_figure(fig, "fig07_predicted_vs_measured")

if __name__ == "__main__":
    make()
