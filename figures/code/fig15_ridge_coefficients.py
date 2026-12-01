"""Figure 15 - Largest standardised Ridge coefficients with bootstrap intervals."""
from _common import *

def make():
    c = pd.DataFrame(robustness()["ridge_coefficients"]).drop(columns="alpha", errors="ignore")
    c = c.reindex(c.coef.abs().sort_values(ascending=False).index).head(14).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(c.feature, c.coef, xerr=[c.coef - c.lo, c.hi - c.coef],
            color=np.where(c.coef > 0, PALETTE["ridge"], PALETTE["traffic"]), capsize=2)
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("Standardized coefficient (dB per SD), 90% bootstrap interval")
    ax.set_title("Ridge: 14 largest coefficients (all sites)")
    save_figure(fig, "fig15_ridge_coefficients")

if __name__ == "__main__":
    make()
