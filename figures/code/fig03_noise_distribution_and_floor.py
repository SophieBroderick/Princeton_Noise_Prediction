"""Figure 3 - Spread of site levels, and the semivariogram that sets the noise floor."""
from _common import *

def make():
    d, R = load_table(), robustness()
    y = d.averageDecibels.values
    v, vr = pd.DataFrame(R["semivariogram"]), pd.DataFrame(R["semivariogram_residual"])
    mid = (v.lo_m + v.hi_m) / 2
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(y, bins=24, color=PALETTE["grey"], edgecolor="w")
    ax[0].set(xlabel="Average level at site (dB)", ylabel="Sites",
              title=f"Target distribution (mean {y.mean():.1f}, SD {y.std():.1f} dB)")
    ax[1].plot(mid, v.semivariance, "o-", color=PALETTE["grey"], label="Measured noise")
    ax[1].plot(mid, vr.semivariance, "s-", color=PALETTE["traffic"], label="Residual after traffic-index (spatial CV)")
    ax[1].axhline(R["total_variance"], ls="--", color="k", lw=.8)
    ax[1].text(1500, R["total_variance"] + 1, "total variance", fontsize=8)
    ax[1].set(xscale="log", xlabel="Separation between two sites (m)", ylabel="Semivariance (dB²)",
              title="Sites ≤10 m apart still differ by ~3–4 dB")
    ax[1].legend(frameon=False, fontsize=8)
    save_figure(fig, "fig03_noise_distribution_and_floor")

if __name__ == "__main__":
    make()
