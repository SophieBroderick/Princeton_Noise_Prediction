"""Figure 5 - Traffic Index against measured noise (all sites) with the fitted line."""
from _common import *

def make():
    d, R = load_table(), robustness()
    f = R["traffic_index_fit"]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.scatter(d.TI, d.averageDecibels, s=16, c=PALETTE["traffic"], alpha=.7, edgecolor="none")
    xx = np.linspace(d.TI.min(), d.TI.max(), 50)
    ax.plot(xx, f["intercept"] + f["slope"] * xx, "k-")
    ax.set_xlabel("Traffic index (dB-like; 10·log10 of AADT-weighted 1/d² road energy)")
    ax.set_ylabel("Measured average level (dB)")
    ax.set_title(f"r = {f['r']:.2f}; slope {f['slope']:.2f} dB per index dB "
                 f"(95% CI {f['slope_ci'][0]:.1f}–{f['slope_ci'][1]:.1f})", fontsize=9)
    save_figure(fig, "fig05_traffic_index_vs_noise")

if __name__ == "__main__":
    make()
