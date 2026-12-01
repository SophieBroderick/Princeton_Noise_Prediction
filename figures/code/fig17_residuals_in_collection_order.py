"""Figure 17 - Traffic-index errors in the order sites were recorded (session / time-of-day effects)."""
from _common import *

def make():
    p, R = predictions(), robustness()
    r = p.measured_db - p.pred_traffic
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.bar(np.arange(len(r)), r, color=np.where(r > 0, PALETTE["ridge"], PALETTE["traffic"]), width=1)
    ax.set_xlabel("Measurement order in the data file (≈ collection order)")
    ax.set_ylabel("Traffic-index residual (dB)")
    ax.set_title("Residuals run in streaks (lag-1 autocorrelation "
                 f"{R['session_effects']['lag1_autocorrelation']:.2f}): session effects, not place")
    save_figure(fig, "fig17_residuals_in_collection_order")

if __name__ == "__main__":
    make()
