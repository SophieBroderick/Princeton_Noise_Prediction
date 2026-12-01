"""Figure 10 - Each held-out site: predicted vs. measured, with the +/-5 dB band."""
from _common import *

def make():
    p = predictions()
    fig, a = plt.subplots(figsize=(5.2, 5.2))
    a.scatter(p.measured_db, p.pred_traffic, s=14, c=PALETTE["traffic"], alpha=.7, edgecolor="none")
    a.plot([36, 72], [36, 72], "k--", lw=.8)
    a.fill_between([36, 72], [31, 67], [41, 77], color=PALETTE["traffic"], alpha=.1)
    a.set(xlim=(36, 72), ylim=(36, 72), xlabel="Measured (dB)", ylabel="Predicted (dB)",
          title="Each dot is a site\n(shaded band = within 5 dB)")
    a.set_aspect("equal")
    save_figure(fig, "fig10_traffic_index_scatter")

if __name__ == "__main__":
    make()
