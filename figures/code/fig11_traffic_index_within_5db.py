"""Figure 11 - Share of sites predicted within 5 dB: traffic index vs. guessing the average."""
from _common import *
from princeton_noise.metrics import within_tolerance

def make():
    p = predictions()
    hit = within_tolerance(p.measured_db.values, p.pred_traffic.values)
    base = within_tolerance(p.measured_db.values, p.train_mean_db.values)
    fig, b = plt.subplots(figsize=(5.2, 2))
    b.barh([1, 0], [base, hit], color=[PALETTE["grey"], PALETTE["traffic"]], height=.6)
    b.set_yticks([1, 0]); b.set_yticklabels(["Guess the average", "Traffic index"]); b.set_xlim(0, 100)
    for y, v in ((1, base), (0, hit)):
        b.text(v + 2, y, f"{v:.0f}%", va="center", fontweight="bold")
    b.set_xlabel("Sites predicted within 5 dB")
    save_figure(fig, "fig11_traffic_index_within_5db")

if __name__ == "__main__":
    make()
