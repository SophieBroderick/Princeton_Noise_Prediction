"""Figure 13 - Which feature groups and which single features carry transferable signal."""
from _common import *

LABELS = {"TI": "Traffic index (primary)", "TI_exp1": "Index, 1/d decay", "TI_r250": "Index, 250 m radius",
          "TI_nearest_aadt_over_d": "Nearest-road AADT ÷ distance", "nearest_aadt_log": "Nearest-road AADT only",
          "d_road_any": "Distance to nearest road", "road_tertiary_len60": "Tertiary road length ≤60 m",
          "wood_f250": "Woodland share ≤250 m"}

def make():
    R = robustness()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    g = R["group_only"]
    ax[0].barh(list(g), list(g.values()), color=PALETTE["ridge_built"])
    ax[0].axvline(0, color="k", lw=.8); ax[0].set_xlim(-1, .6)
    ax[0].set(title="Ridge on one feature group only (spatial CV)", xlabel="Skill (axis cut at −1)")
    s = R["single_feature"]
    ax[1].barh([LABELS[k] for k in s], [max(v, -.5) for v in s.values()],
               color=[PALETTE["traffic"] if k == "TI" else PALETTE["grey"] for k in s])
    ax[1].axvline(0, color="k", lw=.8); ax[1].invert_yaxis()
    ax[1].set(title="Other single-feature models (spatial CV)", xlabel="Skill (axis cut at −0.5)")
    save_figure(fig, "fig13_feature_groups_and_single_features")

if __name__ == "__main__":
    make()
