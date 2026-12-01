"""Step 3 - Robustness checks and diagnostics.

* Which feature groups carry signal (one group alone / one group removed)?
* How sensitive is the Traffic Index to its definition (single-feature variants)?
* Do safeguards, a two-stage model, a random forest or elevation change the picture?
* How much error is irreducible (noise floor, session effects)?
* How stable are the Ridge coefficients, and does more training data help?

Writes ``results/robustness_results.json``.
"""
import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from princeton_noise import config as C
from princeton_noise import splits as S
from princeton_noise import models as M
from princeton_noise import evaluation as E
from princeton_noise import diagnostics as D
from princeton_noise.dataset import modeling_data, save_json
from princeton_noise.features import feature_groups
from princeton_noise.metrics import summarize


def layouts_skill(model, X, y, xy, ks=(5, 8, 12), seeds=30):
    out = {}
    for k in ks:
        sk = [summarize(E.run_cv(model, X, y, xy, S.leave_one_region_out(xy, S.kmeans_regions(xy, k, s)),
                                 "spatial", seed=s), y)["skill"] for s in range(seeds)]
        out[f"kmeans{k}"] = [float(np.mean(sk)), float(np.std(sk))]
    sk = []
    for s in range(15):
        lab = S.grid_regions(xy, 400, np.random.default_rng(100 + s))
        sk.append(summarize(E.run_cv(model, X, y, xy, S.leave_one_region_out(xy, lab), "spatial", seed=s), y)["skill"])
    out["grid400"] = [float(np.mean(sk)), float(np.std(sk))]
    return out


def main():
    d, y, xy, X, Xb = modeling_data()
    n, cols = len(y), list(X.columns)
    R = {}

    # ---- 1. repaired / alternative models (exploratory)
    ti_col = cols.index("TI")
    compact = ["TI", "d_road_any", "bldg_f60", "green_f60", "wood_f120", "park_f120"]
    variants = {
        "Ridge (all features)": (M.ridge, X.values),
        "Ridge + safeguards (winsorize, clip)": (M.make_ridge(winsorize=True, clip_predictions=True), X.values),
        "Ridge, TI unpenalized": (M.make_ridge(unpenalized_col=ti_col, alphas=M.WIDE_ALPHAS), X.values),
        "Two-stage: TI line + Ridge on residual": (M.make_ridge(two_stage_col=ti_col, alphas=M.WIDE_ALPHAS,
                                                                 winsorize=True, clip_predictions=True), X.values),
        "Ridge, compact set (TI + 5 env.)": (M.make_ridge(alphas=M.WIDE_ALPHAS), X[compact].values),
        "Traffic-index (1 feature)": (M.traffic_index, d[["TI"]].values)}
    R["variants"] = {}
    for name, (f, Xin) in variants.items():
        t = E.run_cv(f, Xin, y, xy, S.random_kfold(n, 5, 10), "random")
        rnd = float(np.mean([summarize(g, y)["skill"] for _, g in t.groupby(t.gid.map(lambda g: g[0]))]))
        R["variants"][name] = {"random5fold": rnd, **layouts_skill(f, Xin, y, xy)}
        print("variant", name, R["variants"][name])

    # ---- 2. feature-group ablations (spatial CV, mean of 15 layouts)
    groups = feature_groups(cols)
    R["group_only"] = {g: E.spatial_skill_over_layouts(M.ridge, X[c].values, y, xy) for g, c in groups.items()}
    R["drop_group"] = {g: E.spatial_skill_over_layouts(M.ridge, X[[x for x in cols if x not in c]].values, y, xy)
                       for g, c in groups.items()}

    # ---- 3. single-feature models
    single = {}
    for c in ("TI", "TI_exp1", "TI_r250", "TI_nearest_aadt_over_d", "nearest_aadt_log", "d_road_any",
              "road_tertiary_len60", "wood_f250"):
        v = d[[c]].values.astype(float)
        single[c] = E.spatial_skill_over_layouts(M.traffic_index, np.log1p(v) if c == "d_road_any" else v, y, xy)
    R["single_feature"] = single

    # ---- 4. other model families
    R["random_forest"] = E.spatial_skill_over_layouts(M.random_forest, X.values, y, xy, seeds=4)
    R["ridge_plus_elevation"] = E.spatial_skill_over_layouts(M.ridge, np.c_[X.values, d.elevationMeters.values], y, xy)

    # ---- 5. Traffic-Index line fitted on all data, slope uncertainty by region bootstrap
    slope, intercept = np.polyfit(d.TI, y, 1)
    labels = S.kmeans_regions(xy, C.PRIMARY_K_REGIONS, C.PRIMARY_REGION_SEED)
    rng = np.random.default_rng(3)
    slopes = []
    for _ in range(2000):
        idx = np.concatenate([np.where(labels == r)[0] for r in rng.choice(np.unique(labels), 8)])
        slopes.append(np.polyfit(d.TI.values[idx], y[idx], 1)[0])
    R["traffic_index_fit"] = dict(slope=float(slope), intercept=float(intercept),
                                  r=float(np.corrcoef(d.TI, y)[0, 1]),
                                  slope_ci=np.percentile(slopes, [2.5, 97.5]).tolist())

    # ---- 6. noise floor, session effects, residual structure
    R["semivariogram"] = D.semivariogram(xy, y).to_dict("list")
    pred = pd.read_csv(C.RESULTS_DIR / "primary_predictions.csv")
    resid = y - pred.pred_traffic.values
    R["semivariogram_residual"] = D.semivariogram(xy, resid).to_dict("list")
    R["session_effects"] = D.session_effects(xy, resid)
    R["total_variance"] = float(y.var())

    # ---- 7. Ridge coefficients (penalty chosen by spatial inner CV on all data)
    _, alpha = M.ridge(X.values, y, xy, np.arange(n), np.arange(n), "spatial", np.random.default_rng(5))
    c0, lo, hi = D.coefficient_stability(X.values, y, alpha)
    R["ridge_coefficients"] = dict(feature=cols, coef=c0, lo=lo, hi=hi, alpha=float(alpha))

    # ---- 8. learning curve: spatial skill vs. share of training sites used
    lc = {}
    for frac in (0.25, 0.5, 0.75, 1.0):
        for name, (f, Xin) in {"traffic": (M.traffic_index, d[["TI"]].values), "ridge": (M.ridge, X.values)}.items():
            sk = []
            for s in range(8):
                lab, rg = S.kmeans_regions(xy, 8, s), np.random.default_rng(s)
                def subsampled():
                    for tr, te, g in S.leave_one_region_out(xy, lab):
                        yield (rg.choice(tr, int(len(tr) * frac), replace=False) if frac < 1 else tr), te, g
                sk.append(summarize(E.run_cv(f, Xin, y, xy, subsampled(), "spatial", seed=s), y)["skill"])
            lc[f"{name}|{frac}"] = float(np.mean(sk))
    R["learning_curve"] = lc
    save_json(R, C.RESULTS_DIR / "robustness_results.json")
    print("robustness checks written to results/robustness_results.json")


if __name__ == "__main__":
    main()
