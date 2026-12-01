"""Step 2 - Train and evaluate the models (the core of the proposal).

Compares four predictors under two validation philosophies:

* **random** splits (80/20 x 1000, single seed-42 split, 5-fold x 20), and
* **spatial** hold-out: whole geographic regions are left out
  (k-means regions k = 5/8/12, square grids, and buffered variants).

Also reports a region-bootstrap interval and a label-permutation test for the
primary spatial scheme (8 regions, seed 0).

Writes ``results/evaluation_results.json``, ``results/primary_predictions.csv``
and ``results/per_region_metrics.csv``.
"""
import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from princeton_noise import config as C
from princeton_noise import splits as S
from princeton_noise import evaluation as E
from princeton_noise.dataset import MODEL_KEYS, MODEL_NAMES, modeling_data, model_specs, save_json
from princeton_noise.metrics import summarize, region_bootstrap_ci


def main():
    d, y, xy, X, Xb = modeling_data()
    specs = model_specs(d, X, Xb)
    n = len(y)
    print(f"{n} sites, {X.shape[1]} features (full) / {Xb.shape[1]} (built environment only)")
    R = {"n_sites": n, "n_features_full": X.shape[1], "n_features_built": Xb.shape[1]}

    # ---- 1. random splits
    R["random8020"] = {k: E.random_split_skills(f, Xin, y, xy, C.N_RANDOM_SPLITS)
                       for k, (f, Xin) in specs.items() if k != "mean"}
    R["single_split_seed42"] = {k: E.single_split(f, Xin, y, xy) for k, (f, Xin) in specs.items()}
    R["random5fold"] = {}
    for k, (f, Xin) in specs.items():
        t = E.run_cv(f, Xin, y, xy, S.random_kfold(n, 5, C.N_RANDOM_KFOLD_REPEATS), "random")
        per_rep = [summarize(g, y)["skill"] for _, g in t.groupby(t.gid.map(lambda g: g[0]))]
        R["random5fold"][k] = dict(skill_mean=float(np.mean(per_rep)), skill_sd=float(np.std(per_rep)),
                                   rmse=summarize(t, y)["rmse"])
    print("random splits done")

    # ---- 2. spatial hold-out, many layouts
    R["spatial"] = {}
    for k in (5, 8, 12):
        for key, (f, Xin) in specs.items():
            R["spatial"][f"kmeans{k}|{key}"] = [
                summarize(E.run_cv(f, Xin, y, xy, S.leave_one_region_out(xy, S.kmeans_regions(xy, k, s)),
                                   "spatial", seed=s), y) for s in range(C.N_REGION_LAYOUTS)]
    for size in C.GRID_SIZES_M:
        for key, (f, Xin) in specs.items():
            res = []
            for s in range(C.N_GRID_OFFSETS):
                lab = S.grid_regions(xy, size, np.random.default_rng(100 + s))
                res.append(summarize(E.run_cv(f, Xin, y, xy, S.leave_one_region_out(xy, lab), "spatial", seed=s), y))
            R["spatial"][f"grid{size}|{key}"] = res
    for buf in C.BUFFER_DISTANCES_M:
        for key, (f, Xin) in specs.items():
            R["spatial"][f"kmeans8_buf{buf}|{key}"] = [
                summarize(E.run_cv(f, Xin, y, xy, S.leave_one_region_out(xy, S.kmeans_regions(xy, 8, s), buffer=buf),
                                   "spatial", seed=s), y) for s in range(C.N_REGION_LAYOUTS)]
    print("spatial layouts done")

    # ---- 3. primary spatial scheme
    labels = S.kmeans_regions(xy, C.PRIMARY_K_REGIONS, C.PRIMARY_REGION_SEED)
    prim = {k: E.run_cv(f, Xin, y, xy, S.leave_one_region_out(xy, labels), "spatial", seed=0)
            for k, (f, Xin) in specs.items()}
    R["primary"] = {k: dict(**summarize(prim[k], y),
                            ci=None if k == "mean" else region_bootstrap_ci(y, prim[k], C.N_BOOTSTRAP))
                    for k in MODEL_KEYS}
    R["primary_ridge_minus_traffic_ci"] = region_bootstrap_ci(y, prim["ridge"], C.N_BOOTSTRAP, other=prim["traffic"])

    out = pd.DataFrame({"site": np.arange(n), "region": labels, "measured_db": y})
    for k in MODEL_KEYS:
        t = prim[k].sort_values("i")
        out[f"pred_{k}"] = t.pred.values
    out["train_mean_db"] = prim["mean"].sort_values("i").base.values
    out.to_csv(C.RESULTS_DIR / "primary_predictions.csv", index=False)

    rows = []
    for r in np.unique(labels):
        m = labels == r
        row = dict(region=int(r), n=int(m.sum()), mean_db=float(y[m].mean()), sd_db=float(y[m].std()))
        for k in MODEL_KEYS:
            e = y[m] - out.loc[m, f"pred_{k}"].values
            b = y[m] - out.loc[m, "train_mean_db"].values
            row[f"{k}_rmse"] = float(np.sqrt((e ** 2).mean()))
            row[f"{k}_skill"] = float(1 - (e ** 2).sum() / (b ** 2).sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "per_region_metrics.csv", index=False)

    # ---- 4. permutation test
    R["permutation"] = {}
    for k in ("traffic", "ridge"):
        f, Xin = specs[k]
        null = E.permutation_null(f, Xin, y, xy, labels, C.N_PERMUTATIONS)
        obs = R["primary"][k]["skill"]
        R["permutation"][k] = dict(null=null, observed=obs,
                                   p_value=float((1 + np.sum(np.array(null) >= obs)) / (1 + len(null))))
    save_json(R, C.RESULTS_DIR / "evaluation_results.json")

    # ---- human-readable headline table
    lines = ["| Model | Random 80/20 (median) | Spatial, 8 regions | RMSE on unseen regions (dB) |", "|---|---|---|---|"]
    for k in MODEL_KEYS:
        rnd = "0.00" if k == "mean" else f"{np.median(R['random8020'][k]['skill']):.2f}"
        lines.append(f"| {MODEL_NAMES[k]} | {rnd} | {R['primary'][k]['skill']:.2f} | {R['primary'][k]['rmse']:.1f} |")
    (C.RESULTS_DIR / "headline_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
