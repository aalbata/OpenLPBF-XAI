#!/usr/bin/env python3
"""Simple severity references on the cached frozen features (scikit-learn).

For every split configuration (data/processed/split_configurations.csv) the
references are fitted on the training layers, their settings are chosen on
the validation layers, and they are scored on the paired test layers used
by the neural models:

constant     mean severity of the training layers;
two_stage    defect score of the PB-only ResNet-18 run of the same
             configuration and training seed, times the mean severity of
             the defective training layers;
ridge_*      ridge regression on standardized pooled ResNet-18 features of
             PB, OT, or both concatenated; penalty chosen on validation MAE
             from 13 values between 1e-2 and 1e4;
hgb_*        histogram gradient boosting on the same feature sets; learning
             rate 0.05, number of iterations (100, 200 or 400) chosen on
             validation MAE, other settings at their defaults, random
             state 17.

Predictions are clipped to [0, 100] as for the neural models. Unimodal
references train on every layer of their modality in the training split,
like the unimodal neural models; the PB+OT references train on paired
layers. Writes results/references/reference_metrics.csv and per-layer
predictions in results/references/predictions/. Requires the main stage of
scripts/08_repeated_runs.py for the two-stage reference.

The constant, ridge and gradient-boosting references are also fitted in the
three leave-one-job-out folds of the neural models: the validation blocks of
split configuration 1 in the two training jobs select the setting, every
other layer of these jobs is used for fitting, and the paired layers of the
held-out job are the test layers. Writes
results/references/lojo_reference_metrics.csv and the per-layer predictions
results/references/predictions/lojo_job*_*.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.splits import lojo_membership  # noqa: E402
from src.training.metrics import severity_metrics  # noqa: E402
from src.training.utils import save_predictions  # noqa: E402

PROCESSED = REPO / "data" / "processed"
CACHE = PROCESSED / "cache"
REPEATED = REPO / "results" / "repeated"
OUT = REPO / "results" / "references"
ALPHAS = np.logspace(-2, 4, 13)
HGB_ITERS = (100, 200, 400)
RANDOM_STATE = 17


def load_inputs():
    index = pd.read_csv(PROCESSED / "index.csv")
    for c in ("pb_file", "ot_file"):
        index[c] = index[c].fillna("")
    for c in ("paired", "has_pb", "has_ot"):
        index[c] = index[c].astype(bool)
    sev = pd.read_csv(PROCESSED / "severity_labels.csv")
    assert (index["job"].values == sev["job"].values).all()
    assert (index["counter"].values == sev["counter"].values).all()
    configs = pd.read_csv(PROCESSED / "split_configurations.csv")
    assert (configs["job"].values == index["job"].values).all()
    assert (configs["counter"].values == index["counter"].values).all()
    feats = {mod: np.load(CACHE / f"resnet18_{mod}_pooled.npy").astype(np.float64)
             for mod in ("pb", "ot")}
    return index, sev["severity"].to_numpy(), configs, feats


def feature_matrix(feats, rows, which):
    if which == "pb":
        return feats["pb"][rows]
    if which == "ot":
        return feats["ot"][rows]
    return np.hstack([feats["pb"][rows], feats["ot"][rows]])


def fit_select(kind, Xtr, ytr, Xva, yva):
    """Fit every candidate setting and keep the one with the lowest validation MAE."""
    best = None
    if kind == "ridge":
        scaler = StandardScaler().fit(Xtr)
        Ztr, Zva = scaler.transform(Xtr), scaler.transform(Xva)
        for a in ALPHAS:
            m = Ridge(alpha=a).fit(Ztr, ytr)
            mae = np.mean(np.abs(np.clip(m.predict(Zva), 0, 100) - yva))
            if best is None or mae < best[0]:
                best = (mae, a, m)
        mae, a, m = best
        return (lambda X: np.clip(m.predict(scaler.transform(X)), 0, 100)), \
            {"setting": f"alpha={a:.4g}", "val_sev_mae": mae}
    # One fit with the largest iteration count; the model after k iterations
    # is the k-th stage of that fit, so staged predictions score every
    # candidate count without refitting.
    m = HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=max(HGB_ITERS), early_stopping=False,
        random_state=RANDOM_STATE).fit(Xtr, ytr)
    for k, pred in enumerate(m.staged_predict(Xva), start=1):
        if k in HGB_ITERS:
            mae = np.mean(np.abs(np.clip(pred, 0, 100) - yva))
            if best is None or mae < best[0]:
                best = (mae, k)
    mae, it = best

    def predict(X):
        for k, pred in enumerate(m.staged_predict(X), start=1):
            if k == it:
                return np.clip(pred, 0, 100)
        raise RuntimeError("iteration count not reached")

    return predict, {"setting": f"max_iter={it}", "val_sev_mae": mae}


def lojo_references(index, sev, configs, feats) -> pd.DataFrame:
    """Constant, ridge and gradient-boosting references in the leave-one-job-out folds."""
    split = configs["split_c1"].to_numpy()
    assert (index["split"].to_numpy() == split).all(), "configuration 1 differs from the index"
    paired = index["paired"].to_numpy()
    rows = []
    for k, job in enumerate(sorted(index["job"].unique()), start=1):
        member = lojo_membership(index, job).to_numpy()
        test = np.flatnonzero((member == "test") & paired)
        y_test = sev[test]
        tag = f"job{k}"

        def record(name, pred, extra):
            m = severity_metrics(y_test, pred)
            rows.append({"test_job": tag, "reference": name, "n_test": len(test),
                         **{key: round(v, 4) for key, v in m.items()}, **extra})
            save_predictions(OUT / "predictions" / f"lojo_{tag}_{name}.csv", {
                "job": index.loc[test, "job"].values,
                "counter": index.loc[test, "counter"].values,
                "sev_true": y_test, "sev_pred": pred,
            })
            print(f"[lojo {tag}] {name:10s} MAE {m['sev_mae']:.3f} "
                  f"rho {m['sev_spearman']:.3f} {extra.get('setting', '')}", flush=True)

        fit_any = member == "train"
        record("constant", np.full(len(test), sev[fit_any].mean()),
               {"setting": f"mean={sev[fit_any].mean():.3f}"})
        for which in ("pb", "ot", "pbot"):
            have = paired if which == "pbot" else index[f"has_{which}"].to_numpy()
            tr = np.flatnonzero((member == "train") & have)
            va = np.flatnonzero((member == "val") & have)
            Xtr, Xva = feature_matrix(feats, tr, which), feature_matrix(feats, va, which)
            Xte = feature_matrix(feats, test, which)
            for kind in ("ridge", "hgb"):
                predict, extra = fit_select(kind, Xtr, sev[tr], Xva, sev[va])
                extra["val_sev_mae"] = round(float(extra["val_sev_mae"]), 4)
                record(f"{kind}_{which}", predict(Xte), extra)
    return pd.DataFrame(rows)


def main() -> int:
    cfg = yaml.safe_load(open(REPO / "config.yaml"))
    index, sev, configs, feats = load_inputs()
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    rows = []
    n_cfg = cfg["repeated"]["n_configurations"]
    for c in range(1, n_cfg + 1):
        split = configs[f"split_c{c}"].to_numpy()
        test = np.flatnonzero((split == "test") & index["paired"].to_numpy())
        y_test = sev[test]

        def record(name, pred, extra):
            m = severity_metrics(y_test, pred)
            rows.append({"configuration": c, "reference": name,
                         "n_test": len(test),
                         **{k: round(v, 4) for k, v in m.items()}, **extra})
            save_predictions(OUT / "predictions" / f"c{c}_{name}.csv", {
                "job": index.loc[test, "job"].values,
                "counter": index.loc[test, "counter"].values,
                "sev_true": y_test, "sev_pred": pred,
            })
            print(f"[c{c}] {name:14s} MAE {m['sev_mae']:.3f} "
                  f"rho {m['sev_spearman']:.3f} {extra.get('setting', '')}", flush=True)

        # constant
        tr_any = np.flatnonzero(split == "train")
        record("constant", np.full(len(test), sev[tr_any].mean()),
               {"setting": f"mean={sev[tr_any].mean():.3f}", "seed": ""})

        # two-stage, per training seed
        pos_mean = sev[tr_any][index.loc[tr_any, "label_any"].to_numpy() == 1].mean()
        for seed in cfg["repeated"]["training_seeds"]:
            p = pd.read_csv(REPEATED / "predictions" / f"main_c{c}_s{seed}_pb_resnet18.csv")
            assert (p["counter"].values == index.loc[test, "counter"].values).all()
            assert (p["job"].values == index.loc[test, "job"].values).all()
            record(f"two_stage_s{seed}", p["prob"].to_numpy() * pos_mean,
                   {"setting": f"positive_mean={pos_mean:.3f}", "seed": seed})

        # learned references on frozen features
        for which in ("pb", "ot", "pbot"):
            if which == "pbot":
                have = index["paired"].to_numpy()
            else:
                have = index[f"has_{which}"].to_numpy()
            tr = np.flatnonzero((split == "train") & have)
            va = np.flatnonzero((split == "val") & have)
            Xtr, Xva = feature_matrix(feats, tr, which), feature_matrix(feats, va, which)
            Xte = feature_matrix(feats, test, which)
            for kind in ("ridge", "hgb"):
                predict, extra = fit_select(kind, Xtr, sev[tr], Xva, sev[va])
                extra["val_sev_mae"] = round(float(extra["val_sev_mae"]), 4)
                record(f"{kind}_{which}", predict(Xte), {**extra, "seed": ""})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reference_metrics.csv", index=False, lineterminator="\n")
    print("===== SEVERITY REFERENCES (mean over configurations) =====")
    df["family"] = df["reference"].str.replace(r"_s\d+$", "", regex=True)
    print(df.groupby("family")[["sev_mae", "sev_rmse", "sev_spearman"]]
          .mean().round(3).sort_values("sev_mae").to_string())
    print("wrote", (OUT / "reference_metrics.csv").relative_to(REPO))

    lj = lojo_references(index, sev, configs, feats)
    lj.to_csv(OUT / "lojo_reference_metrics.csv", index=False, lineterminator="\n")
    print("===== SEVERITY REFERENCES, LEAVE-ONE-JOB-OUT =====")
    print(lj.pivot(index="reference", columns="test_job", values="sev_mae").round(3).to_string())
    print("wrote", (OUT / "lojo_reference_metrics.csv").relative_to(REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main())
