#!/usr/bin/env python3
"""Cross-job analyses on the leave-one-job-out (LOJO) runs.

Requires the lojo stage of scripts/08_repeated_runs.py. Writes to
results/cross_job/:

threshold_reset.csv
    Decision threshold reset on n labeled layers of the held-out job
    (n = 10, 20, 50), drawn at random 500 times per job and n; the same
    draws are used for every model and training seed. A draw that holds a
    single class is drawn again (redraws are counted). The threshold is
    chosen by src/thresholds.py from the labels of the drawn layers alone.
    On the remaining layers of the job the file gives the mean balanced
    accuracy over the draws at the fixed threshold 0.5 (fixed_ba_mean), at
    the reset threshold (reset_ba_mean, with its 2.5 and 97.5 percentiles
    over the draws) and at the best single threshold for these same layers
    (best_ba_mean, an upper bound that uses their labels), the share of
    draws in which the reset threshold classifies every layer the same way
    (constant_share), and the ROC-AUC on the whole job.
build_order.csv
    Number of layers, in build order, before both classes have appeared
    at least five times in each job.
ranking_diagnostics.csv
    Per held-out job and model: ROC-AUC of the defect score (the sigmoid
    output, column prob of the prediction files) against the layer label
    and against each modality's own annotation label, mean score, and share
    of layers predicted defective at the threshold 0.5.
image_intensity.csv
    Per job and modality: mean gray level of the preprocessed images by
    layer label, and the within-job ROC-AUC of the mean gray level as a
    score for the layer label.
job_separability.csv
    Balanced accuracy of a logistic regression that predicts the build job
    from the frozen pooled features (5-fold stratified cross-validation,
    paired layers), per modality and encoder.

With ``--control lojosplit``, the script computes only the threshold reset,
for the runs of the lojosplit stage (validation blocks chosen from the two
training jobs of each fold), with the same draws of labeled layers as the
main analysis, and writes threshold_reset_lojosplit.csv in the format of
threshold_reset.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.dataset import PREP_SUBDIRS, prep_root  # noqa: E402
from src.thresholds import evaluate_reset  # noqa: E402

PROCESSED = REPO / "data" / "processed"
REPEATED = REPO / "results" / "repeated"
OUT = REPO / "results" / "cross_job"
N_LABELED = (10, 20, 50)
N_DRAWS = 500
DRAW_SEED = 20261202
MIN_PER_CLASS = 5


def load_index() -> pd.DataFrame:
    index = pd.read_csv(PROCESSED / "index.csv")
    for c in ("pb_file", "ot_file"):
        index[c] = index[c].fillna("")
    for c in ("paired", "pb_defect", "ot_defect"):
        index[c] = index[c].astype(bool)
    return index


def labeled_draws(y: np.ndarray, n: int, rng) -> tuple[list, int]:
    draws, redraws = [], 0
    while len(draws) < N_DRAWS:
        d = rng.choice(len(y), size=n, replace=False)
        if len(np.unique(y[d])) < 2:
            redraws += 1
            continue
        draws.append(d)
    return draws, redraws


def reset_summary(ev: pd.DataFrame) -> dict:
    """Means over the draws of the evaluations of src.thresholds.evaluate_reset."""
    return {
        "fixed_ba_mean": round(float(ev["fixed_ba"].mean()), 6),
        "reset_ba_mean": round(float(ev["reset_ba"].mean()), 6),
        "reset_ba_p2_5": round(float(np.percentile(ev["reset_ba"], 2.5)), 6),
        "reset_ba_p97_5": round(float(np.percentile(ev["reset_ba"], 97.5)), 6),
        "best_ba_mean": round(float(ev["best_ba"].mean()), 6),
        "constant_share": round(float(np.isinf(ev["threshold"]).mean()), 6),
    }


def threshold_reset(runs: pd.DataFrame, job_order: list[str]) -> pd.DataFrame:
    rows = []
    for ji, js in enumerate(job_order, start=1):
        sub = runs[runs["test_job"] == js]
        first = sub.iloc[0]["run"]
        y = pd.read_csv(REPEATED / "predictions" / f"{first}.csv")["y_true"].to_numpy()
        for n in N_LABELED:
            rng = np.random.default_rng([DRAW_SEED, ji, n])
            draws, redraws = labeled_draws(y, n, rng)
            for _, r in sub.iterrows():
                d = pd.read_csv(REPEATED / "predictions" / f"{r['run']}.csv")
                assert (d["y_true"].to_numpy() == y).all()
                s = d["prob"].to_numpy()
                ev = pd.DataFrame([evaluate_reset(y, s, lab) for lab in draws])
                rows.append({
                    "test_job": js, "model": r["model"], "seed": int(r["seed"]),
                    "n_labeled": n, "n_draws": N_DRAWS, "redraws": redraws,
                    **reset_summary(ev),
                    "roc_auc": round(float(roc_auc_score(y, s)), 6),
                })
        print(f"[threshold reset] {js} done", flush=True)
    return pd.DataFrame(rows)


def build_order(index: pd.DataFrame, job_short: dict) -> pd.DataFrame:
    rows = []
    for j, g in index[index["paired"]].sort_values("counter").groupby("job"):
        y = g["label_any"].to_numpy()
        c1, c0 = np.cumsum(y == 1), np.cumsum(y == 0)
        ok = np.flatnonzero((c1 >= MIN_PER_CLASS) & (c0 >= MIN_PER_CLASS))
        need = int(ok[0] + 1) if len(ok) else -1
        rows.append({
            "job": job_short[j], "paired_layers": len(y),
            "positives_in_first_10": int(y[:10].sum()),
            "positives_in_first_20": int(y[:20].sum()),
            "positives_in_first_50": int(y[:50].sum()),
            "layers_until_both_classes_5": need,
            "share_of_job": round(need / len(y), 6) if need > 0 else np.nan,
        })
    return pd.DataFrame(rows)


def ranking_diagnostics(runs: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    rows = []
    lab = index[["job", "counter", "pb_defect", "ot_defect"]]
    for _, r in runs.iterrows():
        d = pd.read_csv(REPEATED / "predictions" / f"{r['run']}.csv").merge(
            lab, on=["job", "counter"], how="left")
        out = {"test_job": r["test_job"], "model": r["model"], "seed": int(r["seed"]),
               "roc_auc_layer_label": roc_auc_score(d["y_true"], d["prob"])}
        for mod in ("pb", "ot"):
            yy = d[f"{mod}_defect"].astype(int)
            out[f"roc_auc_{mod}_label"] = (roc_auc_score(yy, d["prob"])
                                           if yy.nunique() == 2 else np.nan)
        out["mean_score"] = d["prob"].mean()
        out["share_predicted_defective"] = float((d["prob"] >= 0.5).mean())
        rows.append({k: (round(v, 6) if isinstance(v, float) else v)
                     for k, v in out.items()})
    return pd.DataFrame(rows)


def image_intensity(index: pd.DataFrame, job_short: dict) -> pd.DataFrame:
    cache = PROCESSED / "image_gray_levels.csv"
    if cache.exists():
        gray = pd.read_csv(cache)
    else:
        recs = []
        p = index[index["paired"]]
        for _, r in p.iterrows():
            rec = {"job": r["job"], "counter": int(r["counter"])}
            for mod in ("pb", "ot"):
                path = prep_root(REPO) / PREP_SUBDIRS[mod] / r[f"{mod}_file"]
                with Image.open(path) as im:
                    rec[f"{mod}_gray"] = float(np.asarray(im.convert("L"),
                                                          dtype=np.float64).mean() / 255.0)
            recs.append(rec)
        gray = pd.DataFrame(recs)
        gray.to_csv(cache, index=False, lineterminator="\n")
    d = gray.merge(index[["job", "counter", "label_any", "pb_defect", "ot_defect"]],
                   on=["job", "counter"])
    rows = []
    for j, g in d.groupby("job"):
        for mod in ("pb", "ot"):
            v = g[f"{mod}_gray"]
            rows.append({
                "job": job_short[j], "modality": mod, "n": len(g),
                "gray_mean": round(v.mean(), 6), "gray_sd": round(v.std(), 6),
                "gray_mean_defective": round(v[g["label_any"] == 1].mean(), 6),
                "gray_mean_clean": round(v[g["label_any"] == 0].mean(), 6),
                "roc_auc_gray_vs_label": round(roc_auc_score(g["label_any"], v), 6),
                "roc_auc_gray_vs_own_label": round(
                    roc_auc_score(g[f"{mod}_defect"].astype(int), v), 6)
                if g[f"{mod}_defect"].nunique() == 2 else np.nan,
            })
    return pd.DataFrame(rows)


def job_separability(cfg, index: pd.DataFrame) -> pd.DataFrame:
    rows = []
    paired = np.flatnonzero(index["paired"].to_numpy())
    jobs = index.loc[paired, "job"].to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg["seed"])
    for bb in cfg["features"]["backbones"]:
        for mod in ("pb", "ot"):
            X = np.load(PROCESSED / "cache" / f"{bb}_{mod}_pooled.npy")[paired].astype(np.float64)
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
            pred = cross_val_predict(clf, X, jobs, cv=cv)
            rows.append({"encoder": bb, "modality": mod, "n": len(jobs),
                         "job_balanced_accuracy": round(
                             balanced_accuracy_score(jobs, pred), 6),
                         "chance": round(1 / len(np.unique(jobs)), 6)})
    return pd.DataFrame(rows)


def control_reset(stage: str) -> int:
    """Threshold reset on the runs of a control stage of the folds, with the main draws.

    The draws are positions in the prediction files, so the control runs must list the
    layers of every held-out job in the same order as the runs of the lojo stage.
    """
    index = load_index()
    jobs = sorted(index["job"].unique())
    job_order = [f"job{i+1}" for i in range(len(jobs))]
    runs = pd.read_csv(REPEATED / f"{stage}_runs.csv")
    lojo = pd.read_csv(REPEATED / "lojo_runs.csv")
    key = ["test_job", "model", "seed"]
    have = set(map(tuple, runs[key].astype(str).to_numpy()))
    need = set(map(tuple, lojo[key].astype(str).to_numpy()))
    if have != need or len(runs) != len(lojo):
        raise SystemExit(f"{stage}: the runs do not match those of the lojo stage "
                         f"({len(runs)} of {len(lojo)} present)")
    for js in job_order:
        a = pd.read_csv(REPEATED / "predictions" / f"{lojo[lojo['test_job'] == js].iloc[0]['run']}.csv")
        b = pd.read_csv(REPEATED / "predictions" / f"{runs[runs['test_job'] == js].iloc[0]['run']}.csv")
        if not (a[["job", "counter", "y_true"]].to_numpy() == b[["job", "counter", "y_true"]].to_numpy()).all():
            raise SystemExit(f"{stage}: the layers of {js} are not in the order of the lojo stage")
    OUT.mkdir(parents=True, exist_ok=True)
    rc = threshold_reset(runs, job_order)
    rc.to_csv(OUT / f"threshold_reset_{stage}.csv", index=False, lineterminator="\n")
    print(f"===== THRESHOLD RESET, {stage} (mean over seeds) =====")
    print(rc.groupby(["n_labeled", "test_job", "model"])[
        ["fixed_ba_mean", "reset_ba_mean", "best_ba_mean", "constant_share", "roc_auc"]]
        .mean().round(3).to_string())
    print(f"wrote results/cross_job/threshold_reset_{stage}.csv")
    return 0


def main() -> int:
    args = sys.argv[1:]
    if args:
        if args != ["--control", "lojosplit"]:
            raise SystemExit("usage: python scripts/10_cross_job_analysis.py [--control lojosplit]")
        return control_reset("lojosplit")
    cfg = yaml.safe_load(open(REPO / "config.yaml"))
    index = load_index()
    jobs = sorted(index["job"].unique())
    job_short = {j: f"job{i+1}" for i, j in enumerate(jobs)}
    runs = pd.read_csv(REPEATED / "lojo_runs.csv")
    OUT.mkdir(parents=True, exist_ok=True)

    bo = build_order(index, job_short)
    bo.to_csv(OUT / "build_order.csv", index=False, lineterminator="\n")
    print("===== BUILD ORDER =====")
    print(bo.to_string(index=False))

    rd = ranking_diagnostics(runs, index)
    rd.to_csv(OUT / "ranking_diagnostics.csv", index=False, lineterminator="\n")
    print("===== RANKING DIAGNOSTICS (mean over seeds) =====")
    print(rd.groupby(["test_job", "model"]).mean(numeric_only=True)
          .drop(columns="seed").round(3).to_string())

    ii = image_intensity(index, job_short)
    ii.to_csv(OUT / "image_intensity.csv", index=False, lineterminator="\n")
    print("===== IMAGE GRAY LEVEL BY JOB =====")
    print(ii.to_string(index=False))

    js = job_separability(cfg, index)
    js.to_csv(OUT / "job_separability.csv", index=False, lineterminator="\n")
    print("===== JOB SEPARABILITY OF FROZEN FEATURES =====")
    print(js.to_string(index=False))

    rc = threshold_reset(runs, [job_short[j] for j in jobs])
    rc.to_csv(OUT / "threshold_reset.csv", index=False, lineterminator="\n")
    print("===== THRESHOLD RESET (mean over seeds) =====")
    print(rc.groupby(["n_labeled", "test_job", "model"])[
        ["fixed_ba_mean", "reset_ba_mean", "best_ba_mean", "constant_share", "roc_auc"]]
        .mean().round(3).to_string())
    print("wrote results/cross_job/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
