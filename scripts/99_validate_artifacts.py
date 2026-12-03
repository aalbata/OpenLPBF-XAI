#!/usr/bin/env python3
"""Validate the released result files.

The checks use only files distributed with this repository and train no
model. They cover

1. required files;
2. the dataset index and the severity labels (counts and value ranges);
3. run coverage: every planned run of scripts 03, 08 and 12 has a metric
   record and a prediction file with the recorded number of test layers;
4. prediction files: balanced accuracy, ROC-AUC and, where recorded, the
   severity MAE recomputed from every prediction file agree with the
   recorded values to within their rounding;
5. determinism: the primary runs of scripts/03_train_models.py and the
   repeated runs of split configuration 1 with the primary seed hold
   identical predictions;
6. reported results, recomputed from the result files and compared with
   the values reported for the study.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
ERRORS: list[str] = []

FIGURES = ["pipeline", "severity", "splits", "comparisons", "transfer", "severity_scatter",
           "xai_example"]
TABLES = ["dataset_summary", "hyperparameters", "main_benchmark", "severity_references",
          "severity_definitions", "cross_job", "cross_job_severity", "external_builds",
          "xai_metrics"]

# Values reported for the study (rounded as reported); each is recomputed below.
REPORTED = {
    "PB ResNet-18 balanced accuracy, mean of 15 runs": ("main", "pb_resnet18", "balanced_accuracy", 0.850, 3),
    "PB ResNet-18 ROC-AUC, mean of 15 runs": ("main", "pb_resnet18", "roc_auc", 0.939, 3),
    "PB ResNet-18 severity MAE, mean of 15 runs": ("main", "pb_resnet18", "sev_mae", 7.96, 2),
    "late fusion severity MAE, mean of 15 runs": ("main", "fusion_late", "sev_mae", 8.53, 2),
    "cross-attention balanced accuracy, mean of 15 runs": ("main", "fusion_xattn", "balanced_accuracy", 0.814, 3),
}


def passed(message: str) -> None:
    print(f"  [ok] {message}")


def failed(message: str) -> None:
    ERRORS.append(message)
    print(f"  [FAIL] {message}")


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC from mid-ranks (ties count one half)."""
    r = rankdata(p)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def balanced_accuracy(y: np.ndarray, p: np.ndarray) -> float:
    pred = p >= 0.5
    return float(((pred & (y == 1)).sum() / (y == 1).sum()
                  + (~pred & (y == 0)).sum() / (y == 0).sum()) / 2.0)


def require_files() -> None:
    print("1. Required files")
    required = [
        "README.md", "REPRODUCIBILITY.md", "DATASET_NOTES.md", "LICENSE", "CITATION.cff",
        "config.yaml", "requirements.txt", "run_all.py", "reproduce.py",
        "data/processed/index.csv", "data/processed/severity_labels.csv",
        "data/processed/split_configurations.csv",
        "results/dataset_audit.json", "results/model_metrics.csv",
        "results/repeated/main_runs.csv", "results/repeated/lojo_runs.csv",
        "results/repeated/severity_runs.csv", "results/repeated/split_configurations.csv",
        "results/references/reference_metrics.csv",
        "results/cross_job/recalibration.csv", "results/cross_job/ranking_diagnostics.csv",
        "results/external_builds/runs.csv", "results/external_builds/protocol_comparison.csv",
        "results/xai_per_image.csv", "results/xai_metrics.csv",
        "results/xai_verification.json", "results/xai_baseline.json",
        "results/summary/main_summary.csv", "results/summary/main_comparisons.csv",
        "results/summary/lojo_summary.csv", "results/summary/lojo_severity_reference.csv",
        "results/summary/recalibration_summary.csv",
        "results/summary/reference_comparisons.csv", "results/summary/severity_ranking.csv",
        "results/summary/xai_summary.csv", "results/summary/xai_differences.csv",
        "results/summary/interval_sensitivity.csv", "results/summary/position_reference.csv",
        "results/summary/layer_position.csv", "results/summary/severity_order_stability.csv",
        "results/external_builds/label_counts.csv",
    ]
    required += [f"publication_assets/figures/{f}.pdf" for f in FIGURES]
    required += [f"publication_assets/tables/{t}.tex" for t in TABLES]
    missing = [rel for rel in required if not (REPO / rel).is_file()]
    for rel in missing:
        failed(f"missing required file: {rel}")
    if not missing:
        passed(f"{len(required)} required files present")


def check_dataset() -> None:
    print("2. Dataset index and severity labels")
    index = pd.read_csv(REPO / "data/processed/index.csv")
    severity = pd.read_csv(REPO / "data/processed/severity_labels.csv")
    has_pb, has_ot = index["has_pb"].astype(bool), index["has_ot"].astype(bool)
    paired = index["paired"].astype(bool)
    expected = {
        "PB images": (int(has_pb.sum()), 2638),
        "OT images": (int(has_ot.sum()), 2674),
        "paired layers": (int(paired.sum()), 2636),
        "unpaired PB images": (int((has_pb & ~paired).sum()), 2),
        "unpaired OT images": (int((has_ot & ~paired).sum()), 38),
        "severity rows": (len(severity), len(index)),
    }
    for label, (actual, target) in expected.items():
        if actual == target:
            passed(f"{label}: {actual}")
        else:
            failed(f"{label}: expected {target}, found {actual}")
    if severity["severity"].between(0, 100, inclusive="both").all():
        passed("severity values within [0, 100]")
    else:
        failed("severity values outside [0, 100]")
    if set(index["split"].dropna().unique()) <= {"train", "val", "test", "buffer"}:
        passed("split labels recognized")
    else:
        failed(f"unexpected split values: {sorted(index['split'].dropna().unique())}")


def run_sets(cfg: dict) -> list[tuple[str, pd.DataFrame, Path, list[str]]]:
    """(label, metric records, prediction folder, expected run names)."""
    seeds = cfg["repeated"]["training_seeds"]
    n_conf = cfg["repeated"]["n_configurations"]
    main_m, lojo_m = cfg["models"]["main"], cfg["models"]["lojo"]
    jobs = [f"job{k}" for k in (1, 2, 3)]
    primary = [f"main_{m}" for m in main_m] + [f"lojo_{j}_{m}" for j in jobs for m in lojo_m]
    main = [f"main_c{c}_s{s}_{m}" for c in range(1, n_conf + 1) for s in seeds for m in main_m]
    lojo = [f"lojo_{j}_s{s}_{m}" for s in seeds for j in jobs for m in lojo_m]
    sev = [f"sev_{d}_s{s}_{m}" for d in cfg["severity_variants"] for s in seeds for m in main_m]
    ext = [f"lobo_b{b}_s{s}" for s in seeds for b in range(1, 6)]
    ext += [f"mixed_f{k}_s{s}" for s in seeds for k in range(5)]
    rep = RESULTS / "repeated"
    return [
        ("primary runs (03)", pd.read_csv(RESULTS / "model_metrics.csv"), RESULTS / "predictions", primary),
        ("main runs (08)", pd.read_csv(rep / "main_runs.csv"), rep / "predictions", main),
        ("cross-job runs (08)", pd.read_csv(rep / "lojo_runs.csv"), rep / "predictions", lojo),
        ("severity-definition runs (08)", pd.read_csv(rep / "severity_runs.csv"), rep / "predictions", sev),
        ("external-build runs (12)", pd.read_csv(RESULTS / "external_builds" / "runs.csv"),
         RESULTS / "external_builds" / "predictions", ext),
    ]


def check_runs(cfg: dict) -> None:
    print("3. Run coverage and 4. prediction files")
    for label, records, folder, expected in run_sets(cfg):
        names = list(records["run"])
        if sorted(names) != sorted(expected):
            failed(f"{label}: expected {len(expected)} runs, found {len(names)}")
            continue
        bad = []
        for row in records.to_dict("records"):
            path = folder / f"{row['run']}.csv"
            if not path.is_file():
                bad.append(f"{row['run']} (no prediction file)")
                continue
            d = pd.read_csv(path)
            y, p = d["y_true"].to_numpy(), d["prob"].to_numpy()
            if len(d) != int(row["n_test"]):
                bad.append(f"{row['run']} (rows)")
                continue
            checks = [("balanced_accuracy", balanced_accuracy(y, p)), ("roc_auc", auc(y, p))]
            if "sev_mae" in row and "sev_pred" in d:
                checks.append(("sev_mae", float(np.mean(np.abs(d["sev_pred"] - d["sev_true"])))))
            # the records hold metrics rounded to four decimals from values computed during
            # training (severity in single precision), so a recomputed value may lie on the other
            # side of a rounding boundary; agreement within half a unit of the fourth decimal,
            # plus a margin for single precision, is required
            for key, value in checks:
                if abs(value - row[key]) > 0.5e-4 + 1e-5:
                    bad.append(f"{row['run']} ({key} {value:.6f} vs {row[key]})")
        if bad:
            failed(f"{label}: {len(bad)} inconsistent runs, e.g. {bad[:3]}")
        else:
            passed(f"{label}: {len(names)} runs, metrics recomputed from every prediction file")


def check_repeated_primary(cfg: dict) -> None:
    print("5. Primary runs repeated by scripts/08_repeated_runs.py")
    seed = int(cfg["seed"])
    metrics = pd.read_csv(RESULTS / "model_metrics.csv")
    mismatched = []
    for run in metrics["run"]:
        if run.startswith("main_"):
            twin = f"main_c1_s{seed}_{run[len('main_'):]}"
        else:
            job, model = run[len("lojo_"):].split("_", 1)
            twin = f"lojo_{job}_s{seed}_{model}"
        a = (RESULTS / "predictions" / f"{run}.csv").read_bytes()
        b = (RESULTS / "repeated" / "predictions" / f"{twin}.csv").read_bytes()
        if a != b:
            mismatched.append(run)
    if mismatched:
        failed(f"repeated predictions differ from the primary runs: {mismatched}")
    else:
        passed(f"{len(metrics)} primary runs reproduced byte for byte by the repeated runs")


def check_reported() -> None:
    print("6. Reported results")
    runs = {"main": pd.read_csv(RESULTS / "repeated" / "main_runs.csv")}
    for label, (stage, model, metric, target, nd) in REPORTED.items():
        d = runs[stage]
        value = float(d.loc[d["model"] == model, metric].mean())
        if round(value, nd) == target:
            passed(f"{label}: {value:.{nd}f}")
        else:
            failed(f"{label}: reported {target}, recomputed {value:.{nd + 2}f}")


def main() -> int:
    cfg = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    require_files()
    if ERRORS:
        print("\nValidation stopped because required files are missing.")
        return 1
    check_dataset()
    check_runs(cfg)
    check_repeated_primary(cfg)
    check_reported()
    print()
    if ERRORS:
        print(f"VALIDATION FAILED: {len(ERRORS)} issue(s)")
        return 1
    print("VALIDATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
