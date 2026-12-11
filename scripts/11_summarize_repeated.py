#!/usr/bin/env python3
"""Summaries and intervals for the repeated runs, references and explanations.

Reads the outputs of scripts/08_repeated_runs.py, 09_severity_references.py,
10_cross_job_analysis.py and 04_evaluate_xai.py and writes
results/summary/:

main_summary.csv          per model: mean of every metric over all runs
                          (split configurations x training seeds), mean
                          standard deviation across seeds within a
                          configuration, standard deviation of the
                          configuration means, and the lowest and highest
                          configuration mean.
main_comparisons.csv      paired differences (first model minus second) per
                          split configuration: each fusion model against
                          PB-only ResNet-18 and against the best
                          single-sensor model (chosen per metric by mean
                          validation value over all runs).
interval_sensitivity.csv  number of paired comparisons whose interval
                          excludes zero when chunks of 10, 20 or 40 layers
                          or whole test blocks are resampled.
position_reference.csv    per split configuration: balanced accuracy of a
                          reference that uses no image and gives every
                          test layer the label of the nearest training
                          layer of its job; the number of test blocks; the
                          share of the defective paired test layers whose
                          run of consecutive annotated layers also reaches
                          a training layer; the median distance, in layer
                          counters, from a paired test layer to the nearest
                          training layer of its job; and the number of
                          distinct paired layers tested in configurations
                          1 to the current one.
layer_position.csv        per job: ROC-AUC of the layer number as a score
                          for the layer label, and the number of runs of
                          consecutive layers with the same label.
lojo_summary.csv          leave-one-job-out metrics per held-out job and
                          model: mean, lowest and highest over seeds, and
                          the rank correlation of the severity output and
                          of the defect score with the index among the
                          annotated layers. A correlation that is not
                          defined, because a run gives one output for all
                          annotated layers, is left out of the mean and
                          the range.
lojo_severity_reference.csv
                          per held-out job: mean severity index of the
                          training layers and of the held-out paired
                          layers, and the MAE of the constant prediction
                          equal to the training mean.
threshold_reset_summary.csv
                          threshold reset per job, model and number of
                          labeled layers: balanced accuracy on the remaining
                          layers at 0.5, after the reset (mean and range over
                          seeds) and at the best single threshold, and the
                          share of draws with a constant decision.
severity_ranking.csv      model ordering by mean MAE under each severity
                          definition, Kendall tau against the published
                          definition, and the late-fusion minus PB-only MAE
                          difference.
severity_order_stability.csv
                          Kendall tau between the model orderings by MAE
                          under the published definition, for pairs of
                          training seeds on split configuration 1 and for
                          pairs of split configurations.
reference_comparisons.csv late fusion (and the best neural model by
                          validation MAE) against each severity reference.
xai_summary.csv           explanation metrics per method and modality on
                          the shared annotated test layers, and paired
                          differences between methods.
xai_completeness.csv      completeness gap of Integrated Gradients per
                          explained model: number of layers, mean, median,
                          share of the layers with a gap above 0.25, and
                          maximum.
control_summary.csv       control stages of scripts/08_repeated_runs.py
                          (paired, sevsel, lojosplit): mean metrics of the
                          control runs per model (and held-out job), with
                          their range and the mean of the original runs of
                          the same models on the same test layers.
control_comparisons.csv   per split configuration: each fusion model minus
                          the PB-only ResNet-18 model trained on the paired
                          layers only; with the epoch selected on the
                          validation severity MAE, each model minus the
                          ridge reference on PB features and each fusion
                          model minus the PB-only ResNet-18 model.
threshold_reset_lojosplit_summary.csv
                          as threshold_reset_summary.csv, for the runs of
                          the lojosplit control (from
                          results/cross_job/threshold_reset_lojosplit.csv).

Test metrics: every summary uses the metrics recomputed at full precision
from the per-layer prediction file of each run; the run records hold them
rounded to four decimals. Validation metrics come from the run records.

Intervals: paired bootstrap over contiguous chunks of CHUNK test layers
inside each 80-layer test block (B replicates, percentile 95% intervals).
In every replicate the difference is computed for each training seed on
the same resampled layers and then averaged over seeds. Intervals are not
adjusted for multiple comparisons.
"""

from __future__ import annotations

import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import kendalltau, rankdata, spearmanr
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.splits import lojo_membership  # noqa: E402
from src.training.metrics import exact_records  # noqa: E402

PROCESSED = REPO / "data" / "processed"
RESULTS = REPO / "results"
REPEATED = RESULTS / "repeated"
OUT = RESULTS / "summary"
CHUNK = 10
UNITS = (10, 20, 40, None)  # resampled units of the sensitivity analysis; None is a whole block
B = 2000
BOOT_SEED = 20261202
METRICS = ("balanced_accuracy", "roc_auc", "sev_mae")
SINGLE = ("pb_resnet18", "ot_resnet18", "pb_effb0", "ot_effb0")
FUSION = ("fusion_early", "fusion_late", "fusion_xattn")
LOWER_IS_BETTER = {"sev_mae", "sev_rmse"}


# ---------------------------------------------------------------- helpers
_RUNS: dict[str, pd.DataFrame] = {}


def read_runs(stage: str) -> pd.DataFrame:
    """Run records of a stage of scripts/08_repeated_runs.py with full-precision test metrics."""
    if stage not in _RUNS:
        r = pd.read_csv(REPEATED / f"{stage}_runs.csv")
        _RUNS[stage] = exact_records(r, [REPEATED / "predictions" / f"{x}.csv" for x in r["run"]])
    return _RUNS[stage].copy()


def auc_rank(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC from average ranks (equal to sklearn's roc_auc_score)."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def ba_half(y: np.ndarray, p: np.ndarray) -> float:
    pred = p >= 0.5
    pos = y == 1
    if pos.all() or (~pos).all():
        return np.nan
    return float(0.5 * (pred[pos].mean() + (~pred[~pos]).mean()))


def metric(name, y, p, s_true, s_pred):
    if name == "balanced_accuracy":
        return ba_half(y, p)
    if name == "roc_auc":
        return auc_rank(y, p)
    return float(np.mean(np.abs(s_pred - s_true)))


def chunk_ids(block_ids: np.ndarray, unit: int | None = CHUNK) -> np.ndarray:
    """Resampling unit of every layer: chunks of `unit` layers inside a block, or the block."""
    if unit is None:
        return np.array([f"{b}:0" for b in block_ids])
    s = pd.Series(block_ids)
    pos = s.groupby(s).cumcount().to_numpy()
    return np.array([f"{b}:{q // unit}" for b, q in zip(block_ids, pos)])


def replicate_indices(chunks: np.ndarray, rng) -> list[np.ndarray]:
    labels = np.unique(chunks)
    members = {u: np.flatnonzero(chunks == u) for u in labels}
    out = []
    for _ in range(B):
        pick = rng.choice(labels, size=len(labels), replace=True)
        out.append(np.concatenate([members[u] for u in pick]))
    return out


class Bundle:
    """Predictions of several runs on one shared test set."""

    def __init__(self, files: dict, block_lookup: pd.DataFrame):
        first = None
        self.p, self.s = {}, {}
        for key, f in files.items():
            d = pd.read_csv(f)
            if first is None:
                first = d
                self.y = d["y_true"].to_numpy().astype(int) if "y_true" in d else None
                self.s_true = d["sev_true"].to_numpy()
                keys = d[["job", "counter"]].merge(block_lookup, on=["job", "counter"],
                                                   how="left")
                assert keys["block_id"].notna().all()
                self.block_ids = keys["block_id"].to_numpy()
                self.chunks = chunk_ids(self.block_ids)
            else:
                assert (d["job"].values == first["job"].values).all()
                assert (d["counter"].values == first["counter"].values).all()
                assert np.allclose(d["sev_true"].to_numpy(), self.s_true, atol=1e-3)
            self.p[key] = d["prob"].to_numpy() if "prob" in d else None
            self.s[key] = d["sev_pred"].to_numpy()
        self.n = len(first)

    def point(self, key, name):
        return metric(name, self.y, self.p[key], self.s_true, self.s[key])

    def boot(self, key, name, reps):
        return np.array([metric(name, self.y[i] if self.y is not None else None,
                                None if self.p[key] is None else self.p[key][i],
                                self.s_true[i], self.s[key][i]) for i in reps])


def paired(bundle, reps, keys_a, keys_b, name, cache):
    """Seed-averaged paired difference; keys_a/keys_b are aligned run keys."""
    def boot(k):
        if (k, name) not in cache:
            cache[(k, name)] = bundle.boot(k, name, reps)
        return cache[(k, name)]
    pts = [bundle.point(a, name) - bundle.point(b, name) for a, b in zip(keys_a, keys_b)]
    d = np.mean([boot(a) - boot(b) for a, b in zip(keys_a, keys_b)], axis=0)
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return float(np.mean(pts)), float(lo), float(hi), pts


# ------------------------------------------------------------------- main
def main_benchmark(cfg, configs):
    runs = read_runs("main")
    seeds = cfg["repeated"]["training_seeds"]
    cols = ["balanced_accuracy", "f1", "roc_auc", "pr_auc", "sev_mae", "sev_rmse",
            "sev_spearman"]
    rows = []
    for m, g in runs.groupby("model", sort=False):
        row = {"model": m, "runs": len(g)}
        per_cfg = g.groupby("configuration")[cols].mean()
        seed_sd = g.groupby("configuration")[cols].std(ddof=1).mean()
        cfg_sd = per_cfg.std(ddof=1)
        for c in cols:
            row[c] = round(g[c].mean(), 6)
            row[f"{c}_seed_sd"] = round(seed_sd[c], 6)
            row[f"{c}_cfg_sd"] = round(cfg_sd[c], 6)
            row[f"{c}_cfg_min"] = round(per_cfg[c].min(), 6)
            row[f"{c}_cfg_max"] = round(per_cfg[c].max(), 6)
        for c in ("val_balanced_accuracy", "val_roc_auc", "val_sev_mae"):
            row[c] = round(g[c].mean(), 6)
        rows.append(row)
    summary = pd.DataFrame(rows)

    best_single = {}
    vs = summary.set_index("model").loc[list(SINGLE)]
    best_single["balanced_accuracy"] = vs["val_balanced_accuracy"].idxmax()
    best_single["roc_auc"] = vs["val_roc_auc"].idxmax()
    best_single["sev_mae"] = vs["val_sev_mae"].idxmin()

    comp = []
    for c in range(1, cfg["repeated"]["n_configurations"] + 1):
        files = {(m, s): REPEATED / "predictions" / f"main_c{c}_s{s}_{m}.csv"
                 for m in cfg["models"]["main"] for s in seeds}
        lookup = configs[["job", "counter", f"block_id_c{c}"]].rename(
            columns={f"block_id_c{c}": "block_id"})
        bundle = Bundle(files, lookup)
        # agreement of the rank-based AUC with sklearn on the full test set
        k0 = ("pb_resnet18", seeds[0])
        assert abs(bundle.point(k0, "roc_auc") - roc_auc_score(bundle.y, bundle.p[k0])) < 1e-9
        reps = replicate_indices(bundle.chunks, np.random.default_rng([BOOT_SEED, c]))
        cache = {}
        for name in METRICS:
            for fm in FUSION:
                for tag, ref in (("pb_resnet18", "pb_resnet18"),
                                 ("best_single_sensor", best_single[name])):
                    d, lo, hi, pts = paired(bundle, reps, [(fm, s) for s in seeds],
                                            [(ref, s) for s in seeds], name, cache)
                    comp.append({"configuration": c, "metric": name, "model_a": fm,
                                 "model_b": ref, "comparison": tag,
                                 "diff": round(d, 6), "ci_low": round(lo, 6),
                                 "ci_high": round(hi, 6),
                                 **{f"diff_s{s}": round(v, 6) for s, v in zip(seeds, pts)},
                                 "n_test": bundle.n,
                                 "n_chunks": len(np.unique(bundle.chunks))})
        print(f"[main] configuration {c} intervals done", flush=True)
    return summary, pd.DataFrame(comp), best_single


def lojo_run_metrics(run: str) -> dict:
    """Metrics of one leave-one-job-out run from its per-layer predictions.

    The two rank correlations among the annotated layers show whether the
    severity output orders the layers that carry an annotation, which the
    correlation over all layers cannot show because every clean layer has an
    index of 0.
    """
    d = pd.read_csv(REPEATED / "predictions" / f"{run}.csv")
    y = d["y_true"].to_numpy().astype(int)
    p = d["prob"].to_numpy()
    s_true = d["sev_true"].to_numpy()
    s_pred = d["sev_pred"].to_numpy()
    annotated = y == 1
    return {"balanced_accuracy": ba_half(y, p),
            "roc_auc": auc_rank(y, p),
            "sev_mae": float(np.mean(np.abs(s_pred - s_true))),
            "sev_spearman": float(spearmanr(s_true, s_pred).statistic),
            "sev_spearman_annotated": float(
                spearmanr(s_true[annotated], s_pred[annotated]).statistic),
            "score_spearman_annotated": float(
                spearmanr(s_true[annotated], p[annotated]).statistic)}


def lojo(cfg):
    runs = pd.read_csv(REPEATED / "lojo_runs.csv")
    exact = pd.DataFrame([lojo_run_metrics(r) for r in runs["run"]], index=runs.index)
    # the run record holds the same metrics rounded to four decimals
    for c in ("balanced_accuracy", "roc_auc", "sev_mae", "sev_spearman"):
        assert np.allclose(exact[c], runs[c], atol=1e-4), c
    keys = runs[["test_job", "model"]].join(exact)
    rows = []
    for (j, m), g in keys.groupby(["test_job", "model"]):
        row = {"test_job": j, "model": m, "seeds": len(g)}
        for c in exact.columns:
            row[c] = round(g[c].mean(), 6)
            row[f"{c}_min"] = round(g[c].min(), 6)
            row[f"{c}_max"] = round(g[c].max(), 6)
        rows.append(row)
    out = pd.DataFrame(rows)
    return out, reset_summary(RESULTS / "cross_job" / "threshold_reset.csv")


def reset_summary(path: Path) -> pd.DataFrame | None:
    """Means over the training seeds of a threshold-reset file of scripts/10_cross_job_analysis.py."""
    if not path.exists():
        return None
    r = pd.read_csv(path)
    return (r.groupby(["n_labeled", "test_job", "model"])
            .agg(fixed_ba=("fixed_ba_mean", "mean"),
                 reset_ba=("reset_ba_mean", "mean"),
                 reset_ba_seed_min=("reset_ba_mean", "min"),
                 reset_ba_seed_max=("reset_ba_mean", "max"),
                 best_ba=("best_ba_mean", "mean"),
                 constant_share=("constant_share", "mean"),
                 roc_auc=("roc_auc", "mean"))
            .round(6).reset_index())


def interval_sensitivity(cfg, configs) -> pd.DataFrame:
    """Counts of intervals that exclude zero for several resampled units.

    Repeats the paired bootstrap of main_benchmark() and of references() with
    chunks of 10, 20 and 40 layers and with whole test blocks as the resampled
    unit. Runs of layers with the same label are longer than 10 layers, so
    larger units show how far the counts depend on the unit. The rows for
    chunks of 10 layers reproduce the intervals of main_comparisons.csv and
    reference_comparisons.csv.
    """
    seeds = cfg["repeated"]["training_seeds"]
    families = [("fusion_minus_pb_only", m, "pb_resnet18", name)
                for name in METRICS for m in FUSION]
    families += [("neural_minus_ridge_pb", m, "ridge_pb", "sev_mae")
                 for m in ("pb_resnet18", "fusion_late")]
    records = []
    for c in range(1, cfg["repeated"]["n_configurations"] + 1):
        lookup = configs[["job", "counter", f"block_id_c{c}"]].rename(
            columns={f"block_id_c{c}": "block_id"})
        files = {(m, s): REPEATED / "predictions" / f"main_c{c}_s{s}_{m}.csv"
                 for m in ("pb_resnet18",) + FUSION for s in seeds}
        files[("ridge_pb", None)] = RESULTS / "references" / "predictions" / f"c{c}_ridge_pb.csv"
        bundle = Bundle(files, lookup)
        for unit in UNITS:
            chunks = chunk_ids(bundle.block_ids, unit)
            for family, stream in (("fusion_minus_pb_only", c),
                                   ("neural_minus_ridge_pb", 200 + c)):
                reps = replicate_indices(chunks, np.random.default_rng([BOOT_SEED, stream]))
                cache = {}
                for fam, a, b, name in families:
                    if fam != family:
                        continue
                    kb = [(b, None)] * len(seeds) if b == "ridge_pb" else [(b, s) for s in seeds]
                    d, lo, hi, _ = paired(bundle, reps, [(a, s) for s in seeds], kb, name, cache)
                    records.append({"unit": "block" if unit is None else str(unit),
                                    "comparison": fam, "metric": name, "configuration": c,
                                    "model_a": a, "model_b": b, "diff": d, "lo": lo, "hi": hi,
                                    "units": len(np.unique(chunks))})
        print(f"[sensitivity] configuration {c} done", flush=True)
    rec = pd.DataFrame(records)
    rows = []
    for (unit, fam, name), g in rec.groupby(["unit", "comparison", "metric"], sort=False):
        excl = (g["lo"] > 0) | (g["hi"] < 0)
        rows.append({"unit": unit, "comparison": fam, "metric": name,
                     "comparisons": len(g),
                     "units_min": int(g["units"].min()), "units_max": int(g["units"].max()),
                     "a_lower": int((g["diff"] < 0).sum()),
                     "a_lower_excludes_zero": int(((g["diff"] < 0) & excl).sum()),
                     "a_higher": int((g["diff"] > 0).sum()),
                     "a_higher_excludes_zero": int(((g["diff"] > 0) & excl).sum()),
                     "mean_interval_width": round(float((g["hi"] - g["lo"]).mean()), 6)})
    return pd.DataFrame(rows)


def position_reference(index: pd.DataFrame, configs: pd.DataFrame):
    """Label structure along the build and a reference that uses no image.

    The reference gives every paired test layer the label of the nearest
    training layer of the same job (the lower layer when two are equally
    near). Its balanced accuracy shows how much of the layer label can be
    predicted from the position of a layer alone. The second table gives, for
    the paired layers of each job, the ROC-AUC of the layer number as a score
    for the label and the number of runs of consecutive layers with one label.
    """
    assert (index["job"].values == configs["job"].values).all()
    assert (index["counter"].values == configs["counter"].values).all()
    label = index["label_any"].to_numpy().astype(int)
    counter = index["counter"].to_numpy()
    paired_layer = index["paired"].astype(bool).to_numpy()
    n_configs = sum(c.startswith("split_c") for c in configs.columns)
    rows = []
    tested = np.zeros(len(index), dtype=bool)
    for c in range(1, n_configs + 1):
        split = configs[f"split_c{c}"].to_numpy()
        block = configs[f"block_id_c{c}"].to_numpy()
        truth, pred, gaps = [], [], []
        n_blocks, n_def, n_shared = 0, 0, 0
        for job in sorted(index["job"].unique()):
            in_job = (index["job"] == job).to_numpy()
            train = in_job & (split == "train")
            test = in_job & (split == "test") & paired_layer
            order = np.argsort(counter[train], kind="stable")
            tc, tl = counter[train][order], label[train][order]
            pos = np.searchsorted(tc, counter[test])
            lower = np.clip(pos - 1, 0, len(tc) - 1)
            upper = np.clip(pos, 0, len(tc) - 1)
            use_upper = np.abs(tc[upper] - counter[test]) < np.abs(tc[lower] - counter[test])
            pred.append(np.where(use_upper, tl[upper], tl[lower]))
            truth.append(label[test])
            gaps.append(np.minimum(np.abs(tc[upper] - counter[test]),
                                   np.abs(tc[lower] - counter[test])))
            n_blocks += len(np.unique(block[test]))
            # a run is a maximal sequence of annotated layers, in counter order among the
            # layers of the job with an image; the buffer separates neighboring layers but
            # not a run that continues from a training block into a test block
            jj = np.flatnonzero(in_job)
            jj = jj[np.argsort(counter[jj], kind="stable")]
            lab = label[jj]
            run = np.cumsum(np.r_[1, (lab[1:] != lab[:-1]).astype(int)])
            for r in np.unique(run[lab == 1]):
                members = jj[run == r]
                t = members[(split[members] == "test") & paired_layer[members]]
                n_def += len(t)
                if (split[members] == "train").any():
                    n_shared += len(t)
        tested |= (split == "test") & paired_layer
        y, p = np.concatenate(truth), np.concatenate(pred).astype(float)
        gap = np.concatenate(gaps)
        rows.append({"configuration": c, "n_test": len(y),
                     "balanced_accuracy": round(ba_half(y, p), 6),
                     "accuracy": round(float((y == (p >= 0.5)).mean()), 6),
                     "test_blocks": n_blocks, "n_test_defective": n_def,
                     "share_defective_in_run_with_training": round(n_shared / n_def, 6),
                     "median_layers_to_training": float(np.median(gap)),
                     "distinct_test_layers_so_far": int(tested.sum())})
    jobs = []
    for k, job in enumerate(sorted(index["job"].unique()), start=1):
        g = index[(index["job"] == job) & paired_layer].sort_values("counter")
        y = g["label_any"].to_numpy().astype(int)
        jobs.append({"job": f"job{k}", "n_paired": len(g), "positives": int(y.sum()),
                     "roc_auc_layer_number": round(
                         auc_rank(y, g["counter"].to_numpy().astype(float)), 6),
                     "label_runs": int(1 + (np.diff(y) != 0).sum())})
    return pd.DataFrame(rows), pd.DataFrame(jobs)


def lojo_severity_reference(index: pd.DataFrame) -> pd.DataFrame:
    """Constant severity reference for every leave-one-job-out fold.

    The prediction is the mean severity index of the training layers of the
    fold, as in the constant reference of scripts/09_severity_references.py.
    It is scored on the paired layers of the held-out job, on which the
    neural models are scored. The mean index of these layers shows how far
    the level of the index differs between the held-out and the training jobs.
    """
    sev = pd.read_csv(PROCESSED / "severity_labels.csv")
    assert (index["job"].values == sev["job"].values).all()
    assert (index["counter"].values == sev["counter"].values).all()
    s = sev["severity"].to_numpy()
    paired = index["paired"].astype(bool).to_numpy()
    rows = []
    for k, job in enumerate(sorted(index["job"].unique()), start=1):
        member = lojo_membership(index, job).to_numpy()
        train = member == "train"
        test = (member == "test") & paired
        mean_train = s[train].mean()
        rows.append({"test_job": f"job{k}", "n_train": int(train.sum()),
                     "n_test": int(test.sum()),
                     "train_mean_severity": round(float(mean_train), 4),
                     "test_mean_severity": round(float(s[test].mean()), 4),
                     "constant_sev_mae": round(float(np.abs(s[test] - mean_train).mean()), 4)})
    return pd.DataFrame(rows)


def severity_sensitivity(cfg, configs):
    seeds = cfg["repeated"]["training_seeds"]
    models = cfg["models"]["main"]
    main_runs = read_runs("main")
    sev_runs = read_runs("severity")
    base = (main_runs[main_runs["configuration"] == 1]
            .groupby("model")["sev_mae"].mean().loc[models])
    lookup = configs[["job", "counter", "block_id_c1"]].rename(
        columns={"block_id_c1": "block_id"})
    rows = []
    defs = ["published"] + list(cfg["severity_variants"])
    for name in defs:
        if name == "published":
            mae = base
            prefix = "main_c1"
        else:
            g = sev_runs[sev_runs["severity_definition"] == name]
            mae = g.groupby("model")["sev_mae"].mean().loc[models]
            prefix = f"sev_{name}"
        files = {(m, s): REPEATED / "predictions" / f"{prefix}_s{s}_{m}.csv"
                 for m in ("fusion_late", "pb_resnet18") for s in seeds}
        bundle = Bundle(files, lookup)
        # the replicates of split configuration 1 in main_benchmark(): every definition is
        # compared on the same resampled layers, and the published definition gives the
        # interval of the main benchmark
        reps = replicate_indices(bundle.chunks, np.random.default_rng([BOOT_SEED, 1]))
        d, lo, hi, _ = paired(bundle, reps, [("fusion_late", s) for s in seeds],
                              [("pb_resnet18", s) for s in seeds], "sev_mae", {})
        tau = kendalltau(base.values, mae.values).statistic
        order = list(mae.sort_values().index)
        rows.append({"definition": name, "kendall_tau_vs_published": round(tau, 6),
                     "lowest_mae_model": order[0], "order_by_mae": " < ".join(order),
                     **{f"mae_{m}": round(mae[m], 6) for m in models},
                     "late_minus_pb_mae": round(d, 6), "ci_low": round(lo, 6),
                     "ci_high": round(hi, 6)})
    return pd.DataFrame(rows)


def severity_order_stability(cfg) -> pd.DataFrame:
    """Kendall tau between model orderings by MAE under the published definition.

    Pairs of training seeds on split configuration 1 use the MAE of single
    runs. Pairs of split configurations use the MAE averaged over the seeds,
    as the comparison of the severity definitions does.
    """
    models = cfg["models"]["main"]
    runs = read_runs("main")
    by_seed =(runs[runs["configuration"] == 1]
               .pivot(index="seed", columns="model", values="sev_mae")[models])
    by_cfg = runs.groupby(["configuration", "model"])["sev_mae"].mean().unstack()[models]
    rows = []
    for kind, table in (("training_seeds_configuration_1", by_seed),
                        ("split_configurations", by_cfg)):
        for a, b in combinations(table.index, 2):
            rows.append({"pair_of": kind, "a": int(a), "b": int(b),
                         "kendall_tau": round(
                             kendalltau(table.loc[a].values, table.loc[b].values).statistic, 6),
                         "lowest_mae_model_a": table.loc[a].idxmin(),
                         "lowest_mae_model_b": table.loc[b].idxmin()})
    return pd.DataFrame(rows)


def references(cfg, configs, best_single):
    seeds = cfg["repeated"]["training_seeds"]
    ref = pd.read_csv(RESULTS / "references" / "reference_metrics.csv")
    main_runs = read_runs("main")
    val = main_runs.groupby("model")["val_sev_mae"].mean()
    best_neural = val.idxmin()
    neural = ["fusion_late"] + ([best_neural] if best_neural != "fusion_late" else [])
    rows = []
    for c in range(1, cfg["repeated"]["n_configurations"] + 1):
        lookup = configs[["job", "counter", f"block_id_c{c}"]].rename(
            columns={f"block_id_c{c}": "block_id"})
        files = {(m, s): REPEATED / "predictions" / f"main_c{c}_s{s}_{m}.csv"
                 for m in neural for s in seeds}
        names = sorted(ref[ref["configuration"] == c]["reference"].unique())
        for nm in names:
            files[(nm, None)] = RESULTS / "references" / "predictions" / f"c{c}_{nm}.csv"
        bundle = Bundle(files, lookup)
        reps = replicate_indices(bundle.chunks, np.random.default_rng([BOOT_SEED, 200 + c]))
        cache = {}
        families = sorted({re.sub(r"_s\d+$", "", n) for n in names})
        for m in neural:
            for fam in families:
                if fam == "two_stage":
                    kb = [(f"two_stage_s{s}", None) for s in seeds]
                else:
                    kb = [(fam, None)] * len(seeds)
                d, lo, hi, _ = paired(bundle, reps, [(m, s) for s in seeds], kb,
                                      "sev_mae", cache)
                rows.append({"configuration": c, "neural_model": m, "reference": fam,
                             "neural_minus_reference_mae": round(d, 6),
                             "ci_low": round(lo, 6), "ci_high": round(hi, 6),
                             "reference_mae": round(float(np.mean(
                                 [bundle.point(k, "sev_mae") for k in kb])), 6)})
        print(f"[references] configuration {c} done", flush=True)
    return pd.DataFrame(rows), best_neural


def explanations(cfg, index):
    per = pd.read_csv(RESULTS / "xai_per_image.csv")
    per["key"] = per["model"] + ":" + per["method"]
    lookup = index[["job", "counter", "block_id"]]
    rows, diffs = [], []
    for mod, g in per.groupby("modality"):
        wide = {}
        for k, h in g.groupby("key"):
            wide[k] = h.set_index(["job", "counter"])
        common = None
        for k, h in wide.items():
            common = h.index if common is None else common.intersection(h.index)
        common = common.sort_values()
        keys_df = pd.DataFrame(list(common), columns=["job", "counter"]).merge(
            lookup, on=["job", "counter"], how="left")
        chunks = chunk_ids(keys_df["block_id"].to_numpy())
        reps = replicate_indices(chunks, np.random.default_rng([BOOT_SEED, 300 + (mod == "ot")]))
        vals = {k: {m: h.loc[common, m].to_numpy(dtype=float)
                    for m in ("mass_in_boxes", "concentration", "pointing_game",
                              "iou_equal_area")}
                for k, h in wide.items()}
        for k in sorted(vals):
            for m, v in vals[k].items():
                bs = np.array([np.nanmean(v[i]) for i in reps])
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                rows.append({"modality": mod, "method": k, "metric": m, "n": len(common),
                             "mean": round(float(np.nanmean(v)), 6),
                             "ci_low": round(float(lo), 6), "ci_high": round(float(hi), 6)})
        methods = sorted(k for k in vals if not k.startswith("reference"))
        for i, a in enumerate(methods):
            for b in methods[i + 1:]:
                for m in ("mass_in_boxes", "pointing_game", "iou_equal_area"):
                    dv = vals[a][m] - vals[b][m]
                    bs = np.array([np.nanmean(dv[j]) for j in reps])
                    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                    diffs.append({"modality": mod, "method_a": a, "method_b": b,
                                  "metric": m, "n": len(common),
                                  "diff": round(float(np.nanmean(dv)), 6),
                                  "ci_low": round(float(lo), 6),
                                  "ci_high": round(float(hi), 6)})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def ig_completeness() -> pd.DataFrame:
    """Completeness gap of Integrated Gradients for each explained model.

    The gap of a layer is the relative difference between the sum of the
    attributions and the change of the logit from the baseline to the image,
    as written by scripts/04_evaluate_xai.py.
    """
    per = pd.read_csv(RESULTS / "xai_per_image.csv")
    ig = per[per["method"] == "integrated_gradients"]
    rows = []
    for (model, modality), g in ig.groupby(["model", "modality"], sort=True):
        gap = g["ig_completeness_gap"].to_numpy(dtype=float)
        if np.isnan(gap).any():
            raise SystemExit(f"xai: completeness gap missing for {model}")
        rows.append({"model": model, "modality": modality, "n": len(gap),
                     "mean": round(float(np.mean(gap)), 6),
                     "median": round(float(np.median(gap)), 6),
                     "share_above_0_25": round(float(np.mean(gap > 0.25)), 6),
                     "max": round(float(np.max(gap)), 6)})
    return pd.DataFrame(rows)


def controls(cfg, configs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Control runs against the original runs of the same models on the same test layers.

    The intervals use the replicates of main_benchmark() (fusion against the
    PB-only model) and of references() (neural model against a reference), so
    every control comparison is made on the same resampled layers as the
    original comparison it is set against.
    """
    seeds = cfg["repeated"]["training_seeds"]
    main_runs = read_runs("main")
    lojo_runs = read_runs("lojo")
    runs = {name: read_runs(name) for name in ("paired", "sevsel", "lojosplit")}
    rows = []
    for name, r in runs.items():
        lojo_like = (r["scheme"] == "lojo").to_numpy()
        for scheme, part, base, by in (("main", r[~lojo_like], main_runs, ["model"]),
                                       ("lojo", r[lojo_like], lojo_runs, ["test_job", "model"])):
            for key, g in part.groupby(by, sort=False):
                key = key if isinstance(key, tuple) else (key,)
                o = base.merge(pd.DataFrame([key], columns=by), on=by)
                if scheme == "main":
                    o = o[o["configuration"].isin(g["configuration"].unique())]
                assert len(o) == len(g), (name, key)
                row = {"control": name, "scheme": scheme, "test_job": "", **dict(zip(by, key)),
                       "runs": len(g), "n_train": round(g["n_train"].mean(), 1),
                       "n_train_original": round(o["n_train"].mean(), 1)}
                for m in METRICS:
                    row[m] = round(g[m].mean(), 6)
                    row[f"{m}_original"] = round(o[m].mean(), 6)
                    spread = g.groupby("configuration")[m].mean() if scheme == "main" else g[m]
                    row[f"{m}_min"] = round(spread.min(), 6)
                    row[f"{m}_max"] = round(spread.max(), 6)
                rows.append(row)
    summary = pd.DataFrame(rows)

    comp = []
    for c in range(1, cfg["repeated"]["n_configurations"] + 1):
        lookup = configs[["job", "counter", f"block_id_c{c}"]].rename(
            columns={f"block_id_c{c}": "block_id"})
        files = {("main", m, s): REPEATED / "predictions" / f"main_c{c}_s{s}_{m}.csv"
                 for m in FUSION for s in seeds}
        files.update({("paired", "pb_resnet18", s):
                      REPEATED / "predictions" / f"paired_c{c}_s{s}_pb_resnet18.csv" for s in seeds})
        files.update({("sevsel", m, s): REPEATED / "predictions" / f"sevsel_c{c}_s{s}_{m}.csv"
                      for m in cfg["models"]["main"] for s in seeds})
        files[("reference", "ridge_pb", None)] = (RESULTS / "references" / "predictions"
                                                  / f"c{c}_ridge_pb.csv")
        bundle = Bundle(files, lookup)
        reps = replicate_indices(bundle.chunks, np.random.default_rng([BOOT_SEED, c]))
        reps_ref = replicate_indices(bundle.chunks, np.random.default_rng([BOOT_SEED, 200 + c]))
        cache, cache_ref = {}, {}

        def record(control, name, a, b, ka, kb, rp, ch):
            d, lo, hi, pts = paired(bundle, rp, ka, kb, name, ch)
            comp.append({"control": control, "configuration": c, "metric": name,
                         "model_a": a, "model_b": b, "diff": round(d, 6),
                         "ci_low": round(lo, 6), "ci_high": round(hi, 6),
                         **{f"diff_s{s}": round(v, 6) for s, v in zip(seeds, pts)},
                         "n_test": bundle.n})

        for name in METRICS:
            for fm in FUSION:
                record("paired", name, fm, "pb_resnet18",
                       [("main", fm, s) for s in seeds],
                       [("paired", "pb_resnet18", s) for s in seeds], reps, cache)
        for name in METRICS:
            for fm in FUSION:
                record("sevsel", name, fm, "pb_resnet18",
                       [("sevsel", fm, s) for s in seeds],
                       [("sevsel", "pb_resnet18", s) for s in seeds], reps, cache)
        for m in cfg["models"]["main"]:
            record("sevsel", "sev_mae", m, "ridge_pb", [("sevsel", m, s) for s in seeds],
                   [("reference", "ridge_pb", None)] * len(seeds), reps_ref, cache_ref)
        print(f"[controls] configuration {c} done", flush=True)
    return summary, pd.DataFrame(comp)


def main() -> int:
    cfg = yaml.safe_load(open(REPO / "config.yaml"))
    configs = pd.read_csv(PROCESSED / "split_configurations.csv")
    index = pd.read_csv(PROCESSED / "index.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    stages = sys.argv[1:] or ["main", "sensitivity", "position", "lojo", "severity",
                              "references", "xai", "controls"]

    best_single = None
    if "main" in stages or "references" in stages:
        summary, comp, best_single = main_benchmark(cfg, configs)
        summary.to_csv(OUT / "main_summary.csv", index=False, lineterminator="\n")
        comp.to_csv(OUT / "main_comparisons.csv", index=False, lineterminator="\n")
        print("===== MAIN BENCHMARK, MEAN OVER RUNS =====")
        print(summary[["model", "runs", "balanced_accuracy", "roc_auc", "sev_mae",
                       "sev_spearman"]].to_string(index=False))
        print("best single-sensor model by validation:", best_single)
    if "sensitivity" in stages:
        sens = interval_sensitivity(cfg, configs)
        sens.to_csv(OUT / "interval_sensitivity.csv", index=False, lineterminator="\n")
        print("===== INTERVALS FOR SEVERAL RESAMPLED UNITS =====")
        print(sens.to_string(index=False))
    if "position" in stages:
        pos, jobs = position_reference(index, configs)
        pos.to_csv(OUT / "position_reference.csv", index=False, lineterminator="\n")
        jobs.to_csv(OUT / "layer_position.csv", index=False, lineterminator="\n")
        print("===== LABEL OF THE NEAREST TRAINING LAYER =====")
        print(pos.to_string(index=False))
        print(jobs.to_string(index=False))
    if "lojo" in stages:
        lj, rc = lojo(cfg)
        lj.to_csv(OUT / "lojo_summary.csv", index=False, lineterminator="\n")
        print("===== LEAVE-ONE-JOB-OUT =====")
        print(lj[["test_job", "model", "balanced_accuracy", "roc_auc", "roc_auc_min",
                  "roc_auc_max", "sev_mae"]].to_string(index=False))
        if rc is not None:
            rc.to_csv(OUT / "threshold_reset_summary.csv", index=False, lineterminator="\n")
        ref = lojo_severity_reference(index)
        ref.to_csv(OUT / "lojo_severity_reference.csv", index=False, lineterminator="\n")
        print(ref.to_string(index=False))
    if "severity" in stages:
        sv = severity_sensitivity(cfg, configs)
        sv.to_csv(OUT / "severity_ranking.csv", index=False, lineterminator="\n")
        print("===== SEVERITY DEFINITIONS =====")
        print(sv[["definition", "kendall_tau_vs_published", "lowest_mae_model",
                  "late_minus_pb_mae", "ci_low", "ci_high"]].to_string(index=False))
        st = severity_order_stability(cfg)
        st.to_csv(OUT / "severity_order_stability.csv", index=False, lineterminator="\n")
        print(st.groupby("pair_of")["kendall_tau"].agg(["min", "median", "max"]).round(3))
    if "references" in stages:
        rf, best_neural = references(cfg, configs, best_single)
        rf.to_csv(OUT / "reference_comparisons.csv", index=False, lineterminator="\n")
        print("===== SEVERITY REFERENCES =====")
        print("best neural model by validation MAE:", best_neural)
        print(rf.groupby(["neural_model", "reference"])[
            ["neural_minus_reference_mae", "reference_mae"]].mean().round(3).to_string())
    if "xai" in stages:
        xs, xd = explanations(cfg, index)
        xs.to_csv(OUT / "xai_summary.csv", index=False, lineterminator="\n")
        xd.to_csv(OUT / "xai_differences.csv", index=False, lineterminator="\n")
        xc = ig_completeness()
        xc.to_csv(OUT / "xai_completeness.csv", index=False, lineterminator="\n")
        print("===== INTEGRATED GRADIENTS COMPLETENESS =====")
        print(xc.to_string(index=False))
        print("===== EXPLANATIONS ON SHARED LAYERS =====")
        print(xs[xs["metric"] == "mass_in_boxes"].to_string(index=False))
    if "controls" in stages:
        cs, cc = controls(cfg, configs)
        cs.to_csv(OUT / "control_summary.csv", index=False, lineterminator="\n")
        cc.to_csv(OUT / "control_comparisons.csv", index=False, lineterminator="\n")
        rcl = reset_summary(RESULTS / "cross_job" / "threshold_reset_lojosplit.csv")
        if rcl is None:
            raise SystemExit("controls: results/cross_job/threshold_reset_lojosplit.csv is missing; "
                             "run scripts/10_cross_job_analysis.py --control lojosplit first")
        rcl.to_csv(OUT / "threshold_reset_lojosplit_summary.csv", index=False, lineterminator="\n")
        print("===== CONTROL RUNS AGAINST THE ORIGINAL RUNS =====")
        print(cs[["control", "test_job", "model", "runs", "n_train", "n_train_original",
                  "balanced_accuracy", "balanced_accuracy_original", "roc_auc",
                  "roc_auc_original", "sev_mae", "sev_mae_original"]].to_string(index=False))
    print("wrote results/summary/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
