#!/usr/bin/env python3
"""Repeated training runs over split configurations, training seeds and
alternative severity definitions.

Stages (``--stage splits|main|lojo|severity|paired|sevsel|lojosplit``):

splits    Rank the seeded block-split candidates with the balance score of
          ``src/data/splits.py`` and keep the ``n_configurations`` best as
          split configurations; configuration 1 is the primary split.
          Writes data/processed/split_configurations.csv (per-layer
          assignment) and results/repeated/split_configurations.csv
          (trial seed, score, size and positive rate of every split).
main      Train the seven main models on every split configuration with
          every training seed.
lojo      Leave-one-job-out folds on the primary split with every training
          seed.
severity  Train the seven main models on the primary split with every
          training seed under each alternative severity definition listed
          in ``severity_variants`` of config.yaml.
paired    Control for the training layers: the single-sensor models of the
          main and lojo stages trained and validated on the paired layers
          only, the layers available to the fusion models (every split
          configuration and training seed, and every lojo fold).
sevsel    Control for the selection of the stopping epoch: the seven main
          models on every split configuration and training seed, with the
          epoch selected on the validation severity MAE instead of the
          validation balanced accuracy; all other settings as in main.
lojosplit Control for the leave-one-job-out folds: in each fold, the
          selection rule of the splits stage is applied to the two training
          jobs alone, so the labels of the held-out job play no part in
          choosing the validation blocks; the five lojo models with every
          training seed.

The training seed sets model initialization, dropout masks and the order of
training batches; the split configuration sets which layer blocks form the
training, validation and test sets. Every run writes its per-layer test
predictions to results/repeated/predictions/ and appends test metrics and
validation metrics (at the selected epoch) to results/repeated/<stage>_runs.csv.
Finished runs are skipped when a stage is started again, so interrupted
stages resume. Every stage writes a separate file, so stages
can run as parallel processes.

Configuration 1 with the primary seed (``seed`` in config.yaml) repeats the
primary main and leave-one-job-out runs of scripts/03_train_models.py with
the same data, split, seed and thread count, so the two sets of
predictions must be identical; scripts/99_validate_artifacts.py checks this.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.splits import SPLITS, lojo_membership, rank_block_split_candidates  # noqa: E402
from src.models.fusion import count_trainable  # noqa: E402
from src.severity import compute_severity  # noqa: E402
from src.training.train import evaluate, train_model  # noqa: E402
from src.training.utils import save_predictions, set_seed  # noqa: E402

PROCESSED = REPO / "data" / "processed"
CACHE = PROCESSED / "cache"
OUT = REPO / "results" / "repeated"
CONFIG_FILE = PROCESSED / "split_configurations.csv"


def load_training_module():
    """Model and dataset builders shared with scripts/03_train_models.py."""
    spec = importlib.util.spec_from_file_location(
        "train_models", REPO / "scripts" / "03_train_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_index() -> pd.DataFrame:
    index = pd.read_csv(PROCESSED / "index.csv")
    for c in ("pb_file", "ot_file"):
        index[c] = index[c].fillna("")
    for c in ("paired", "pb_defect", "ot_defect", "has_pb", "has_ot"):
        index[c] = index[c].astype(bool)
    return index


def load_caches(cfg) -> dict:
    caches = {}
    for bb in cfg["features"]["backbones"]:
        for mod in ("pb", "ot"):
            caches[f"{bb}_{mod}_pooled"] = np.load(
                CACHE / f"{bb}_{mod}_pooled.npy", mmap_mode="r")
    sbb = cfg["features"]["spatial_backbone"]
    for mod in ("pb", "ot"):
        caches[f"{sbb}_{mod}_spatial"] = np.load(
            CACHE / f"{sbb}_{mod}_spatial.npy", mmap_mode="r")
    return caches


def variant_config(cfg: dict, spec: dict) -> dict:
    """Severity configuration of one alternative definition.

    ``weights`` replaces the term weights (renormalized to sum to one);
    ``cap_factor`` multiplies both area caps.
    """
    out = copy.deepcopy(cfg)
    sev = out["severity"]
    if "weights" in spec:
        total = float(sum(spec["weights"].values()))
        sev["weights"] = {k: float(v) / total for k, v in spec["weights"].items()}
    if "cap_factor" in spec:
        sev["caps"] = {k: v * float(spec["cap_factor"]) for k, v in sev["caps"].items()}
    return out


# ----------------------------------------------------------------- splits
def stage_splits(cfg) -> None:
    index = load_index()
    sc = cfg["splits"]
    k = cfg["repeated"]["n_configurations"]
    base = index.drop(columns=["block_id", "split"])
    ordered, cands = rank_block_split_candidates(
        base, block_size=sc["block_size"], fractions=tuple(sc["fractions"]),
        buffer=sc["buffer_layers"], seed=sc["seed"], label_col="label_any",
        n_trials=500, top_k=k)
    assert (ordered["job"].values == index["job"].values).all()
    assert (ordered["counter"].values == index["counter"].values).all()
    assert (cands[0]["split"] == index["split"].to_numpy()).all(), \
        "configuration 1 must equal the primary split in index.csv"

    per_layer = index[["job", "counter"]].copy()
    summary = []
    for c in cands:
        r = c["rank"]
        per_layer[f"block_id_c{r}"] = c["block_id"]
        per_layer[f"split_c{r}"] = c["split"]
        row = {"configuration": r, "trial_seed": c["trial_seed"],
               "score": round(c["score"], 6)}
        for s in SPLITS:
            m = (c["split"] == s) & index["paired"].to_numpy()
            row[f"n_{s}_paired"] = int(m.sum())
            row[f"pos_rate_{s}_paired"] = round(float(index.loc[m, "label_any"].mean()), 4)
            row[f"blocks_{s}"] = int(pd.Series(c["block_id"][c["split"] == s]).nunique())
        row["n_buffer"] = int((c["split"] == "buffer").sum())
        summary.append(row)
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    per_layer.to_csv(CONFIG_FILE, index=False, lineterminator="\n")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(OUT / "split_configurations.csv", index=False, lineterminator="\n")
    print("===== SPLIT CONFIGURATIONS =====")
    print(pd.DataFrame(summary).to_string(index=False))
    print("wrote", CONFIG_FILE.relative_to(REPO), "and",
          (OUT / "split_configurations.csv").relative_to(REPO))


# ------------------------------------------------------------------- runs
class Runner:
    """Trains one run at a time and appends its metrics to a stage file."""

    def __init__(self, cfg, stage: str):
        self.cfg = cfg
        self.tm = load_training_module()
        self.index = load_index()
        self.caches = load_caches(cfg)
        jobs = sorted(self.index["job"].unique())
        self.jobs = jobs
        self.job_short = {j: f"job{i+1}" for i, j in enumerate(jobs)}
        (OUT / "predictions").mkdir(parents=True, exist_ok=True)
        self.path = OUT / f"{stage}_runs.csv"
        if self.path.exists():
            self.rows = pd.read_csv(self.path).to_dict("records")
        else:
            self.rows = []
        self.done = {r["run"] for r in self.rows}
        if self.done:
            print(f"[resume] {len(self.done)} runs already in {self.path.name}",
                  flush=True)

    def run(self, run_name, model_name, membership, sev01, seed, meta,
            paired_only: bool = False, monitor: str = "balanced_accuracy") -> None:
        if run_name in self.done:
            return
        cfg, index = self.cfg, self.index
        t0 = time.time()
        set_seed(seed)
        model = self.tm.build_model(model_name, cfg)
        ds = self.tm.make_datasets(model_name, index, sev01, membership, self.caches,
                                   paired_only=paired_only)
        info = train_model(model, ds["train"], ds["val"], cfg, run_name, OUT, seed,
                           monitor=monitor)
        bs = cfg["training"]["batch_size"]
        dev = torch.device("cpu")
        m, prob, sev_pred, y_true, sev_true = evaluate(
            model, DataLoader(ds["test"], batch_size=bs), dev)
        vm, *_ = evaluate(model, DataLoader(ds["val"], batch_size=bs), dev)
        pos = ds["test"].positions
        save_predictions(OUT / "predictions" / f"{run_name}.csv", {
            "job": index.loc[pos, "job"].values,
            "counter": index.loc[pos, "counter"].values,
            "y_true": y_true, "prob": prob,
            "sev_true": sev_true, "sev_pred": sev_pred,
        })
        row = {
            "run": run_name, "model": model_name, **meta, "seed": seed,
            "n_train": len(ds["train"]), "n_val": len(ds["val"]),
            "n_test": len(ds["test"]),
            "trainable_params": count_trainable(model),
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()},
            **{f"val_{k}": (round(v, 4) if isinstance(v, float) else v)
               for k, v in vm.items() if k in (
                   "balanced_accuracy", "f1", "roc_auc", "pr_auc",
                   "sev_mae", "sev_rmse", "sev_spearman")},
            **info,
            "seconds": round(time.time() - t0, 1),
        }
        self.rows.append(row)
        self.done.add(run_name)
        pd.DataFrame(self.rows).to_csv(self.path, index=False, lineterminator="\n")
        print(f"[done] {run_name}: bal_acc {m['balanced_accuracy']:.3f} "
              f"auc {m['roc_auc']:.3f} sev_mae {m['sev_mae']:.2f} "
              f"({row['seconds']}s)", flush=True)


def published_sev01(index: pd.DataFrame) -> np.ndarray:
    sev = pd.read_csv(PROCESSED / "severity_labels.csv")
    assert (index["job"].values == sev["job"].values).all()
    assert (index["counter"].values == sev["counter"].values).all()
    return (sev["severity"].to_numpy() / 100.0).astype(np.float32)


def stage_main(cfg) -> None:
    runner = Runner(cfg, "main")
    configs = pd.read_csv(CONFIG_FILE)
    idx = runner.index
    assert (configs["job"].values == idx["job"].values).all()
    assert (configs["counter"].values == idx["counter"].values).all()
    sev01 = published_sev01(idx)
    for c in range(1, cfg["repeated"]["n_configurations"] + 1):
        membership = pd.Series(configs[f"split_c{c}"].values, index=idx.index)
        for seed in cfg["repeated"]["training_seeds"]:
            for model_name in cfg["models"]["main"]:
                runner.run(f"main_c{c}_s{seed}_{model_name}", model_name,
                           membership, sev01, seed,
                           {"scheme": "main", "configuration": c,
                            "test_job": "", "severity_definition": "published"})
    print(f"[main] {len(runner.rows)} runs in {runner.path.relative_to(REPO)}")


def stage_lojo(cfg) -> None:
    runner = Runner(cfg, "lojo")
    idx = runner.index
    sev01 = published_sev01(idx)
    for seed in cfg["repeated"]["training_seeds"]:
        for j in runner.jobs:
            membership = lojo_membership(idx, j)
            js = runner.job_short[j]
            for model_name in cfg["models"]["lojo"]:
                runner.run(f"lojo_{js}_s{seed}_{model_name}", model_name,
                           membership, sev01, seed,
                           {"scheme": "lojo", "configuration": 1,
                            "test_job": js, "severity_definition": "published"})
    print(f"[lojo] {len(runner.rows)} runs in {runner.path.relative_to(REPO)}")


def stage_severity(cfg) -> None:
    runner = Runner(cfg, "severity")
    idx = runner.index
    membership = idx["split"]
    published = compute_severity(idx, cfg)["severity"].to_numpy()
    assert np.allclose(published / 100.0, published_sev01(idx), atol=1e-6), \
        "severity recomputed from index.csv must match severity_labels.csv"
    defs = []
    for name, spec in cfg["severity_variants"].items():
        vcfg = variant_config(cfg, spec)
        sev = compute_severity(idx, vcfg)["severity"].to_numpy()
        defs.append((name, vcfg["severity"], (sev / 100.0).astype(np.float32)))
    with open(OUT / "severity_variants.yaml", "w", newline="\n") as f:
        yaml.safe_dump({n: s for n, s, _ in defs}, f, sort_keys=False)
    for name, _, sev01 in defs:
        for seed in cfg["repeated"]["training_seeds"]:
            for model_name in cfg["models"]["main"]:
                runner.run(f"sev_{name}_s{seed}_{model_name}", model_name,
                           membership, sev01, seed,
                           {"scheme": "severity", "configuration": 1,
                            "test_job": "", "severity_definition": name})
    print(f"[severity] {len(runner.rows)} runs in {runner.path.relative_to(REPO)}")


def stage_paired(cfg) -> None:
    runner = Runner(cfg, "paired")
    configs = pd.read_csv(CONFIG_FILE)
    idx = runner.index
    assert (configs["job"].values == idx["job"].values).all()
    assert (configs["counter"].values == idx["counter"].values).all()
    sev01 = published_sev01(idx)
    meta = {"severity_definition": "published", "training_layers": "paired"}
    single = [m for m in cfg["models"]["main"] if not m.startswith("fusion_")]
    for c in range(1, cfg["repeated"]["n_configurations"] + 1):
        membership = pd.Series(configs[f"split_c{c}"].values, index=idx.index)
        for seed in cfg["repeated"]["training_seeds"]:
            for model_name in single:
                runner.run(f"paired_c{c}_s{seed}_{model_name}", model_name,
                           membership, sev01, seed,
                           {"scheme": "main", "configuration": c, "test_job": "", **meta},
                           paired_only=True)
    single = [m for m in cfg["models"]["lojo"] if not m.startswith("fusion_")]
    for seed in cfg["repeated"]["training_seeds"]:
        for j in runner.jobs:
            membership = lojo_membership(idx, j)
            js = runner.job_short[j]
            for model_name in single:
                runner.run(f"paired_lojo_{js}_s{seed}_{model_name}", model_name,
                           membership, sev01, seed,
                           {"scheme": "lojo", "configuration": 1, "test_job": js, **meta},
                           paired_only=True)
    print(f"[paired] {len(runner.rows)} runs in {runner.path.relative_to(REPO)}")


def lojo_membership_own_split(index: pd.DataFrame, test_job: str, cfg) -> tuple[pd.Series, int]:
    """Leave-one-job-out fold whose validation blocks come from the two training jobs alone.

    The candidate assignments and the balance score of the splits stage are
    computed on the layers of the two training jobs, and the best candidate
    supplies the validation blocks. As in ``lojo_membership``, every other
    layer of these jobs is used for training and the held-out job is the
    test set. Returns the membership and the trial seed of the candidate.
    """
    sc = cfg["splits"]
    rest = index[index["job"] != test_job].drop(columns=["block_id", "split"])
    ordered, cands = rank_block_split_candidates(
        rest, block_size=sc["block_size"], fractions=tuple(sc["fractions"]),
        buffer=sc["buffer_layers"], seed=sc["seed"], label_col="label_any",
        n_trials=500, top_k=1)
    chosen = ordered[["job", "counter"]].assign(own_split=cands[0]["split"])
    own = index[["job", "counter"]].merge(chosen, on=["job", "counter"], how="left",
                                          validate="one_to_one")["own_split"].to_numpy()
    held = (index["job"] == test_job).to_numpy()
    assert pd.isna(own[held]).all() and not pd.isna(own[~held]).any()
    out = pd.Series("none", index=index.index, dtype=object)
    out[held] = "test"
    out[~held & (own == "val")] = "val"
    out[~held & (own != "val")] = "train"
    return out, int(cands[0]["trial_seed"])


def stage_lojosplit(cfg) -> None:
    runner = Runner(cfg, "lojosplit")
    idx = runner.index
    sev01 = published_sev01(idx)
    folds = {j: lojo_membership_own_split(idx, j, cfg) for j in runner.jobs}
    for j, (membership, trial_seed) in folds.items():
        print(f"[lojosplit] {runner.job_short[j]}: split candidate {trial_seed}, "
              f"{int((membership == 'val').sum())} validation layers", flush=True)
    for seed in cfg["repeated"]["training_seeds"]:
        for j in runner.jobs:
            membership, trial_seed = folds[j]
            js = runner.job_short[j]
            for model_name in cfg["models"]["lojo"]:
                runner.run(f"lojosplit_{js}_s{seed}_{model_name}", model_name,
                           membership, sev01, seed,
                           {"scheme": "lojo", "configuration": 0, "test_job": js,
                            "severity_definition": "published",
                            "split_trial_seed": trial_seed})
    print(f"[lojosplit] {len(runner.rows)} runs in {runner.path.relative_to(REPO)}")


def stage_sevsel(cfg) -> None:
    runner = Runner(cfg, "sevsel")
    configs = pd.read_csv(CONFIG_FILE)
    idx = runner.index
    assert (configs["job"].values == idx["job"].values).all()
    assert (configs["counter"].values == idx["counter"].values).all()
    sev01 = published_sev01(idx)
    # models in the order of config.yaml, each over all configurations and seeds
    for model_name in cfg["models"]["main"]:
        for c in range(1, cfg["repeated"]["n_configurations"] + 1):
            membership = pd.Series(configs[f"split_c{c}"].values, index=idx.index)
            for seed in cfg["repeated"]["training_seeds"]:
                runner.run(f"sevsel_c{c}_s{seed}_{model_name}", model_name,
                           membership, sev01, seed,
                           {"scheme": "main", "configuration": c, "test_job": "",
                            "severity_definition": "published",
                            "selection": "validation_sev_mae"},
                           monitor="sev_mae")
    print(f"[sevsel] {len(runner.rows)} runs in {runner.path.relative_to(REPO)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["splits", "main", "lojo", "severity", "paired", "sevsel",
                             "lojosplit"])
    ap.add_argument("--threads", type=int, default=0,
                    help="torch CPU threads (default: threads in config.yaml; "
                         "other values change the trained models)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / "config.yaml"))
    torch.set_num_threads(args.threads if args.threads > 0 else int(cfg["threads"]))
    {"splits": stage_splits, "main": stage_main, "lojo": stage_lojo,
     "severity": stage_severity, "paired": stage_paired,
     "sevsel": stage_sevsel, "lojosplit": stage_lojosplit}[args.stage](cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
