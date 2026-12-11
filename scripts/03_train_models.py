#!/usr/bin/env python3
"""Train and evaluate the benchmark.

Stages (``--stage features|train|all``):

1. ``features``: run every image of both modalities through the frozen
   ImageNet-pretrained encoders once and cache pooled vectors (all
   backbones) and 7x7 spatial maps (the spatial backbone) as fp16 arrays
   aligned with data/processed/index.csv row order.
2. ``train``: train all configured runs on the cached features:
   main block-split benchmark plus leave-one-job-out (LOJO) folds.
   Writes results/model_metrics.csv, per-run logs, trained weights and
   per-layer test predictions, then prints ``===== TRAINING SUMMARY =====``.

The test set of all main runs is the paired test split, so unimodal and
fusion models are scored on identical layers.
Unimodal models also use the few unpaired images of their modality in the
train and validation splits.
"""

from __future__ import annotations

import argparse
import json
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

from src.data.dataset import (  # noqa: E402
    CachedFusionDataset,
    CachedUnimodalDataset,
    ImageDataset,
)
from src.data.splits import lojo_membership  # noqa: E402
from src.models.baselines import FEATURE_DIMS, SpatialBackbone  # noqa: E402
from src.models.fusion import (  # noqa: E402
    CrossAttentionFusion,
    EarlyFusion,
    LateFusion,
    count_trainable,
)
from src.models.heads import DualHead  # noqa: E402
from src.training.train import evaluate, train_model  # noqa: E402
from src.training.utils import save_predictions, set_seed  # noqa: E402

CACHE = REPO / "data" / "processed" / "cache"
RESULTS = REPO / "results"


class UnimodalHeadModel(torch.nn.Module):
    """DualHead over a cached pooled vector."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.head = DualHead(in_dim)

    def forward(self, x):
        return self.head(x)


# ---------------------------------------------------------------- features
def extract_features(cfg) -> None:
    """Resumable: progress per (backbone, modality) pair is tracked in a
    sidecar JSON so interrupted runs continue where they stopped."""
    set_seed(cfg["seed"])
    index = pd.read_csv(REPO / "data" / "processed" / "index.csv")
    for c in ("pb_file", "ot_file"):
        index[c] = index[c].fillna("")
    n = len(index)
    spatial_bb = cfg["features"]["spatial_backbone"]
    bs = cfg["features"]["batch_size"]
    CACHE.mkdir(parents=True, exist_ok=True)

    for bb in cfg["features"]["backbones"]:
        model = None  # lazy: skip loading weights if this pair is complete
        dim = FEATURE_DIMS[bb]
        for mod in ("pb", "ot"):
            prog_path = CACHE / f"{bb}_{mod}.progress.json"
            prog = (
                json.loads(prog_path.read_text())
                if prog_path.exists() else {"done": 0, "complete": False}
            )
            if prog["complete"]:
                print(f"[features] {bb}/{mod}: already complete", flush=True)
                continue
            if model is None:
                model = SpatialBackbone(bb, pretrained=True).eval()
                for p in model.parameters():
                    p.requires_grad_(False)

            def memmap(path, shape):
                if path.exists():
                    return np.lib.format.open_memmap(path, mode="r+")
                return np.lib.format.open_memmap(
                    path, mode="w+", dtype=np.float16, shape=shape)

            pooled = memmap(CACHE / f"{bb}_{mod}_pooled.npy", (n, dim))
            spatial = (
                memmap(CACHE / f"{bb}_{mod}_spatial.npy", (n, dim, 7, 7))
                if bb == spatial_bb else None
            )
            valid_path = CACHE / f"{mod}_valid.npy"
            if valid_path.exists():
                valid = np.load(valid_path)
            else:
                valid = np.zeros(n, dtype=bool)

            ds = ImageDataset(REPO, index, mod, cfg["data"]["image_size"])
            t0 = time.time()
            k = prog["done"]
            with torch.inference_mode():
                while k < len(ds):
                    xs, rows = [], []
                    for i in range(k, min(k + bs, len(ds))):
                        x, r = ds[i]
                        xs.append(x)
                        rows.append(r)
                    fmap, pool = model(torch.stack(xs))
                    rows = np.array(rows)
                    pooled[rows] = pool.numpy().astype(np.float16)
                    valid[rows] = True
                    if spatial is not None:
                        spatial[rows] = fmap.numpy().astype(np.float16)
                    k += len(rows)
                    prog_path.write_text(json.dumps({"done": k, "complete": False}))
                    if k % 800 < bs:
                        rate = k - prog["done"]
                        print(f"  {bb}/{mod}: {k}/{len(ds)} "
                              f"({rate/(time.time()-t0):.1f} img/s)", flush=True)
            pooled.flush()
            if spatial is not None:
                spatial.flush()
            np.save(valid_path, valid)
            prog_path.write_text(json.dumps({"done": k, "complete": True}))
            print(f"[features] {bb}/{mod}: {len(ds)} images complete "
                  f"({time.time()-t0:.0f}s in this run)", flush=True)
    print("[features] all complete", flush=True)


# ------------------------------------------------------------------ train
def build_model(name: str, cfg):
    if name.endswith("resnet18"):
        return UnimodalHeadModel(FEATURE_DIMS["resnet18"])
    if name.endswith("effb0"):
        return UnimodalHeadModel(FEATURE_DIMS["efficientnet_b0"])
    if name == "fusion_early":
        return EarlyFusion(FEATURE_DIMS[cfg["features"]["spatial_backbone"]])
    if name == "fusion_late":
        return LateFusion(FEATURE_DIMS[cfg["features"]["spatial_backbone"]])
    if name == "fusion_xattn":
        x = cfg["xattn"]
        return CrossAttentionFusion(
            FEATURE_DIMS[cfg["features"]["spatial_backbone"]],
            dim=x["dim"], heads=x["heads"], blocks=x["blocks"],
            dropout=x["dropout"],
        )
    raise ValueError(name)


def make_datasets(name, index, sev01, membership, caches, paired_only=False):
    """membership: Series with train/val/test/... per index row.

    Single-sensor models train and validate on every layer that has an image
    of their modality; with ``paired_only`` they use the paired layers alone,
    as the fusion models do. Test layers are the paired layers in both cases.
    """
    y = index["label_any"].to_numpy()

    def uni(modality, backbone):
        pooled = caches[f"{backbone}_{modality}_pooled"]
        have = (index["paired"].astype(bool) if paired_only
                else index[f"{modality}_file"] != "")
        pos = {
            s: index.index[(membership == s) & have].to_numpy()
            for s in ("train", "val")
        }
        # primary test: paired layers only, for comparability across models
        pos["test"] = index.index[(membership == "test") & index["paired"]].to_numpy()
        return {
            s: CachedUnimodalDataset(pooled, p, y[p], sev01[p])
            for s, p in pos.items()
        }

    def fus(backbone):
        pb = caches[f"{backbone}_pb_spatial"]
        ot = caches[f"{backbone}_ot_spatial"]
        pos = {
            s: index.index[(membership == s) & index["paired"]].to_numpy()
            for s in ("train", "val", "test")
        }
        return {
            s: CachedFusionDataset(pb, ot, p, y[p], sev01[p])
            for s, p in pos.items()
        }

    if name.startswith("pb_"):
        return uni("pb", "resnet18" if name.endswith("resnet18") else "efficientnet_b0")
    if name.startswith("ot_"):
        return uni("ot", "resnet18" if name.endswith("resnet18") else "efficientnet_b0")
    return fus("resnet18")


def run_all(cfg) -> None:
    index = pd.read_csv(REPO / "data" / "processed" / "index.csv")
    for c in ("pb_file", "ot_file"):
        index[c] = index[c].fillna("")
    sev = pd.read_csv(REPO / "data" / "processed" / "severity_labels.csv")
    assert (index["job"].values == sev["job"].values).all() and (
        index["counter"].values == sev["counter"].values
    ).all(), "index and severity files misaligned"
    for col in ("paired",):
        index[col] = index[col].astype(bool)
    sev01 = (sev["severity"].to_numpy() / 100.0).astype(np.float32)

    caches = {}
    for bb in cfg["features"]["backbones"]:
        for mod in ("pb", "ot"):
            caches[f"{bb}_{mod}_pooled"] = np.load(
                CACHE / f"{bb}_{mod}_pooled.npy", mmap_mode="r")
    sbb = cfg["features"]["spatial_backbone"]
    for mod in ("pb", "ot"):
        caches[f"{sbb}_{mod}_spatial"] = np.load(
            CACHE / f"{sbb}_{mod}_spatial.npy", mmap_mode="r")

    jobs = sorted(index["job"].unique())
    job_short = {j: f"job{i+1}" for i, j in enumerate(jobs)}

    (RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
    partial_path = RESULTS / "model_metrics_partial.csv"
    if partial_path.exists():
        rows = pd.read_csv(partial_path).to_dict("records")
        done_runs = {r["run"] for r in rows}
        print(f"[resume] {len(done_runs)} runs already complete", flush=True)
    else:
        rows = []
        done_runs = set()

    def one_run(run_name, model_name, membership, scheme, test_job=""):
        if run_name in done_runs:
            return
        t0 = time.time()
        set_seed(cfg["seed"])
        model = build_model(model_name, cfg)
        ds = make_datasets(model_name, index, sev01, membership, caches)
        info = train_model(model, ds["train"], ds["val"], cfg, run_name,
                           RESULTS, cfg["seed"])
        test_loader = DataLoader(ds["test"], batch_size=cfg["training"]["batch_size"])
        m, prob, sev_pred, y_true, sev_true = evaluate(model, test_loader, torch.device("cpu"))
        pos = ds["test"].positions
        save_predictions(RESULTS / "predictions" / f"{run_name}.csv", {
            "job": index.loc[pos, "job"].values,
            "counter": index.loc[pos, "counter"].values,
            "y_true": y_true, "prob": prob,
            "sev_true": sev_true, "sev_pred": sev_pred,
        })
        row = {
            "run": run_name, "model": model_name, "scheme": scheme,
            "test_job": job_short.get(test_job, ""),
            "n_train": len(ds["train"]), "n_val": len(ds["val"]),
            "n_test": len(ds["test"]),
            "trainable_params": count_trainable(model),
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()},
            **info,
            "seconds": round(time.time() - t0, 1),
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(partial_path, index=False, lineterminator="\n")
        print(f"[done] {run_name}: bal_acc {m['balanced_accuracy']:.3f} "
              f"f1 {m['f1']:.3f} auc {m['roc_auc']:.3f} "
              f"sev_mae {m['sev_mae']:.2f} rho {m['sev_spearman']:.3f} "
              f"({row['seconds']}s)", flush=True)

    # main benchmark
    for model_name in cfg["models"]["main"]:
        one_run(f"main_{model_name}", model_name, index["split"], "main")

    # leave-one-job-out
    for j in jobs:
        membership = lojo_membership(index, j)
        for model_name in cfg["models"]["lojo"]:
            one_run(f"lojo_{job_short[j]}_{model_name}", model_name,
                    membership, "lojo", test_job=j)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "model_metrics.csv", index=False, lineterminator="\n")

    print("\n===== TRAINING SUMMARY =====")
    main_df = df[df["scheme"] == "main"]
    cols = ["model", "balanced_accuracy", "f1", "roc_auc", "pr_auc",
            "sev_mae", "sev_spearman"]
    print("Main benchmark (paired test split, n=%d):" % main_df["n_test"].iloc[0])
    print(main_df[cols].to_string(index=False))
    lo = df[df["scheme"] == "lojo"]
    if len(lo):
        agg = lo.groupby("model")[
            ["balanced_accuracy", "f1", "roc_auc", "sev_mae", "sev_spearman"]
        ].mean().round(4)
        print("\nLeave-one-job-out (mean over 3 folds):")
        print(agg.to_string())
    print("\nwrote results/model_metrics.csv")
    print("============================")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["features", "train", "all"], default="all")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / "config.yaml"))
    torch.set_num_threads(int(cfg["threads"]))
    if args.stage in ("features", "all"):
        extract_features(cfg)
    if args.stage in ("train", "all"):
        run_all(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
