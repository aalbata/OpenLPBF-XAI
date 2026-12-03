#!/usr/bin/env python3
"""Cross-build test on external builds (Peregrine v2023-11).

The Peregrine v2023-11 dataset of Oak Ridge National Laboratory (DOI
10.13139/ORNLNCCS/2001425) holds five laser powder bed fusion builds of 316L
stainless steel printed on a Concept Laser M2, with a visible-light image
after powder spreading for every layer and pixel masks of twelve classes
predicted by the dataset's segmentation network. This script tests whether a
powder-bed image classifier built like the PB-only ResNet-18 model ranks the
layers of a build it has not seen as well as the layers of builds it has
seen, and whether its fixed 0.5 decision threshold carries over between
builds. The files are read from a public Hugging Face copy of the dataset
(ppak10/Peregrine-Dataset-v2023-11) at a fixed commit; no image or image
feature is redistributed with this repository.

Stages (``--stage sample|download|features|train|analyze``), run in order:

sample    Download the per-layer class pixel counts, label every imaged
          layer and draw 40 positive and 40 negative layers per build, plus
          5 reserves per build and class. Writes
          results/external_builds/label_counts.csv with the imaged, positive
          and negative layers of every build for each examined label
          threshold, and results/external_builds/sample.csv with the path,
          size and SHA-256 of every layer file at the fixed commit.
download  Download the sampled layer files (about 9.6 GB) into
          data/external/peregrine/layers and check the size and SHA-256 of
          each file. Files already present and intact are kept.
features  Compare the pixel counts of the downloaded masks with the class
          counts, convert the after-powder images in the same way as the PB
          images of the main study and store frozen ResNet-18 pooled
          features. A sampled layer whose image cannot be read is replaced
          by the next reserve of its build and class.
train     Leave-one-build-out runs (test on one build; train and validate on
          the other four) and mixed-build runs (five folds stratified by
          build and class), each with every training seed.
analyze   Per-build ROC-AUC, balanced accuracy at 0.5, best-threshold
          balanced accuracy and mean predicted probability; threshold
          recalibration on n labeled layers of the held-out build;
          bootstrap intervals for the difference between the two protocols;
          build separability of the frozen features; and, per build, the
          ROC-AUC of the layer number and of the mean gray level of the
          after-powder image as scores for the label.

Layer label: positive if the summed pixel count of the classes recoater
hopping, recoater streaking, incomplete spreading, swelling and
super-elevation is more than 0.5% of the 1842 x 1842 image. The labels are
predictions of the segmentation network, so the results measure agreement
with that network.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import http.client
import importlib.util
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml
from PIL import Image
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.dataset import CachedUnimodalDataset  # noqa: E402
from src.data.preprocessing import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.models.baselines import SpatialBackbone  # noqa: E402
from src.training.train import evaluate, train_model  # noqa: E402
from src.training.utils import save_predictions, set_seed  # noqa: E402

DATA_REPO = "ppak10/Peregrine-Dataset-v2023-11"
COMMIT = "987d36da0fcb1e28fccb32077261d31bff3e64d6"
HF = "https://huggingface.co"
STATS_FILE = "info/anomaly_stats.csv"
STATS_SHA256 = "8a742f9d043d422e9c072c1f95ea4272ebf7aedb2ad9706426accd48e992acba"

CLASSES = ["powder", "printed", "recoater_hopping", "recoater_streaking",
           "incomplete_spreading", "swelling", "debris", "super_elevation",
           "spatter", "misprint", "over_melting", "under_melting"]
SPREADING = ["recoater_hopping", "recoater_streaking", "incomplete_spreading",
             "swelling", "super_elevation"]
IMAGE_SIDE = 1842
IMAGE_PX = IMAGE_SIDE * IMAGE_SIDE
LABEL_FRACTION = 0.005
# label thresholds examined before the images were downloaded (share of the image)
EXAMINED_FRACTIONS = (0.0001, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05)
IMAGE_FULL_SCALE = 255.0  # the camera images hold 8-bit gray levels stored as float32

SEED = 20261202
N_PER_CLASS = 40
N_RESERVE = 5
N_FOLDS = 5
N_VAL_PER_CLASS = 10
N_CAL = (10, 20)
N_BOOT = 2000
PROTOCOLS = ("leave_one_build_out", "mixed_builds")

DATA = REPO / "data" / "external" / "peregrine"
LAYERS = DATA / "layers"
FEATURES = DATA / "resnet18_after_powder_pooled.npy"
OUT = REPO / "results" / "external_builds"


# ------------------------------------------------------------- download
def resolve_url(path: str) -> str:
    return f"{HF}/datasets/{DATA_REPO}/resolve/{COMMIT}/{path}"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path, size: int | None, sha256: str, attempts: int = 4) -> None:
    """Download ``url`` to ``dest`` unless ``dest`` already holds the expected file."""
    if dest.exists() and (size is None or dest.stat().st_size == size) \
            and sha256_of(dest) == sha256:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
                for block in iter(lambda: r.read(1 << 20), b""):
                    f.write(block)
                    h.update(block)
            if h.hexdigest() != sha256 or (size is not None and part.stat().st_size != size):
                raise OSError("size or SHA-256 differs from the repository listing")
            part.replace(dest)
            return
        except (OSError, http.client.HTTPException) as e:
            print(f"  attempt {attempt} for {dest.name} failed: {e}", flush=True)
            time.sleep(10 * attempt)
    raise SystemExit(f"download failed: {url}")


def paths_info(paths: list[str]) -> dict:
    """Size and SHA-256 of repository files at the fixed commit."""
    info = {}
    url = f"{HF}/api/datasets/{DATA_REPO}/paths-info/{COMMIT}"
    for i in range(0, len(paths), 100):
        body = json.dumps({"paths": paths[i:i + 100], "expand": False}).encode()
        req = urllib.request.Request(url, data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            for e in json.load(r):
                if e.get("type") == "file" and e.get("lfs"):
                    info[e["path"]] = (int(e["lfs"]["size"]), e["lfs"]["oid"])
    missing = sorted(set(paths) - set(info))
    if missing:
        raise SystemExit(f"{len(missing)} layer files not listed, first {missing[0]}")
    return info


def layer_file(build: int, layer: int) -> Path:
    return LAYERS / f"build{build}" / f"layer_{layer:04d}.parquet"


# ----------------------------------------------------------------- sample
def load_stats() -> pd.DataFrame:
    path = DATA / "anomaly_stats.csv"
    fetch(resolve_url(STATS_FILE), path, None, STATS_SHA256)
    df = pd.read_csv(path)
    df["imaged"] = df[[f"{c}_pixels" for c in CLASSES]].sum(axis=1) > 0
    df["spreading_pixels"] = df[[f"{c}_pixels" for c in SPREADING]].sum(axis=1)
    df["label"] = (df["spreading_pixels"] > LABEL_FRACTION * IMAGE_PX).astype(int)
    return df


def write_label_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Imaged, positive and negative layers per build for every examined label threshold."""
    rows = []
    for fraction in EXAMINED_FRACTIONS:
        for build, g in df[df["imaged"]].groupby("build"):
            positive = int((g["spreading_pixels"] > fraction * IMAGE_PX).sum())
            rows.append({"label_fraction": fraction, "build": int(build),
                         "imaged_layers": len(g), "positive_layers": positive,
                         "negative_layers": len(g) - positive})
    counts = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    counts.to_csv(OUT / "label_counts.csv", index=False, lineterminator="\n")
    return counts


def stage_sample() -> None:
    df = load_stats()
    counts = write_label_counts(df)
    smallest = counts.groupby("label_fraction")[["positive_layers", "negative_layers"]].min()
    print("smallest class per build for every examined label threshold")
    print(smallest.min(axis=1).to_string())
    rows = []
    for build in sorted(df["build"].unique()):
        for label in (1, 0):
            eligible = np.sort(df.loc[(df["build"] == build) & df["imaged"]
                                      & (df["label"] == label), "layer"].to_numpy())
            if len(eligible) < N_PER_CLASS + N_RESERVE:
                raise SystemExit(f"build {build}: only {len(eligible)} layers with label {label}")
            order = np.random.default_rng([SEED, int(build), label]).permutation(eligible)
            folds = np.random.default_rng([SEED, int(build), label, N_FOLDS]).permutation(
                np.repeat(np.arange(N_FOLDS), N_PER_CLASS // N_FOLDS))
            for rank, layer in enumerate(order[:N_PER_CLASS + N_RESERVE]):
                rows.append({
                    "build": int(build), "layer": int(layer), "label": label, "rank": rank,
                    "role": "sample" if rank < N_PER_CLASS else "reserve",
                    "fold": int(folds[rank]) if rank < N_PER_CLASS else -1,
                })
    s = pd.DataFrame(rows).merge(df[["build", "layer", "spreading_pixels"]],
                                 on=["build", "layer"], how="left")
    s["path"] = [f"data/build/{b}/layer_{la:04d}.parquet" for b, la in zip(s["build"], s["layer"])]
    info = paths_info(s["path"].tolist())
    s["size"] = [info[p][0] for p in s["path"]]
    s["sha256"] = [info[p][1] for p in s["path"]]
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "sample.csv", index=False, lineterminator="\n")
    main = s[s["role"] == "sample"]
    print(main.groupby(["build", "label"]).size().unstack().to_string())
    print(f"[sample] {len(main)} layers, {main['size'].sum() / 1e9:.2f} GB "
          f"(reserves {s.loc[s['role'] == 'reserve', 'size'].sum() / 1e9:.2f} GB, "
          f"downloaded only when needed)", flush=True)


def stage_download(limit: int) -> None:
    s = pd.read_csv(OUT / "sample.csv")
    remaining = s[s["role"] == "sample"]
    if limit > 0:
        remaining = remaining.head(limit)
    total, done_bytes, t0 = remaining["size"].sum(), 0, time.time()
    for i, r in enumerate(remaining.itertuples(), start=1):
        fetch(resolve_url(r.path), layer_file(r.build, r.layer), int(r.size), r.sha256)
        done_bytes += int(r.size)
        if i % 10 == 0 or i == len(remaining):
            print(f"  {i}/{len(remaining)} files, {done_bytes / 1e9:.2f} of {total / 1e9:.2f} GB, "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
    print("[download] complete", flush=True)


# --------------------------------------------------------------- features
def read_layer(path: Path, build: int, layer: int) -> tuple[np.ndarray, dict]:
    """After-powder image and per-class mask pixel counts of one layer file."""
    columns = ["build", "layer", "image_after_powder"] + [f"segmentation_{c}" for c in CLASSES]
    t = pq.read_table(path, columns=columns)
    if t.num_rows != 1 or t["build"][0].as_py() != build or t["layer"][0].as_py() != layer:
        raise ValueError("file does not hold the expected build and layer")
    raw = t["image_after_powder"][0].as_py()
    if raw is None:
        raise ValueError("no after-powder image")
    img = np.load(io.BytesIO(raw), allow_pickle=False)
    if img.shape != (IMAGE_SIDE, IMAGE_SIDE) or not np.isfinite(img).all():
        raise ValueError("after-powder image has an unexpected shape or non-finite values")
    counts = {}
    for c in CLASSES:
        mask = np.load(io.BytesIO(t[f"segmentation_{c}"][0].as_py()), allow_pickle=False)
        counts[c] = int(np.count_nonzero(mask))
    return img.astype(np.float32), counts


def to_tensor(img: np.ndarray, image_size: int) -> torch.Tensor:
    """Gray-level image to a normalized (3, H, W) tensor, as for the 8-bit PB images."""
    gray = np.clip(img / IMAGE_FULL_SCALE, 0.0, 1.0)
    im = Image.fromarray(np.round(gray * 255.0).astype(np.uint8))
    im = im.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1))


def stage_features(cfg) -> None:
    s = pd.read_csv(OUT / "sample.csv")
    missing = [p for p in (layer_file(b, la) for b, la in
                           s.loc[s["role"] == "sample", ["build", "layer"]].itertuples(index=False))
               if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} sampled layer files missing; run --stage download first")
    stats = load_stats().set_index(["build", "layer"])
    image_size = cfg["data"]["image_size"]
    used, checks, tensors = [], [], []
    for (build, label), grp in s.groupby(["build", "label"], sort=True):
        grp = grp.sort_values("rank")
        reserves = iter(grp[grp["role"] == "reserve"].itertuples())
        for r in grp[grp["role"] == "sample"].itertuples():
            cand = r
            while True:
                path = layer_file(cand.build, cand.layer)
                try:
                    if cand.role == "reserve":
                        fetch(resolve_url(cand.path), path, int(cand.size), cand.sha256)
                    img, counts = read_layer(path, cand.build, cand.layer)
                    break
                except (OSError, ValueError, KeyError) as e:
                    print(f"  build {cand.build} layer {cand.layer} unreadable ({e}); "
                          "next reserve", flush=True)
                    cand = next(reserves, None)
                    if cand is None:
                        raise SystemExit(f"build {build} label {label}: reserves exhausted")
            ref = stats.loc[(cand.build, cand.layer)]
            checks.append({"build": cand.build, "layer": cand.layer,
                           **{f"diff_{c}": counts[c] - int(ref[f"{c}_pixels"]) for c in CLASSES}})
            used.append({"build": cand.build, "layer": cand.layer, "label": label,
                         "fold": r.fold, "replaced_layer": r.layer if cand is not r else -1,
                         "spreading_pixels": cand.spreading_pixels,
                         "image_min": float(img.min()), "image_max": float(img.max()),
                         "image_mean": float(img.mean()),
                         "share_above_full_scale": float((img > IMAGE_FULL_SCALE).mean())})
            tensors.append(to_tensor(img, image_size))
        print(f"  build {build} label {label}: read", flush=True)
    check = pd.DataFrame(checks)
    check.to_csv(OUT / "mask_count_check.csv", index=False, lineterminator="\n")
    layers = pd.DataFrame(used)
    layers.to_csv(OUT / "layers.csv", index=False, lineterminator="\n")

    model = SpatialBackbone("resnet18", pretrained=True).eval()
    feats = np.zeros((len(tensors), model.out_dim), dtype=np.float16)
    bs = cfg["features"]["batch_size"]
    with torch.inference_mode():
        for i in range(0, len(tensors), bs):
            _, pooled = model(torch.stack(tensors[i:i + bs]))
            feats[i:i + len(pooled)] = pooled.numpy().astype(np.float16)
    np.save(FEATURES, feats)
    differing = int((check.filter(like="diff_") != 0).any(axis=1).sum())
    print(f"[features] {len(layers)} layers; replaced {int((layers['replaced_layer'] >= 0).sum())}; "
          f"layers whose mask counts differ from the class counts: {differing}", flush=True)


# ------------------------------------------------------------------ train
def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage_train(cfg) -> None:
    check = pd.read_csv(OUT / "mask_count_check.csv")
    if (check.filter(like="diff_") != 0).any().any():
        raise SystemExit("mask pixel counts differ from the class counts; see mask_count_check.csv")
    layers = pd.read_csv(OUT / "layers.csv")
    feats = np.load(FEATURES)
    tm = load_script("train_models", "03_train_models.py")
    tcfg = copy.deepcopy(cfg)
    tcfg["training"]["severity_loss_weight"] = 0.0
    y = layers["label"].to_numpy()
    sev0 = np.zeros(len(layers), dtype=np.float32)
    bs = tcfg["training"]["batch_size"]
    runs_path = OUT / "runs.csv"
    rows = pd.read_csv(runs_path).to_dict("records") if runs_path.exists() else []
    done = {r["run"] for r in rows}
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)

    def run(name, protocol, part, train_pos, val_pos, test_pos, seed):
        if name in done:
            return
        t0 = time.time()
        set_seed(seed)
        model = tm.build_model("pb_resnet18", tcfg)
        ds = {k: CachedUnimodalDataset(feats, p, y[p], sev0[p])
              for k, p in (("train", train_pos), ("val", val_pos), ("test", test_pos))}
        info = train_model(model, ds["train"], ds["val"], tcfg, name, OUT, seed)
        m, prob, *_ = evaluate(model, DataLoader(ds["test"], batch_size=bs), torch.device("cpu"))
        save_predictions(OUT / "predictions" / f"{name}.csv",
                         {"build": layers.loc[test_pos, "build"].values,
                          "layer": layers.loc[test_pos, "layer"].values,
                          "y_true": y[test_pos], "prob": prob})
        rows.append({"run": name, "protocol": protocol, "part": part, "seed": seed,
                     "n_train": len(train_pos), "n_val": len(val_pos), "n_test": len(test_pos),
                     "balanced_accuracy": round(m["balanced_accuracy"], 4),
                     "roc_auc": round(m["roc_auc"], 4), **info,
                     "seconds": round(time.time() - t0, 1)})
        done.add(name)
        pd.DataFrame(rows).to_csv(runs_path, index=False, lineterminator="\n")
        print(f"[done] {name}: bal_acc {m['balanced_accuracy']:.3f} auc {m['roc_auc']:.3f} "
              f"({rows[-1]['seconds']}s)", flush=True)

    for spec in run_specs(layers, cfg["repeated"]["training_seeds"]):
        run(*spec)


def run_specs(layers: pd.DataFrame, seeds):
    """(name, protocol, part, train, val, test, seed) of every run, in training order."""
    builds = sorted(layers["build"].unique())
    for seed in seeds:
        for b in builds:
            test = layers.index[layers["build"] == b].to_numpy()
            val = []
            for ob in builds:
                if ob == b:
                    continue
                for label in (0, 1):
                    cand = layers.index[(layers["build"] == ob) & (layers["label"] == label)]
                    val.extend(np.random.default_rng([SEED, int(b), int(ob), label]).choice(
                        cand.to_numpy(), N_VAL_PER_CLASS, replace=False))
            val = np.sort(np.array(val))
            train = np.setdiff1d(layers.index[layers["build"] != b].to_numpy(), val)
            yield f"lobo_b{b}_s{seed}", PROTOCOLS[0], f"build{b}", train, val, test, seed
        for k in range(N_FOLDS):
            kv = (k + 1) % N_FOLDS
            test = layers.index[layers["fold"] == k].to_numpy()
            val = layers.index[layers["fold"] == kv].to_numpy()
            train = layers.index[~layers["fold"].isin([k, kv])].to_numpy()
            yield f"mixed_f{k}_s{seed}", PROTOCOLS[1], f"fold{k}", train, val, test, seed


# ---------------------------------------------------------------- analyze
def auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC from mid-ranks (ties count one half)."""
    r = rankdata(p)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def ba_at_half(y: np.ndarray, p: np.ndarray) -> float:
    pred = p >= 0.5
    return float(((pred & (y == 1)).sum() / (y == 1).sum()
                  + (~pred & (y == 0)).sum() / (y == 0).sum()) / 2.0)


def stage_analyze(cfg) -> None:
    cj = load_script("cross_job", "10_cross_job_analysis.py")
    layers = pd.read_csv(OUT / "layers.csv")
    runs = pd.read_csv(OUT / "runs.csv")
    seeds = sorted(runs["seed"].unique())
    builds = sorted(layers["build"].unique())

    def predictions(protocol, seed):
        names = ([f"lobo_b{b}_s{seed}" for b in builds] if protocol == PROTOCOLS[0]
                 else [f"mixed_f{k}_s{seed}" for k in range(N_FOLDS)])
        d = pd.concat([pd.read_csv(OUT / "predictions" / f"{n}.csv") for n in names])
        d = layers[["build", "layer", "label"]].merge(d, on=["build", "layer"], how="left",
                                                      validate="one_to_one")
        assert d["prob"].notna().all() and (d["label"] == d["y_true"]).all()
        return d

    preds = {(pr, s): predictions(pr, s) for pr in PROTOCOLS for s in seeds}

    rows = []
    for (pr, s), d in preds.items():
        for b in builds:
            g = d[d["build"] == b]
            y, p = g["label"].to_numpy(), g["prob"].to_numpy()
            u = np.unique(p)
            cand = u if len(u) == 1 else (u[:-1] + u[1:]) / 2.0
            rows.append({"protocol": pr, "build": b, "seed": s, "n": len(g),
                         "roc_auc": round(auc(y, p), 6), "ba_at_0.5": round(ba_at_half(y, p), 6),
                         "best_threshold_ba": round(float(cj.balanced_accuracy_at(y, p, cand).max()), 6),
                         "mean_prob": round(float(p.mean()), 6),
                         "share_predicted_positive": round(float((p >= 0.5).mean()), 6)})
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / "per_build_metrics.csv", index=False, lineterminator="\n")
    metrics = ["roc_auc", "ba_at_0.5", "best_threshold_ba", "mean_prob", "share_predicted_positive"]
    summary = per_seed.groupby(["protocol", "build"])[metrics].agg(["mean", "min", "max"]).round(6)
    summary.columns = [f"{m}_{a}" for m, a in summary.columns]
    summary.reset_index().to_csv(OUT / "per_build_summary.csv", index=False, lineterminator="\n")

    rec = []
    for b in builds:
        y = layers.loc[layers["build"] == b, "label"].to_numpy()
        for n in N_CAL:
            draws, redraws = cj.calibration_draws(y, n, np.random.default_rng([SEED, int(b), n]))
            for s in seeds:
                d = preds[(PROTOCOLS[0], s)]
                p = d.loc[d["build"] == b, "prob"].to_numpy()
                fixed, recal = [], []
                for cal in draws:
                    keep = np.ones(len(y), dtype=bool)
                    keep[cal] = False
                    t = cj.choose_threshold(y[cal], p[cal])
                    ba = cj.balanced_accuracy_at(y[keep], p[keep], np.array([0.5, t]))
                    fixed.append(ba[0])
                    recal.append(ba[1])
                rec.append({"build": b, "seed": s, "n_cal": n, "n_draws": len(draws),
                            "redraws": redraws,
                            "fixed_ba_mean": round(float(np.mean(fixed)), 6),
                            "recal_ba_mean": round(float(np.mean(recal)), 6),
                            "recal_ba_p2_5": round(float(np.percentile(recal, 2.5)), 6),
                            "recal_ba_p97_5": round(float(np.percentile(recal, 97.5)), 6)})
    pd.DataFrame(rec).to_csv(OUT / "recalibration.csv", index=False, lineterminator="\n")

    comp = []
    for b in builds:
        mask = (layers["build"] == b).to_numpy()
        y = layers.loc[mask, "label"].to_numpy()
        p = {(pr, s): preds[(pr, s)].loc[mask, "prob"].to_numpy() for pr in PROTOCOLS for s in seeds}
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        rng = np.random.default_rng([SEED, int(b)])
        boot = {k: [] for k in ("auc_A", "auc_B", "ba_A", "ba_B")}
        for _ in range(N_BOOT):
            sel = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            for pr, tag in zip(PROTOCOLS, ("A", "B")):
                boot[f"auc_{tag}"].append(np.mean([auc(y[sel], p[(pr, s)][sel]) for s in seeds]))
                boot[f"ba_{tag}"].append(np.mean([ba_at_half(y[sel], p[(pr, s)][sel]) for s in seeds]))
        boot = {k: np.array(v) for k, v in boot.items()}
        for metric, fn in (("roc_auc", auc), ("ba_at_0.5", ba_at_half)):
            key = "auc" if metric == "roc_auc" else "ba"
            est = {tag: float(np.mean([fn(y, p[(pr, s)]) for s in seeds]))
                   for pr, tag in zip(PROTOCOLS, ("A", "B"))}
            diff = boot[f"{key}_A"] - boot[f"{key}_B"]
            comp.append({
                "build": b, "metric": metric,
                "leave_one_build_out": round(est["A"], 6),
                "lobo_ci_low": round(float(np.percentile(boot[f"{key}_A"], 2.5)), 6),
                "lobo_ci_high": round(float(np.percentile(boot[f"{key}_A"], 97.5)), 6),
                "mixed_builds": round(est["B"], 6),
                "mixed_ci_low": round(float(np.percentile(boot[f"{key}_B"], 2.5)), 6),
                "mixed_ci_high": round(float(np.percentile(boot[f"{key}_B"], 97.5)), 6),
                "difference": round(est["A"] - est["B"], 6),
                "difference_ci_low": round(float(np.percentile(diff, 2.5)), 6),
                "difference_ci_high": round(float(np.percentile(diff, 97.5)), 6),
            })
    pd.DataFrame(comp).to_csv(OUT / "protocol_comparison.csv", index=False, lineterminator="\n")

    feats = np.load(FEATURES).astype(np.float64)
    yb = layers["build"].to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg["seed"])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    pred = cross_val_predict(clf, feats, yb, cv=cv)
    pd.DataFrame([{"encoder": "resnet18", "image": "after_powder", "n": len(yb),
                   "build_balanced_accuracy": round(balanced_accuracy_score(yb, pred), 6),
                   "chance": round(1 / len(builds), 6)}]).to_csv(
        OUT / "build_separability.csv", index=False, lineterminator="\n")

    desc = []
    for b in builds:
        g = layers[layers["build"] == b]
        y = g["label"].to_numpy()
        desc.append({
            "build": b, "n": len(g), "positives": int(y.sum()),
            "roc_auc_layer_number": round(auc(y, g["layer"].to_numpy().astype(float)), 6),
            "roc_auc_mean_gray": round(auc(y, g["image_mean"].to_numpy()), 6),
            "mean_gray_positive": round(float(g.loc[g["label"] == 1, "image_mean"].mean()), 3),
            "mean_gray_negative": round(float(g.loc[g["label"] == 0, "image_mean"].mean()), 3),
        })
    pd.DataFrame(desc).to_csv(OUT / "descriptives.csv", index=False, lineterminator="\n")

    print("===== PER BUILD (mean over seeds) =====")
    print(summary[[c for c in summary.columns if c.endswith("_mean")]].to_string())
    print("===== LEAVE ONE BUILD OUT MINUS MIXED BUILDS =====")
    print(pd.DataFrame(comp).to_string(index=False))
    print("===== RECALIBRATION (mean over seeds) =====")
    print(pd.DataFrame(rec).groupby(["build", "n_cal"])[["fixed_ba_mean", "recal_ba_mean"]]
          .mean().round(6).to_string())
    print(f"build separability: balanced accuracy {balanced_accuracy_score(yb, pred):.4f}")
    print("===== LABEL AGAINST LAYER NUMBER AND MEAN GRAY LEVEL =====")
    print(pd.DataFrame(desc).to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True,
                    choices=["sample", "download", "features", "train", "analyze"])
    ap.add_argument("--limit", type=int, default=0,
                    help="download stage: number of files to fetch (default: all)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(REPO / "config.yaml"))
    torch.set_num_threads(int(cfg["threads"]))
    if args.stage == "sample":
        stage_sample()
    elif args.stage == "download":
        stage_download(args.limit)
    elif args.stage == "features":
        stage_features(cfg)
    elif args.stage == "train":
        stage_train(cfg)
    else:
        stage_analyze(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
