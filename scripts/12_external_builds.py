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
(ppak10/Peregrine-Dataset-v2023-11) at a fixed commit. No image, image
feature or per-layer value taken from the dataset is redistributed with this
repository, nor is the list of the sampled layers, which depends on their
labels. The prediction files hold the build and the predicted score of every
test layer, in the order of the study, but not its layer number (see
src/withheld.py), and the stage restore rebuilds the per-layer values from a
copy of the dataset.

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
analyze   Per-build ROC-AUC, balanced accuracy at 0.5, balanced accuracy
          of the best single threshold and mean defect score; threshold
          reset on n labeled layers of the held-out build (src/thresholds.py,
          scored on the remaining layers of the build);
          bootstrap intervals for the difference between the two protocols;
          build separability of the frozen features; and, per build, the
          ROC-AUC of the layer number and of the mean gray level of the
          after-powder image as scores for the label.

The stage restore is run on its own:

restore   Rebuild the per-layer values that the repository does not
          redistribute: the labels and class pixel counts of the sampled
          layers (sample.csv), the gray-level statistics of their images
          (layers.csv) and the check of their mask pixel counts
          (mask_count_check.csv). The sample is drawn again from the class
          pixel counts (0.9 MB), and the sizes and SHA-256 checksums of its
          files are taken from the file listing of the public copy. The class
          pixel counts and the 400 sampled layer files (about 9.6 GB) are
          read from a local copy of the dataset in the folder layout of the
          public copy (--source) or downloaded; with --labels-only only the
          class pixel counts are read. Every rebuilt file, and every
          prediction file completed in memory with the layer numbers and
          labels of its rows, is compared with the keyed checksum
          (HMAC-SHA-256 with a key derived from the content of the class
          statistics file), listed in withheld_files.csv, of the file from
          which the reported results were computed. The distributed files
          are not changed; the stage analyze and the validation script
          complete the prediction files in the same way when they read them.
          After a restore with the layer files, the stage analyze regenerates
          the analysis files, except the build separability, which needs the
          image features of the stage features.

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
from src.thresholds import best_balanced_accuracy, evaluate_reset  # noqa: E402
from src.training.utils import save_predictions, set_seed  # noqa: E402
from src.withheld import checksum_key, insert_column, keyed_checksum, test_layers  # noqa: E402

DATA_REPO = "ppak10/Peregrine-Dataset-v2023-11"
COMMIT = "987d36da0fcb1e28fccb32077261d31bff3e64d6"
HF = "https://huggingface.co"
STATS_FILE = "info/anomaly_stats.csv"
STATS_SHA256 = "8a742f9d043d422e9c072c1f95ea4272ebf7aedb2ad9706426accd48e992acba"
STATS_BYTES = 927325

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
N_LABELED = (10, 20)
N_BOOT = 2000
PROTOCOLS = ("leave_one_build_out", "mixed_builds")

DATA = REPO / "data" / "external" / "peregrine"
LAYERS = DATA / "layers"
FEATURES = DATA / "resnet18_after_powder_pooled.npy"
OUT = REPO / "results" / "external_builds"
WITHHELD = OUT / "withheld_files.csv"  # keyed checksums of the files that the stage restore rebuilds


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
        for attempt in range(1, 5):
            try:
                req = urllib.request.Request(url, data=body,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    for e in json.load(r):
                        if e.get("type") == "file" and e.get("lfs"):
                            info[e["path"]] = (int(e["lfs"]["size"]), e["lfs"]["oid"])
                break
            except (OSError, http.client.HTTPException, ValueError) as e:
                print(f"  attempt {attempt} for the file listing failed: {e}", flush=True)
                time.sleep(10 * attempt)
        else:
            raise SystemExit(f"the file listing of the public copy could not be read ({url}); "
                             "it gives the sizes and SHA-256 of the layer files and needs "
                             "network access")
    missing = sorted(set(paths) - set(info))
    if missing:
        raise SystemExit(f"{len(missing)} layer files not listed, first {missing[0]}")
    return info


def layer_file(build: int, layer: int) -> Path:
    return LAYERS / f"build{build}" / f"layer_{layer:04d}.parquet"


# ----------------------------------------------------------------- sample
def load_stats(path: Path | None = None) -> pd.DataFrame:
    """Class pixel counts of every layer, with the imaged flag and the label.

    Without ``path`` the file is downloaded to data/external/peregrine. A given
    file must have the SHA-256 of the file used for the study.
    """
    if path is None:
        path = DATA / "anomaly_stats.csv"
        fetch(resolve_url(STATS_FILE), path, STATS_BYTES, STATS_SHA256)
    elif path.stat().st_size != STATS_BYTES or sha256_of(path) != STATS_SHA256:
        raise SystemExit(f"{path} differs from the class statistics file of the study "
                         f"(SHA-256 {STATS_SHA256})")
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


def draw_sample(df: pd.DataFrame) -> pd.DataFrame:
    """40 positive and 40 negative layers per build, plus 5 reserves per build and class."""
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
    return pd.DataFrame(rows).merge(df[["build", "layer", "spreading_pixels"]],
                                    on=["build", "layer"], how="left")


def sample_path(build: int, layer: int) -> str:
    """Path of a layer file in the public copy."""
    return f"data/build/{build}/layer_{layer:04d}.parquet"


def sample_with_files(df: pd.DataFrame) -> pd.DataFrame:
    """The sample with the path, size and SHA-256 of its files in the public copy."""
    s = draw_sample(df)
    s["path"] = [sample_path(b, la) for b, la in zip(s["build"], s["layer"])]
    info = paths_info(s["path"].tolist())
    s["size"] = [info[p][0] for p in s["path"]]
    s["sha256"] = [info[p][1] for p in s["path"]]
    return s


def read_result(name: str, stages: str) -> pd.DataFrame:
    """A per-layer file of results/external_builds, which the repository does not distribute."""
    path = OUT / name
    if not path.is_file():
        raise SystemExit(f"results/external_builds/{name} is not distributed; run {stages} first")
    return pd.read_csv(path)


def read_sample() -> pd.DataFrame:
    return read_result("sample.csv", "--stage sample or --stage restore")


def stage_sample() -> None:
    df = load_stats()
    counts = write_label_counts(df)
    smallest = counts.groupby("label_fraction")[["positive_layers", "negative_layers"]].min()
    print("smallest class per build for every examined label threshold")
    print(smallest.min(axis=1).to_string())
    s = sample_with_files(df)
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "sample.csv", index=False, lineterminator="\n")
    main = s[s["role"] == "sample"]
    print(main.groupby(["build", "label"]).size().unstack().to_string())
    print(f"[sample] {len(main)} layers, {main['size'].sum() / 1e9:.2f} GB "
          f"(reserves {s.loc[s['role'] == 'reserve', 'size'].sum() / 1e9:.2f} GB, "
          f"downloaded only when needed)", flush=True)


def stage_download(limit: int) -> None:
    s = read_sample()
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


def read_sampled_layers(s: pd.DataFrame, stats: pd.DataFrame, locate, image_size: int | None):
    """Read the sampled layers in the order of the study.

    ``locate(row)`` returns the path of the layer file of a row of sample.csv. A
    sampled layer whose file cannot be read is replaced by the next reserve of its
    build and class. Returns the rows of layers.csv, the rows of
    mask_count_check.csv and, when ``image_size`` is given, the encoder inputs.
    """
    used, checks, tensors = [], [], []
    for (build, label), grp in s.groupby(["build", "label"], sort=True):
        grp = grp.sort_values("rank")
        reserves = iter(grp[grp["role"] == "reserve"].itertuples())
        for r in grp[grp["role"] == "sample"].itertuples():
            cand = r
            while True:
                try:
                    img, counts = read_layer(locate(cand), cand.build, cand.layer)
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
            if image_size is not None:
                tensors.append(to_tensor(img, image_size))
        print(f"  build {build} label {label}: read", flush=True)
    return pd.DataFrame(used), pd.DataFrame(checks), tensors


def stage_features(cfg) -> None:
    s = read_sample()
    missing = [p for p in (layer_file(b, la) for b, la in
                           s.loc[s["role"] == "sample", ["build", "layer"]].itertuples(index=False))
               if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} sampled layer files missing; run --stage download first")
    stats = load_stats().set_index(["build", "layer"])

    def locate(row) -> Path:
        path = layer_file(row.build, row.layer)
        if row.role == "reserve":
            fetch(resolve_url(row.path), path, int(row.size), row.sha256)
        return path

    layers, check, tensors = read_sampled_layers(s, stats, locate, cfg["data"]["image_size"])
    check.to_csv(OUT / "mask_count_check.csv", index=False, lineterminator="\n")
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


# ---------------------------------------------------------------- restore
def stage_restore(source: Path | None, labels_only: bool) -> None:
    """Rebuild the per-layer values that the repository does not redistribute."""
    expected = pd.read_csv(WITHHELD).set_index("file")["hmac_sha256"]
    status = {}
    stats_path = None
    if source is not None and (source / STATS_FILE).is_file():
        stats_path = source / STATS_FILE
    elif source is not None:
        print(f"{STATS_FILE} not found under {source}; downloading it", flush=True)
    df = load_stats(stats_path)
    key = checksum_key((stats_path or DATA / "anomaly_stats.csv").read_bytes())

    def record(rel: str, data: bytes | None = None) -> None:
        data = (OUT / rel).read_bytes() if data is None else data
        status[rel] = "identical" if keyed_checksum(key, data) == expected[rel] else "DIFFERENT"

    # the sample of the study, drawn again from the class pixel counts, with the sizes and
    # checksums of its files from the file listing of the public copy
    s = sample_with_files(df)
    OUT.mkdir(parents=True, exist_ok=True)
    s.to_csv(OUT / "sample.csv", index=False, lineterminator="\n")
    record("sample.csv")
    s = read_sample()

    # gray levels and mask pixel counts from the sampled layer files
    if labels_only:
        print("--labels-only: layers.csv and mask_count_check.csv need the layer files "
              "and were not rebuilt")
        # the order of layers.csv, which lists the sampled layers by build, label and rank
        # (no sampled layer of the study was replaced by a reserve)
        study = s[s["role"] == "sample"].sort_values(["build", "label", "rank"])
    else:
        wanted = s.loc[s["role"] == "sample", "path"]
        if source is not None:
            absent = sum(not (source / p).is_file() for p in wanted)
            if absent == len(wanted):
                raise SystemExit(f"no sampled layer file found under {source}; the files are expected "
                                 f"in the folder layout of the public copy, such as "
                                 f"{(source / wanted.iloc[0]).as_posix()}")
            if absent:
                print(f"{absent} of {len(wanted)} sampled layer files not found under {source}; "
                      "downloading them", flush=True)

        def locate(row) -> Path:
            if source is not None and (source / row.path).is_file():
                path = source / row.path
                if path.stat().st_size != int(row.size) or sha256_of(path) != row.sha256:
                    raise SystemExit(f"{path} differs from the file of the public copy")
                return path
            path = layer_file(row.build, row.layer)
            fetch(resolve_url(row.path), path, int(row.size), row.sha256)
            return path

        layers, check, _ = read_sampled_layers(s, df.set_index(["build", "layer"]), locate, None)
        check.to_csv(OUT / "mask_count_check.csv", index=False, lineterminator="\n")
        layers.to_csv(OUT / "layers.csv", index=False, lineterminator="\n")
        record("mask_count_check.csv")
        record("layers.csv")
        study = read_result("layers.csv", "--stage restore")

    # the prediction files completed in memory with the layer numbers and labels of their rows,
    # which follow layers.csv; the distributed files are not changed
    parts = pd.read_csv(OUT / "runs.csv").set_index("run")["part"]
    for rel in [f for f in expected.index if f.startswith("predictions/")]:
        text = (OUT / rel).read_bytes().decode("utf-8")
        header = text.split("\n", 1)[0]
        if header == "build,prob":
            t = test_layers(parts[Path(rel).stem], study)
            if [r.split(",")[0] for r in text[:-1].split("\n")[1:]] != [str(b) for b in t["build"]]:
                raise SystemExit(f"{rel}: the rows differ from the test layers of the run")
            text = insert_column(text, "layer", 1, [str(v) for v in t["layer"]])
            text = insert_column(text, "y_true", 2, [str(v) for v in t["label"]])
        elif header != "build,layer,y_true,prob":
            raise SystemExit(f"{rel}: unexpected columns {header}")
        record(rel, text.encode("utf-8"))

    print("===== REBUILT FILES, COMPARED WITH THE FILES OF THE REPORTED RESULTS =====")
    print("  (prediction files with the columns layer and y_true inserted; the distributed files "
          "are not changed)")
    for rel, st in status.items():
        print(f"  {st:9s}  results/external_builds/{rel}")
    if any(st != "identical" for st in status.values()):
        raise SystemExit("RESTORE FAILED: rebuilt files differ from the files of the reported results")
    print(f"RESTORE PASSED: {len(status)} rebuilt files are identical to the files of the "
          "reported results", flush=True)


# ------------------------------------------------------------------ train
def load_script(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage_train(cfg) -> None:
    check = read_result("mask_count_check.csv", "--stage features")
    if (check.filter(like="diff_") != 0).any().any():
        raise SystemExit("mask pixel counts differ from the class counts; see mask_count_check.csv")
    layers = read_result("layers.csv", "--stage features")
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
    layers = read_result("layers.csv", "--stage features, or --stage restore without --labels-only,")
    runs = pd.read_csv(OUT / "runs.csv")
    seeds = sorted(runs["seed"].unique())
    builds = sorted(layers["build"].unique())

    parts = runs.set_index("run")["part"]

    def read_predictions(name):
        d = pd.read_csv(OUT / "predictions" / f"{name}.csv")
        if "layer" not in d:  # distributed file: build and score in the order of the test layers
            t = test_layers(parts[name], layers)
            assert d["build"].tolist() == t["build"].tolist()
            d.insert(1, "layer", t["layer"].to_numpy())
        return d

    def predictions(protocol, seed):
        names = ([f"lobo_b{b}_s{seed}" for b in builds] if protocol == PROTOCOLS[0]
                 else [f"mixed_f{k}_s{seed}" for k in range(N_FOLDS)])
        d = pd.concat([read_predictions(n) for n in names])
        d = layers[["build", "layer", "label"]].merge(d, on=["build", "layer"], how="left",
                                                      validate="one_to_one")
        assert d["prob"].notna().all()
        if "y_true" in d:  # absent from the distributed files
            known = d["y_true"].notna()
            assert (d.loc[known, "label"] == d.loc[known, "y_true"]).all()
        return d

    preds = {(pr, s): predictions(pr, s) for pr in PROTOCOLS for s in seeds}

    rows = []
    for (pr, s), d in preds.items():
        for b in builds:
            g = d[d["build"] == b]
            y, p = g["label"].to_numpy(), g["prob"].to_numpy()
            rows.append({"protocol": pr, "build": b, "seed": s, "n": len(g),
                         "roc_auc": round(auc(y, p), 6), "ba_at_0.5": round(ba_at_half(y, p), 6),
                         "best_threshold_ba": round(best_balanced_accuracy(y, p), 6),
                         "mean_score": round(float(p.mean()), 6),
                         "share_predicted_positive": round(float((p >= 0.5).mean()), 6)})
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / "per_build_metrics.csv", index=False, lineterminator="\n")
    metrics = ["roc_auc", "ba_at_0.5", "best_threshold_ba", "mean_score", "share_predicted_positive"]
    summary = per_seed.groupby(["protocol", "build"])[metrics].agg(["mean", "min", "max"]).round(6)
    summary.columns = [f"{m}_{a}" for m, a in summary.columns]
    summary.reset_index().to_csv(OUT / "per_build_summary.csv", index=False, lineterminator="\n")

    rec = []
    for b in builds:
        y = layers.loc[layers["build"] == b, "label"].to_numpy()
        for n in N_LABELED:
            draws, redraws = cj.labeled_draws(y, n, np.random.default_rng([SEED, int(b), n]))
            for s in seeds:
                d = preds[(PROTOCOLS[0], s)]
                p = d.loc[d["build"] == b, "prob"].to_numpy()
                ev = pd.DataFrame([evaluate_reset(y, p, lab) for lab in draws])
                rec.append({"build": b, "seed": s, "n_labeled": n, "n_draws": len(draws),
                            "redraws": redraws, **cj.reset_summary(ev)})
    pd.DataFrame(rec).to_csv(OUT / "threshold_reset.csv", index=False, lineterminator="\n")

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

    separability = None
    if FEATURES.is_file():
        feats = np.load(FEATURES).astype(np.float64)
        yb = layers["build"].to_numpy()
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg["seed"])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        pred = cross_val_predict(clf, feats, yb, cv=cv)
        separability = balanced_accuracy_score(yb, pred)
        pd.DataFrame([{"encoder": "resnet18", "image": "after_powder", "n": len(yb),
                       "build_balanced_accuracy": round(separability, 6),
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
    print("===== THRESHOLD RESET (mean over seeds) =====")
    print(pd.DataFrame(rec).groupby(["build", "n_labeled"])[["fixed_ba_mean", "reset_ba_mean",
                                                            "best_ba_mean"]]
          .mean().round(6).to_string())
    if separability is None:
        print("build separability not computed: the image features of --stage features are missing")
    else:
        print(f"build separability: balanced accuracy {separability:.4f}")
    print("===== LABEL AGAINST LAYER NUMBER AND MEAN GRAY LEVEL =====")
    print(pd.DataFrame(desc).to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True,
                    choices=["sample", "download", "features", "train", "analyze", "restore"])
    ap.add_argument("--limit", type=int, default=0,
                    help="download stage: number of files to fetch (default: all)")
    ap.add_argument("--source", type=Path, default=None,
                    help="restore stage: local copy of the dataset in the folder layout of the "
                         "public copy (info/anomaly_stats.csv, data/build/<b>/layer_<llll>.parquet)")
    ap.add_argument("--labels-only", action="store_true",
                    help="restore stage: read the class pixel counts only (0.9 MB)")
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
    elif args.stage == "restore":
        stage_restore(args.source, args.labels_only)
    else:
        stage_analyze(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
