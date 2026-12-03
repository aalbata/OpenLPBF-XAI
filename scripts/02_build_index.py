#!/usr/bin/env python3
"""Build the per-layer index for the whole study.

One row per (job, counter). Pairs PB and OT images at the layer level
(same job, same counter), attaches annotation geometry from the
preprocessed annotation set (with the true dimensions of the cropped
images), assigns contiguous layer-block splits with buffers, and writes
``data/processed/index.csv``.

The original file names are kept unchanged in the ``pb_file`` and
``ot_file`` columns.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.annotations import PREP_DIMS, read_voc  # noqa: E402
from src.data.naming import parse_ot, parse_pb  # noqa: E402
from src.data.splits import assign_block_splits  # noqa: E402

PREP = REPO / "data" / "raw" / "Preprocessed Data" / "Preprocessed Data for Object Detection"
FOLDERS = {
    "pb_img": PREP / "PB_images",
    "pb_xml": PREP / "PB_annotations",
    "ot_img": PREP / "OT_images",
    "ot_xml": PREP / "OT_annotations",
}


def main() -> int:
    cfg = yaml.safe_load(open(REPO / "config.yaml"))
    rows: dict[tuple[str, int], dict] = {}

    def row(job: str, counter: int) -> dict:
        key = (job, counter)
        if key not in rows:
            rows[key] = {"job": job, "counter": counter}
        return rows[key]

    # PB images
    for f in sorted(p.name for p in FOLDERS["pb_img"].iterdir()):
        n = parse_pb(f)
        if n is None:
            print("WARNING unparsed PB image:", f)
            continue
        r = row(n.job, n.counter)
        r["pb_file"] = f
        r["pb_timestamp"] = n.timestamp

    # OT images
    for f in sorted(p.name for p in FOLDERS["ot_img"].iterdir()):
        n = parse_ot(f)
        if n is None:
            print("WARNING unparsed OT image:", f)
            continue
        r = row(n.job, n.counter)
        r["ot_file"] = f
        r["ot_z_mm"] = n.z_mm

    # PB annotations (geometry in the cropped frame, true dimensions of the cropped images)
    w, h = PREP_DIMS["pb"]
    for f in sorted(p.name for p in FOLDERS["pb_xml"].iterdir()):
        n = parse_pb(f)
        g = read_voc(FOLDERS["pb_xml"] / f).geometry(w, h)
        r = row(n.job, n.counter)
        r["pb_n_boxes"] = g["n_boxes"]
        r["pb_total_frac"] = g["total_area_frac"]
        r["pb_largest_frac"] = g["largest_area_frac"]

    # OT annotations
    w, h = PREP_DIMS["ot"]
    for f in sorted(p.name for p in FOLDERS["ot_xml"].iterdir()):
        n = parse_ot(f)
        g = read_voc(FOLDERS["ot_xml"] / f).geometry(w, h)
        r = row(n.job, n.counter)
        r["ot_n_boxes"] = g["n_boxes"]
        r["ot_total_frac"] = g["total_area_frac"]
        r["ot_largest_frac"] = g["largest_area_frac"]

    df = pd.DataFrame(rows.values())
    for col, default in [
        ("pb_file", ""), ("ot_file", ""),
        ("pb_n_boxes", 0), ("ot_n_boxes", 0),
        ("pb_total_frac", 0.0), ("ot_total_frac", 0.0),
        ("pb_largest_frac", 0.0), ("ot_largest_frac", 0.0),
    ]:
        if col not in df:
            df[col] = default
        df[col] = df[col].fillna(default)
    df["pb_n_boxes"] = df["pb_n_boxes"].astype(int)
    df["ot_n_boxes"] = df["ot_n_boxes"].astype(int)

    df["has_pb"] = df["pb_file"] != ""
    df["has_ot"] = df["ot_file"] != ""
    df["paired"] = df["has_pb"] & df["has_ot"]
    # A layer counts as annotated when its cropped annotation file holds at
    # least one box. One preprocessed PB annotation file holds none: its only
    # original box has zero width and is absent from the cropped set (audit).
    df["pb_defect"] = df["pb_n_boxes"] > 0
    df["ot_defect"] = df["ot_n_boxes"] > 0
    df["label_any"] = (df["pb_defect"] | df["ot_defect"]).astype(int)

    scfg = cfg["splits"]
    df = assign_block_splits(
        df,
        block_size=scfg["block_size"],
        fractions=tuple(scfg["fractions"]),
        buffer=scfg["buffer_layers"],
        seed=scfg["seed"],
        label_col="label_any",
        n_trials=500,
    )

    out = REPO / "data" / "processed" / "index.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n")

    print("===== INDEX SUMMARY =====")
    print(f"rows (layers): {len(df)}  paired: {int(df['paired'].sum())}")
    print(f"pb-only rows: {int((df['has_pb'] & ~df['has_ot']).sum())}  "
          f"ot-only rows: {int((~df['has_pb'] & df['has_ot']).sum())}")
    print("split counts (all rows):")
    print(df["split"].value_counts().to_string())
    print("split counts (paired only):")
    print(df.loc[df["paired"], "split"].value_counts().to_string())
    print("label_any positive rate by split (paired):")
    print(
        df[df["paired"] & (df["split"] != "buffer")]
        .groupby("split")["label_any"].mean().round(3).to_string()
    )
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
