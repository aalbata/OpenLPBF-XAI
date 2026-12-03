#!/usr/bin/env python3
"""Alignment of the powder-bed (PB) and optical tomography (OT) annotations.

Two checks on data/processed/index.csv and the preprocessed annotation files:

1. Layer offset (results/annotation_alignment.csv). For every job and every
   offset k from -10 to 10, the number of PB-annotated layer counters c for
   which counter c + k has an annotated OT image. Because annotations persist
   over consecutive layers, this overlap changes little with k and cannot
   fix the pairing to the exact layer. The file also gives, per offset, the
   number of layers whose label "annotated in at least one modality" would
   change if PB layer c were paired with OT layer c + k instead of c (among
   the PB layers that have an OT image at both counters).

2. Spatial agreement (results/annotation_registration.csv). For every paired
   layer annotated in both modalities, the area-weighted mean center of the
   annotation boxes is computed in each modality, in coordinates divided by
   the width and height of the preprocessed (cropped) image, so both
   modalities lie on [0, 1] x [0, 1]. Per job and image axis the script
   reports the Pearson correlation between the PB and OT centers across these
   layers. The control pairs every PB center with the OT center of the layer
   that lies half of the job's both-annotated layers further on (cyclic shift
   in counter order); it keeps the distribution of positions within the job
   and breaks the correspondence between layers. If the two annotation sets
   marked the same places on the plate, the layer-matched correlation would
   clearly exceed the control.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.data.annotations import PREP_DIMS, read_voc  # noqa: E402

PREP = REPO / "data" / "raw" / "Preprocessed Data" / "Preprocessed Data for Object Detection"
XML = {"pb": PREP / "PB_annotations", "ot": PREP / "OT_annotations"}
MAX_OFFSET = 10


def box_center(xml_path: Path, modality: str) -> tuple[float, float]:
    """Area-weighted mean center of the boxes, divided by the image size."""
    width, height = PREP_DIMS[modality]
    ann = read_voc(xml_path)
    areas, xs, ys = [], [], []
    for (x1, y1, x2, y2) in ann.boxes:
        w, h = x2 - x1, y2 - y1
        if w > 0 and h > 0:
            areas.append(w * h)
            xs.append((x1 + x2) / 2.0)
            ys.append((y1 + y2) / 2.0)
    if not areas:
        raise ValueError(f"no box with positive area in {xml_path.name}")
    a = np.asarray(areas, dtype=float)
    return float(np.dot(a, xs) / a.sum() / width), float(np.dot(a, ys) / a.sum() / height)


def layer_offsets(index: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for job, grp in index.groupby("job", sort=True):
        pb_counters = set(grp.loc[grp["has_pb"] & grp["pb_defect"], "counter"])
        ot_counters = set(grp.loc[grp["has_ot"] & grp["ot_defect"], "counter"])
        pb_label = dict(zip(grp.loc[grp["has_pb"], "counter"], grp.loc[grp["has_pb"], "pb_defect"]))
        ot_label = dict(zip(grp.loc[grp["has_ot"], "counter"], grp.loc[grp["has_ot"], "ot_defect"]))
        for k in range(-MAX_OFFSET, MAX_OFFSET + 1):
            n = sum(1 for c in pb_counters if c + k in ot_counters)
            compared = [c for c in pb_label if c in ot_label and c + k in ot_label]
            changed = sum(1 for c in compared
                          if (pb_label[c] or ot_label[c]) != (pb_label[c] or ot_label[c + k]))
            rows.append({"job": job, "offset": k, "pb_annotated": len(pb_counters),
                         "ot_annotated": len(ot_counters), "overlap": n,
                         "layers_compared": len(compared), "union_label_changes": changed})
    return pd.DataFrame(rows)


def spatial_agreement(index: pd.DataFrame) -> pd.DataFrame:
    both = index[index["paired"] & index["pb_defect"] & index["ot_defect"]]
    rows = []
    for job, grp in both.sort_values(["job", "counter"]).groupby("job", sort=True):
        pb = np.array([box_center(XML["pb"] / (Path(f).stem + ".xml"), "pb") for f in grp["pb_file"]])
        ot = np.array([box_center(XML["ot"] / (Path(f).stem + ".xml"), "ot") for f in grp["ot_file"]])
        shift = len(grp) // 2
        for axis, k in (("x", 0), ("y", 1)):
            rows.append({
                "job": job,
                "n_layers": len(grp),
                "axis": axis,
                "pearson_r": float(np.corrcoef(pb[:, k], ot[:, k])[0, 1]),
                "pearson_r_control": float(np.corrcoef(pb[:, k], np.roll(ot[:, k], shift))[0, 1]),
                "control_shift_layers": shift,
            })
    return pd.DataFrame(rows)


def main() -> int:
    index = pd.read_csv(REPO / "data" / "processed" / "index.csv")
    offsets = layer_offsets(index)
    best = offsets.loc[offsets.groupby("job")["overlap"].idxmax()]
    print("offset with the largest overlap of annotated counters, per job:")
    print(best.to_string(index=False))
    agreement = spatial_agreement(index)
    print("spatial agreement of PB and OT box centers:")
    print(agreement.to_string(index=False))
    out = REPO / "results"
    offsets.to_csv(out / "annotation_alignment.csv", index=False, lineterminator="\n")
    agreement.to_csv(out / "annotation_registration.csv", index=False, lineterminator="\n")
    print("wrote results/annotation_alignment.csv and results/annotation_registration.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
