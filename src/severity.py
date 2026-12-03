#!/usr/bin/env python3
"""Annotation-derived severity index for LPBF layers.

The index is computed from the geometry of the annotation boxes of a layer
(box areas, box count, and whether both modalities are annotated). It is not
an expert-assigned material severity grade. Models predict it from the
images, so no annotations are needed at inference time.

Definition:
  - the two area terms take the larger of the PB and OT area fractions, so
    the index follows the more strongly annotated modality, and agreement
    between the modalities is counted once, through its own term;
  - agreement enters at the layer level (both modalities annotated),
    because the PB and OT boxes are not spatially registered
    (scripts/13_annotation_alignment.py) and mark different phenomena;
  - every term is a fixed saturating transform with constants from
    config.yaml, so the index of a layer does not depend on other layers.

Running this module writes data/processed/severity_labels.csv and
publication_assets/severity_definition.md, and prints diagnostics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]


def severity_terms(df: pd.DataFrame, caps: dict, count_scale: float) -> pd.DataFrame:
    t = pd.DataFrame(index=df.index)
    t["t_area"] = np.clip(
        np.maximum(df["pb_total_frac"], df["ot_total_frac"]) / caps["total_area_frac"],
        0.0, 1.0,
    )
    t["t_largest"] = np.clip(
        np.maximum(df["pb_largest_frac"], df["ot_largest_frac"])
        / caps["largest_area_frac"],
        0.0, 1.0,
    )
    n = df["pb_n_boxes"] + df["ot_n_boxes"]
    t["t_count"] = 1.0 - np.exp(-n / count_scale)
    t["t_agree"] = (df["pb_defect"] & df["ot_defect"]).astype(float)
    return t


def compute_severity(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    w = cfg["severity"]["weights"]
    caps = cfg["severity"]["caps"]
    t = severity_terms(df, caps, cfg["severity"]["count_scale"])
    sev = 100.0 * (
        w["total_area"] * t["t_area"]
        + w["largest_area"] * t["t_largest"]
        + w["count"] * t["t_count"]
        + w["agreement"] * t["t_agree"]
    )
    out = df[["job", "counter", "pb_file", "ot_file", "split", "block_id",
              "paired", "label_any"]].copy()
    out = pd.concat([out, t], axis=1)
    out["severity"] = sev.round(3)
    out["severity_partial"] = ~df["paired"]  # one modality missing
    return out


DEFINITION_TEMPLATE = """# Severity index definition

The severity index is a per-layer value in [0, 100] computed from the
geometry of the manual annotation boxes of the dataset of Yin et al.
(Zenodo, 10.5281/zenodo.14996806). It measures how strongly a layer is
annotated. It is not an expert-assigned material severity grade and holds
no information beyond the annotations. The models of the study predict the
index from the images, so no annotations are needed at inference time.

## Formula

```
severity = 100 * ( {w_area:.2f} * t_area
                 + {w_largest:.2f} * t_largest
                 + {w_count:.2f} * t_count
                 + {w_agree:.2f} * t_agree )

t_area    = clip( max(PB_total_area_frac, OT_total_area_frac) / {cap_area}, 0, 1 )
t_largest = clip( max(PB_largest_box_frac, OT_largest_box_frac) / {cap_largest}, 0, 1 )
t_count   = 1 - exp( -(n_PB_boxes + n_OT_boxes) / {count_scale} )
t_agree   = 1 if the layer is annotated in both modalities else 0
```

Area fractions are box areas divided by the area of the preprocessed
(cropped) image of the modality, 1096 x 754 pixels for PB and 1660 x 1611
pixels for OT.

## Reasons for the definition

- The area terms take the larger value of the two modalities, so the index
  follows the more strongly annotated image. Agreement between the
  modalities is counted once, through its own term, and not through
  averaging.
- Agreement is defined per layer. The PB and OT boxes of a layer are not
  spatially registered (results/annotation_registration.csv, written by
  scripts/13_annotation_alignment.py), and the two modalities mark
  different phenomena, the state of the powder surface and the light
  emitted by the melt. Overlap between PB and OT boxes is therefore not
  used.
- The caps ({cap_area} of the image area for the total area and
  {cap_largest} for the largest box) and the count scale ({count_scale}
  boxes) are fixed constants in config.yaml. The index of a layer therefore
  does not depend on other layers and can be computed for a single new
  layer.
- A layer without annotation in either modality scores 0.
- The {n_unpaired} unpaired layers are scored from the available modality
  with an agreement term of 0 and are flagged in the column
  `severity_partial`.

## Distribution on this dataset

{distribution}

Share of each weighted term in the index summed over the annotated layers
(area, largest box, box count, agreement): {shares}
"""


def main() -> int:
    cfg = yaml.safe_load(open(REPO / "config.yaml"))
    df = pd.read_csv(REPO / "data" / "processed" / "index.csv")
    for col in ("pb_defect", "ot_defect", "paired"):
        df[col] = df[col].astype(bool)
    out = compute_severity(df, cfg)

    path = REPO / "data" / "processed" / "severity_labels.csv"
    out.to_csv(path, index=False, lineterminator="\n")

    pos = out[out["label_any"] == 1]
    dist = (
        out["severity"].describe(percentiles=[0.25, 0.5, 0.75, 0.9])
        .round(2).to_string()
    )
    w = cfg["severity"]["weights"]
    weighted = pd.DataFrame({
        "area": w["total_area"] * pos["t_area"],
        "largest": w["largest_area"] * pos["t_largest"],
        "count": w["count"] * pos["t_count"],
        "agree": w["agreement"] * pos["t_agree"],
    })
    shares = (weighted.sum() / weighted.sum().sum()).round(3).to_dict()

    md = DEFINITION_TEMPLATE.format(
        w_area=w["total_area"], w_largest=w["largest_area"],
        w_count=w["count"], w_agree=w["agreement"],
        cap_area=cfg["severity"]["caps"]["total_area_frac"],
        cap_largest=cfg["severity"]["caps"]["largest_area_frac"],
        count_scale=cfg["severity"]["count_scale"],
        n_unpaired=int(out["severity_partial"].sum()),
        distribution="```\n" + dist + "\n```",
        shares=", ".join(f"{v:.3f}" for v in shares.values()),
    )
    (REPO / "publication_assets").mkdir(exist_ok=True)
    (REPO / "publication_assets" / "severity_definition.md").write_text(
        md, encoding="utf-8", newline="\n")

    print("===== SEVERITY SUMMARY =====")
    print(f"layers scored: {len(out)}  (partial: {int(out['severity_partial'].sum())})")
    print("severity distribution (all layers):")
    print(dist)
    print("severity distribution (annotated layers only):")
    print(pos["severity"].describe(percentiles=[0.25, 0.5, 0.75, 0.9]).round(2).to_string())
    print("term saturation among annotated layers: "
          f"area {(pos['t_area'] >= 1).mean():.1%}, "
          f"largest {(pos['t_largest'] >= 1).mean():.1%}")
    print("mean weighted contribution shares (annotated):", shares)
    print("wrote", path)
    print("wrote publication_assets/severity_definition.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
