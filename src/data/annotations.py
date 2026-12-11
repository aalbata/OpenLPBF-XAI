"""Pascal VOC (LabelImg) annotation handling for the LPBF dataset.

The preprocessed annotation files keep the dimensions of the original images
in their <size> tag, while their box coordinates refer to the cropped frame.
The caller therefore supplies the true dimensions of the cropped images
(see scripts/01_audit_dataset.py).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

# True dimensions of the preprocessed (cropped) images, verified in the audit.
PREP_DIMS = {"pb": (1096, 754), "ot": (1660, 1611)}


@dataclass
class ImageAnnotation:
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)

    @property
    def n_boxes(self) -> int:
        return len(self.boxes)

    def geometry(self, width: int, height: int) -> dict:
        """Per-image geometric summary in units of image-area fraction."""
        area = float(width * height)
        fracs = []
        for (x1, y1, x2, y2) in self.boxes:
            w, h = max(x2 - x1, 0), max(y2 - y1, 0)
            if w > 0 and h > 0:
                fracs.append(w * h / area)
        return {
            "n_boxes": len(fracs),
            "total_area_frac": sum(fracs),
            "largest_area_frac": max(fracs) if fracs else 0.0,
        }


def read_voc(path: Path) -> ImageAnnotation:
    root = ET.parse(path).getroot()
    ann = ImageAnnotation()
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        ann.boxes.append(
            tuple(
                int(round(float(b.findtext(t))))
                for t in ("xmin", "ymin", "xmax", "ymax")
            )
        )
        ann.classes.append(obj.findtext("name"))
    return ann
