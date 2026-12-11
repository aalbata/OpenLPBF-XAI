#!/usr/bin/env python3
"""Audit the raw LPBF dataset (Zenodo 14996806) after extraction.

Produces:
  results/dataset_audit.json          full machine-readable audit
  publication_assets/dataset_summary.csv  summary counts of the dataset
and prints a terminal block starting with ``===== DATASET AUDIT SUMMARY =====``.

The counts and sizes reported here are derived from the files on disk. The
notes on the classification subset and on the file names are fixed text
that records observations made when the dataset was inspected.

An image counts as annotated when its annotation file holds at least one
box of positive area. Annotation files without such a box are listed in the
audit under ``annotation_files_without_boxes``.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.data.naming import parse_ot, parse_pb  # noqa: E402

RAW = REPO / "data" / "raw"
ORIG = RAW / "Original Images and Manual Labels" / "Original Images and manual labels"
PREP = RAW / "Preprocessed Data" / "Preprocessed Data for Object Detection"
CROP = RAW / "Croped Defects and Classification" / "Croped Defects"

DIRS = {
    "orig_pb_img": ORIG / "PB",
    "orig_pb_xml": ORIG / "PB_label",
    "orig_ot_img": ORIG / "OT",
    "orig_ot_xml": ORIG / "OT_label",
    "prep_pb_img": PREP / "PB_images",
    "prep_pb_xml": PREP / "PB_annotations",
    "prep_ot_img": PREP / "OT_images",
    "prep_ot_xml": PREP / "OT_annotations",
    "crop_pb_def": CROP / "PB" / "Defects",
    "crop_pb_good": CROP / "PB" / "Good",
    "crop_ot_def": CROP / "OT" / "Defects",
    "crop_ot_good": CROP / "OT" / "Good",
}


def listdir(p: Path) -> list[str]:
    return sorted(f.name for f in p.iterdir() if f.is_file())


def image_size_census(folder: Path) -> dict:
    sizes = Counter()
    modes = Counter()
    for f in listdir(folder):
        with Image.open(folder / f) as im:
            sizes[f"{im.size[0]}x{im.size[1]}"] += 1
            modes[im.mode] += 1
    return {"n": sum(sizes.values()), "sizes": dict(sizes), "modes": dict(modes)}


def parse_xml(path: Path) -> dict:
    root = ET.parse(path).getroot()
    size = root.find("size")
    boxes, names = [], []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        boxes.append(
            tuple(
                int(round(float(b.findtext(t))))
                for t in ("xmin", "ymin", "xmax", "ymax")
            )
        )
        names.append(obj.findtext("name"))
    return {
        "size_tag": (
            (int(size.findtext("width")), int(size.findtext("height")))
            if size is not None
            else None
        ),
        "boxes": boxes,
        "names": names,
    }


def annotated_stems(xml_dir: Path) -> tuple[set[str], list[str]]:
    """File stems whose annotation file holds at least one box of positive
    area, and the names of the annotation files that hold none."""
    with_box, without_box = set(), []
    for f in listdir(xml_dir):
        boxes = parse_xml(xml_dir / f)["boxes"]
        if any(x2 > x1 and y2 > y1 for (x1, y1, x2, y2) in boxes):
            with_box.add(f[:-4])
        else:
            without_box.append(f)
    return with_box, without_box


def audit_annotations(xml_dir: Path, img_dims: dict[str, tuple[int, int]]) -> dict:
    """Census of one annotation folder against the matching image folder."""
    classes = Counter()
    boxes_per_img = Counter()
    per_box_frac, per_img_frac = [], []
    n_boxes = n_oob = n_degen = n_stale_size = 0
    xml_without_image = []
    for f in listdir(xml_dir):
        rec = parse_xml(xml_dir / f)
        stem = f[:-4]
        dims = img_dims.get(stem)
        if dims is None:
            xml_without_image.append(f)
            continue
        w, h = dims
        if rec["size_tag"] is not None and rec["size_tag"] != (w, h):
            n_stale_size += 1
        classes.update(rec["names"])
        boxes_per_img[len(rec["boxes"])] += 1
        tot = 0.0
        for (x1, y1, x2, y2) in rec["boxes"]:
            n_boxes += 1
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0:
                n_degen += 1
                continue
            if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
                n_oob += 1
            frac = (bw * bh) / (w * h)
            per_box_frac.append(frac)
            tot += frac
        per_img_frac.append(tot)

    def stats(v):
        if not v:
            return None
        return {
            "min": round(min(v), 5),
            "median": round(statistics.median(v), 5),
            "mean": round(statistics.fmean(v), 5),
            "max": round(max(v), 5),
        }

    return {
        "n_xml": sum(boxes_per_img.values()) + len(xml_without_image),
        "n_boxes": n_boxes,
        "classes": dict(classes),
        "boxes_per_image_hist": dict(sorted(boxes_per_img.items())),
        "box_area_fraction": stats(per_box_frac),
        "image_total_area_fraction": stats(per_img_frac),
        "out_of_bounds_boxes": n_oob,
        "degenerate_boxes": n_degen,
        "stale_size_tags": n_stale_size,
        "xml_without_image": xml_without_image,
    }


def modal_offset(orig_dir: Path, prep_dir: Path) -> dict:
    """The preprocessed set is a fixed crop; boxes should be translated by a
    constant (dx, dy). Estimate the modal offset and count violations."""
    offsets = Counter()
    per_file = {}
    for f in sorted(set(listdir(orig_dir)) & set(listdir(prep_dir))):
        bo = parse_xml(orig_dir / f)["boxes"]
        bp = parse_xml(prep_dir / f)["boxes"]
        if bo and bp:
            dx, dy = bo[0][0] - bp[0][0], bo[0][1] - bp[0][1]
            offsets[(dx, dy)] += 1
            per_file[f] = (dx, dy, len(bo), len(bp))
        else:
            per_file[f] = (None, None, len(bo), len(bp))
    (mdx, mdy), _ = offsets.most_common(1)[0]
    violations = [
        f
        for f, (dx, dy, nb_o, nb_p) in per_file.items()
        if nb_o != nb_p or (dx is not None and (dx, dy) != (mdx, mdy))
    ]
    return {
        "modal_offset_xy": [mdx, mdy],
        "n_files_checked": len(per_file),
        "n_violations": len(violations),
        "violation_files": violations[:20],
    }


def main() -> int:
    missing = [str(p) for p in DIRS.values() if not p.exists()]
    if missing:
        print("Missing folders (run scripts/00_download_zenodo.py first):")
        for m in missing:
            print("  ", m)
        return 1

    audit: dict = {}

    # Zenodo provenance
    rec_path = RAW / "zenodo_record.json"
    if rec_path.exists():
        rec = json.loads(rec_path.read_text())
        audit["zenodo"] = {
            "doi": rec.get("doi"),
            "publication_date": rec["metadata"].get("publication_date"),
            "license": rec["metadata"].get("license", {}).get("id"),
            "creators": [c["name"] for c in rec["metadata"].get("creators", [])],
            "files": {
                f["key"]: {"size": f["size"], "checksum": f["checksum"]}
                for f in rec.get("files", [])
            },
        }

    # File inventory
    audit["file_counts"] = {k: len(listdir(p)) for k, p in DIRS.items()}
    audit["total_files"] = sum(audit["file_counts"].values())

    # Image dimensions (full census of the four main image folders)
    dims_census = {}
    img_dims: dict[str, dict[str, tuple[int, int]]] = {}
    for key in ("orig_pb_img", "orig_ot_img", "prep_pb_img", "prep_ot_img"):
        folder = DIRS[key]
        census = Counter()
        modes = Counter()
        dmap = {}
        for f in listdir(folder):
            with Image.open(folder / f) as im:
                census[f"{im.size[0]}x{im.size[1]}"] += 1
                modes[im.mode] += 1
                dmap[f.rsplit(".", 1)[0]] = im.size
        dims_census[key] = {"sizes": dict(census), "modes": dict(modes)}
        img_dims[key] = dmap
    audit["image_dimensions"] = dims_census

    # File name parsing and per-job structure (from the original image folders)
    pb_names, pb_unparsed = [], []
    for f in listdir(DIRS["orig_pb_img"]):
        n = parse_pb(f)
        (pb_names if n else pb_unparsed).append(n or f)
    ot_names, ot_unparsed = [], []
    for f in listdir(DIRS["orig_ot_img"]):
        n = parse_ot(f)
        (ot_names if n else ot_unparsed).append(n or f)
    audit["unparsed_filenames"] = {"pb": pb_unparsed, "ot": ot_unparsed}

    pb_by_job = defaultdict(list)
    for n in pb_names:
        pb_by_job[n.job].append(n)
    ot_by_job = defaultdict(list)
    for n in ot_names:
        ot_by_job[n.job].append(n)

    # Annotated images: at least one box of positive area. The original and
    # the cropped annotation sets must agree on which images these are.
    pb_lab, pb_no_box = annotated_stems(DIRS["orig_pb_xml"])
    ot_lab, ot_no_box = annotated_stems(DIRS["orig_ot_xml"])
    assert (pb_lab, pb_no_box) == annotated_stems(DIRS["prep_pb_xml"])
    assert (ot_lab, ot_no_box) == annotated_stems(DIRS["prep_ot_xml"])
    audit["annotation_files_without_boxes"] = {"pb": pb_no_box, "ot": ot_no_box}
    pb_lab_counters = defaultdict(set)
    for f in pb_lab:
        n = parse_pb(f + ".jpg")
        if n:
            pb_lab_counters[n.job].add(n.counter)
    ot_lab_counters = defaultdict(set)
    for f in ot_lab:
        n = parse_ot(f + ".jpg")
        if n:
            ot_lab_counters[n.job].add(n.counter)

    jobs = {}
    pairing_totals = Counter()
    for job in sorted(set(pb_by_job) | set(ot_by_job)):
        pbs = sorted(pb_by_job[job], key=lambda n: n.counter)
        ots = sorted(ot_by_job[job], key=lambda n: n.counter)
        pb_counters = {n.counter for n in pbs}
        ot_counters = {n.counter for n in ots}
        shared = pb_counters & ot_counters
        dts = [
            round(b.timestamp - a.timestamp, 1)
            for a, b in zip(pbs, pbs[1:])
            if b.counter == a.counter + 1
        ]
        zs = [n.z_mm for n in ots]
        zsteps = Counter(
            round(b.z_mm - a.z_mm, 3)
            for a, b in zip(ots, ots[1:])
            if b.counter == a.counter + 1
        )
        both = shared & pb_lab_counters[job] & ot_lab_counters[job]
        pb_only = shared & pb_lab_counters[job] - ot_lab_counters[job]
        ot_only = shared & ot_lab_counters[job] - pb_lab_counters[job]
        none = shared - pb_lab_counters[job] - ot_lab_counters[job]
        pairing_totals.update(
            {
                "paired": len(shared),
                "both_labeled": len(both),
                "pb_only_labeled": len(pb_only),
                "ot_only_labeled": len(ot_only),
                "none_labeled": len(none),
                "pb_unpaired": len(pb_counters - ot_counters),
                "ot_unpaired": len(ot_counters - pb_counters),
            }
        )
        jobs[job] = {
            "pb_images": len(pbs),
            "ot_images": len(ots),
            "pb_counter_range": [pbs[0].counter, pbs[-1].counter] if pbs else None,
            "ot_counter_range": [ots[0].counter, ots[-1].counter] if ots else None,
            "pb_counter_gaps": (
                pbs[-1].counter - pbs[0].counter + 1 - len(pbs) if pbs else None
            ),
            "ot_counter_gaps": (
                ots[-1].counter - ots[0].counter + 1 - len(ots) if ots else None
            ),
            "ot_z_range_mm": [min(zs), max(zs)] if zs else None,
            "ot_z_steps_mm": {str(k): v for k, v in sorted(zsteps.items())},
            "pb_interframe_seconds_median": (
                round(statistics.median(dts), 1) if dts else None
            ),
            "paired_layers_same_counter": len(shared),
            "labeled": {
                "pb": len(pb_lab_counters[job]),
                "ot": len(ot_lab_counters[job]),
                "both": len(both),
                "pb_only": len(pb_only),
                "ot_only": len(ot_only),
                "neither": len(none),
            },
        }
    audit["build_jobs"] = jobs
    audit["pairing_totals"] = dict(pairing_totals)

    # Annotation censuses (orig uses orig dims, prep uses prep dims)
    audit["annotations"] = {
        "orig_pb": audit_annotations(DIRS["orig_pb_xml"], img_dims["orig_pb_img"]),
        "orig_ot": audit_annotations(DIRS["orig_ot_xml"], img_dims["orig_ot_img"]),
        "prep_pb": audit_annotations(DIRS["prep_pb_xml"], img_dims["prep_pb_img"]),
        "prep_ot": audit_annotations(DIRS["prep_ot_xml"], img_dims["prep_ot_img"]),
    }

    # Original -> preprocessed crop offsets
    audit["prep_crop_offsets"] = {
        "pb": modal_offset(DIRS["orig_pb_xml"], DIRS["prep_pb_xml"]),
        "ot": modal_offset(DIRS["orig_ot_xml"], DIRS["prep_ot_xml"]),
    }

    # Defect / non-defect balance at image level (annotation presence)
    n_pb, n_ot = len(pb_names) + len(pb_unparsed), len(ot_names) + len(ot_unparsed)
    audit["image_level_balance"] = {
        "pb": {
            "total": n_pb,
            "annotation_files": len(pb_lab) + len(pb_no_box),
            "defective": len(pb_lab),
            "non_defective": n_pb - len(pb_lab),
            "defective_frac": round(len(pb_lab) / n_pb, 4),
        },
        "ot": {
            "total": n_ot,
            "annotation_files": len(ot_lab) + len(ot_no_box),
            "defective": len(ot_lab),
            "non_defective": n_ot - len(ot_lab),
            "defective_frac": round(len(ot_lab) / n_ot, 4),
        },
    }

    # Classification crop set
    audit["classification_crops"] = {
        "pb_defects": audit["file_counts"]["crop_pb_def"],
        "pb_good": audit["file_counts"]["crop_pb_good"],
        "ot_defects": audit["file_counts"]["crop_ot_def"],
        "ot_good": audit["file_counts"]["crop_ot_good"],
        "note": (
            "'Defects' are variable-size defect-centered crops of annotated "
            "frames; 'Good' are the full un-annotated frames at native "
            "resolution. Image size therefore correlates with the class "
            "label; this set is not used for the main study."
        ),
    }

    audit["splits_provided_by_authors"] = False

    audit["inconsistencies"] = [
        "2 PB filenames omit fractional seconds in the timestamp "
        "(handled by the parser).",
        "Preprocessed annotation XMLs keep the original image size in their "
        "<size> tag while their box coordinates are in the cropped frame "
        f"(PB {audit['annotations']['prep_pb']['stale_size_tags']}, "
        f"OT {audit['annotations']['prep_ot']['stale_size_tags']} stale tags).",
        "Preprocessed boxes are original boxes translated by a constant crop "
        f"offset: PB {audit['prep_crop_offsets']['pb']['modal_offset_xy']}, "
        f"OT {audit['prep_crop_offsets']['ot']['modal_offset_xy']}; "
        f"{audit['prep_crop_offsets']['pb']['n_violations']} PB and "
        f"{audit['prep_crop_offsets']['ot']['n_violations']} OT files deviate.",
        "Box totals differ by one between original and preprocessed PB sets "
        f"({audit['annotations']['orig_pb']['n_boxes']} vs "
        f"{audit['annotations']['prep_pb']['n_boxes']}).",
        f"{len(pb_no_box)} PB and {len(ot_no_box)} OT annotation files hold no "
        "box of positive area; their images count as not annotated.",
        "Zenodo description mentions PB capture before and after each "
        "layer's exposure, but the published export contains exactly one PB "
        "frame per layer counter at a near-constant cadence; no "
        "pre/post-exposure pairs exist in the released data.",
    ]

    # ---- write outputs -------------------------------------------------
    (REPO / "results").mkdir(exist_ok=True)
    (REPO / "publication_assets").mkdir(exist_ok=True)
    with open(REPO / "results" / "dataset_audit.json", "w", newline="\n") as f:
        json.dump(audit, f, indent=2)

    ann = audit["annotations"]
    bal = audit["image_level_balance"]
    pt = audit["pairing_totals"]

    def only_size(key: str) -> str:
        sizes = dims_census[key]["sizes"]
        assert len(sizes) == 1, (key, sizes)
        return next(iter(sizes))

    rows = [
        ("zenodo_doi", audit.get("zenodo", {}).get("doi", "")),
        ("license", audit.get("zenodo", {}).get("license", "")),
        ("build_jobs", len(jobs)),
        ("pb_images_total", bal["pb"]["total"]),
        ("ot_images_total", bal["ot"]["total"]),
        ("pb_resolution_original", only_size("orig_pb_img")),
        ("ot_resolution_original", only_size("orig_ot_img")),
        ("pb_resolution_preprocessed_crop", only_size("prep_pb_img")),
        ("ot_resolution_preprocessed_crop", only_size("prep_ot_img")),
        ("pb_annotation_files", bal["pb"]["annotation_files"]),
        ("ot_annotation_files", bal["ot"]["annotation_files"]),
        ("pb_annotated_images", bal["pb"]["defective"]),
        ("pb_non_annotated_images", bal["pb"]["non_defective"]),
        ("ot_annotated_images", bal["ot"]["defective"]),
        ("ot_non_annotated_images", bal["ot"]["non_defective"]),
        ("pb_boxes_total", ann["orig_pb"]["n_boxes"]),
        ("ot_boxes_total", ann["orig_ot"]["n_boxes"]),
        ("pb_annotation_classes", ";".join(ann["orig_pb"]["classes"])),
        ("ot_annotation_classes", ";".join(ann["orig_ot"]["classes"])),
        ("paired_layers_same_counter", pt["paired"]),
        ("paired_both_labeled", pt["both_labeled"]),
        ("paired_pb_only_labeled", pt["pb_only_labeled"]),
        ("paired_ot_only_labeled", pt["ot_only_labeled"]),
        ("paired_neither_labeled", pt["none_labeled"]),
        ("pb_images_without_ot_partner", pt["pb_unpaired"]),
        ("ot_images_without_pb_partner", pt["ot_unpaired"]),
        ("official_train_val_test_split", "none provided"),
    ]
    with open(REPO / "publication_assets" / "dataset_summary.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item", "value"])
        w.writerows(rows)

    # ---- terminal summary ----------------------------------------------
    print("===== DATASET AUDIT SUMMARY =====")
    z = audit.get("zenodo", {})
    print(f"Zenodo DOI {z.get('doi')}  ({z.get('publication_date')}, {z.get('license')})")
    print(f"Total files inventoried: {audit['total_files']}")
    print(f"Build jobs: {len(jobs)}")
    for job, j in jobs.items():
        print(
            f"  {job}: PB {j['pb_images']} (counters "
            f"{j['pb_counter_range'][0]}..{j['pb_counter_range'][1]}, "
            f"gaps {j['pb_counter_gaps']}), OT {j['ot_images']} "
            f"(z {j['ot_z_range_mm'][0]:.2f}..{j['ot_z_range_mm'][1]:.2f} mm), "
            f"median PB cadence {j['pb_interframe_seconds_median']} s, "
            f"paired {j['paired_layers_same_counter']}"
        )
    print(
        f"Images: PB {bal['pb']['total']} "
        f"({bal['pb']['defective']} annotated / {bal['pb']['non_defective']} clean), "
        f"OT {bal['ot']['total']} "
        f"({bal['ot']['defective']} annotated / {bal['ot']['non_defective']} clean)"
    )
    print(
        f"Boxes: PB {ann['orig_pb']['n_boxes']} (classes {ann['orig_pb']['classes']}), "
        f"OT {ann['orig_ot']['n_boxes']} (classes {ann['orig_ot']['classes']})"
    )
    print(
        f"Layer pairing at same counter: {pt['paired']} pairs | "
        f"both labeled {pt['both_labeled']}, PB-only {pt['pb_only_labeled']}, "
        f"OT-only {pt['ot_only_labeled']}, neither {pt['none_labeled']} | "
        f"unpaired PB {pt['pb_unpaired']}, OT {pt['ot_unpaired']}"
    )
    print(
        "Classification crops: PB "
        f"{audit['classification_crops']['pb_defects']}/"
        f"{audit['classification_crops']['pb_good']} (def/good), OT "
        f"{audit['classification_crops']['ot_defects']}/"
        f"{audit['classification_crops']['ot_good']}"
    )
    print("Official split: NONE provided by dataset authors")
    print("Inconsistencies:")
    for s in audit["inconsistencies"]:
        print("  -", s)
    print("Saved: results/dataset_audit.json, publication_assets/dataset_summary.csv")
    print("=================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
