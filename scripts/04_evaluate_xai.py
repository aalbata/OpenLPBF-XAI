#!/usr/bin/env python3
"""Evaluate the explanation maps of the trained models (resumable).

Stages (--stage verify|metrics|baseline|figures|all):

verify   Compose image-to-prediction models (frozen encoder + trained
         weights from results/weights) and check that they reproduce
         the cached-feature predictions used for the reported metrics.
metrics  Per-image saliency metrics against ground-truth boxes, on every
         annotated paired test layer of the modality, for:
         - Grad-CAM on pb_resnet18 / ot_resnet18,
         - attention rollout on fusion_xattn (both modality maps),
         - Integrated Gradients on pb_resnet18 / ot_resnet18,
         - a uniform-saliency reference (analytic floor).
         All methods are therefore scored on the same layers.
         Resumable via results/xai_per_image.csv. Aggregates to
         results/xai_metrics.csv and publication_assets/xai_metrics.csv.
baseline Defect logit of each model at the Integrated Gradients baseline
         (ImageNet mean image) and on the annotated paired test layers;
         writes results/xai_baseline.json.
figures  Deterministically selected qualitative examples (selection rule
         printed and recorded) written as PDFs to
         publication_assets/qualitative_examples/.

Saliency metrics are plausibility measures (agreement with human
annotations), not proofs of causal faithfulness.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.annotations import PREP_DIMS, read_voc  # noqa: E402
from src.data.dataset import PREP_SUBDIRS, prep_root  # noqa: E402
from src.data.preprocessing import (  # noqa: E402
    IMAGENET_MEAN, IMAGENET_STD, load_image_tensor,
)
from src.models.baselines import UnimodalModel  # noqa: E402
from src.models.fusion import CrossAttentionFusion, FusedImageModel  # noqa: E402
from src.xai.attention_rollout import attention_rollout  # noqa: E402
from src.xai.gradcam import GradCAM  # noqa: E402
from src.xai.integrated_gradients import integrated_gradients  # noqa: E402
from src.xai.metrics import boxes_to_mask, saliency_metrics  # noqa: E402

RESULTS = REPO / "results"
ASSETS = REPO / "publication_assets"
PER_IMAGE = RESULTS / "xai_per_image.csv"
IG_STEPS = 64
IMG = 224


# ------------------------------------------------------------------ setup
def load_cfg():
    return yaml.safe_load(open(REPO / "config.yaml"))


def load_index():
    index = pd.read_csv(REPO / "data" / "processed" / "index.csv")
    for c in ("pb_file", "ot_file"):
        index[c] = index[c].fillna("")
    for c in ("paired", "pb_defect", "ot_defect"):
        index[c] = index[c].astype(bool)
    sev = pd.read_csv(REPO / "data" / "processed" / "severity_labels.csv")
    index["severity"] = sev["severity"].values
    return index


def build_models(cfg):
    dev = torch.device("cpu")
    models = {}
    for mod in ("pb", "ot"):
        m = UnimodalModel("resnet18", freeze=True).to(dev).eval()
        state = torch.load(RESULTS / "weights" / f"main_{mod}_resnet18.pt",
                           weights_only=True)
        missing, unexpected = m.load_state_dict(state, strict=False)
        assert not unexpected, f"unexpected keys for {mod}: {unexpected}"
        assert all(k.startswith("backbone.") for k in missing), missing
        models[f"{mod}_resnet18"] = m
    x = cfg["xattn"]
    core = CrossAttentionFusion(512, dim=x["dim"], heads=x["heads"],
                                blocks=x["blocks"], dropout=x["dropout"])
    fm = FusedImageModel(core, freeze=True).to(dev).eval()
    state = torch.load(RESULTS / "weights" / "main_fusion_xattn.pt",
                       weights_only=True)
    fm.fusion.load_state_dict(state)
    models["fusion_xattn"] = fm
    return models


def image_tensor(index, row, mod):
    f = index.at[row, f"{mod}_file"]
    return load_image_tensor(prep_root(REPO) / PREP_SUBDIRS[mod] / f, IMG)


def boxes_for(index, row, mod):
    f = index.at[row, f"{mod}_file"]
    if not f:
        return []
    xml = (prep_root(REPO) / f"{mod.upper()}_annotations" / (f[:-4] + ".xml"))
    if not xml.exists():
        return []
    return read_voc(xml).boxes


# ----------------------------------------------------------------- verify
def verify(cfg, index, models) -> dict:
    """Composed models must reproduce cached-feature predictions."""
    report = {}
    test = index.index[(index["split"] == "test") & index["paired"]].to_numpy()
    sample = test[:16]
    for mod in ("pb", "ot"):
        name = f"{mod}_resnet18"
        cached = np.load(REPO / "data" / "processed" / "cache"
                         / f"resnet18_{mod}_pooled.npy", mmap_mode="r")
        m = models[name]
        diffs = []
        with torch.no_grad():
            for r in sample:
                p_img = torch.sigmoid(m(image_tensor(index, r, mod).unsqueeze(0))[0])
                feat = torch.from_numpy(np.asarray(cached[r], dtype=np.float32))
                p_cache = torch.sigmoid(m.head(feat.unsqueeze(0))[0])
                diffs.append(abs(float(p_img) - float(p_cache)))
        report[name] = max(diffs)
    m = models["fusion_xattn"]
    spb = np.load(REPO / "data" / "processed" / "cache" / "resnet18_pb_spatial.npy",
                  mmap_mode="r")
    sot = np.load(REPO / "data" / "processed" / "cache" / "resnet18_ot_spatial.npy",
                  mmap_mode="r")
    diffs = []
    with torch.no_grad():
        for r in sample:
            p_img = torch.sigmoid(
                m(image_tensor(index, r, "pb").unsqueeze(0),
                  image_tensor(index, r, "ot").unsqueeze(0))[0])
            fpb = torch.from_numpy(np.asarray(spb[r], dtype=np.float32)).unsqueeze(0)
            fot = torch.from_numpy(np.asarray(sot[r], dtype=np.float32)).unsqueeze(0)
            p_cache = torch.sigmoid(m.fusion(fpb, fot)[0])
            diffs.append(abs(float(p_img) - float(p_cache)))
    report["fusion_xattn"] = max(diffs)
    print("===== COMPOSED-MODEL VERIFICATION (max |prob diff|, n=16) =====")
    for k, v in report.items():
        flag = "OK" if v < 0.05 else "WARN"
        print(f"  {k}: {v:.4f} [{flag}]  (fp16 feature cache explains small gaps)")
    pd.Series(report).to_json(RESULTS / "xai_verification.json")
    return report


# ---------------------------------------------------------------- metrics
def eval_metrics(cfg, index, models) -> None:
    test_ann = index.index[
        (index["split"] == "test") & index["paired"] & (index["label_any"] == 1)
    ].to_numpy()

    done = set()
    rows = []
    if PER_IMAGE.exists():
        prev = pd.read_csv(PER_IMAGE)
        rows = prev.to_dict("records")
        done = {(r["model"], r["method"], r["modality"], r["job"], r["counter"])
                for r in rows}
        print(f"[resume] {len(done)} per-image records present", flush=True)

    cams = {mod: GradCAM(models[f"{mod}_resnet18"],
                         models[f"{mod}_resnet18"].backbone.features)
            for mod in ("pb", "ot")}

    def record(model, method, mod, r, sal, prob, extra=None):
        boxes = boxes_for(index, r, mod)
        if not boxes:
            return
        mask = boxes_to_mask(boxes, PREP_DIMS[mod], (IMG, IMG))
        met = saliency_metrics(sal, mask)
        row = {"model": model, "method": method, "modality": mod,
               "job": index.at[r, "job"], "counter": int(index.at[r, "counter"]),
               "severity": float(index.at[r, "severity"]),
               "prob": round(prob, 5), **{k: round(v, 5) for k, v in met.items()}}
        if extra:
            row.update(extra)
        rows.append(row)

    def flush():
        pd.DataFrame(rows).to_csv(PER_IMAGE, index=False, lineterminator="\n")

    n_flush = 0
    for r in test_ann:
        # Grad-CAM + uniform reference, per modality where annotated
        for mod in ("pb", "ot"):
            if not index.at[r, f"{mod}_defect"]:
                continue
            key = (f"{mod}_resnet18", "gradcam", mod, index.at[r, "job"],
                   int(index.at[r, "counter"]))
            if key not in done:
                sal, prob = cams[mod](image_tensor(index, r, mod))
                record(f"{mod}_resnet18", "gradcam", mod, r, sal, prob)
                done.add(key)
            key = ("reference", "uniform", mod, index.at[r, "job"],
                   int(index.at[r, "counter"]))
            if key not in done:
                record("reference", "uniform", mod, r,
                       np.ones((IMG, IMG)), 0.5)
                done.add(key)
        # attention rollout (both maps in one pass, per-modality resume keys)
        jb, ct = index.at[r, "job"], int(index.at[r, "counter"])
        k_pb = ("fusion_xattn", "attention_rollout", "pb", jb, ct)
        k_ot = ("fusion_xattn", "attention_rollout", "ot", jb, ct)
        need_pb = index.at[r, "pb_defect"] and k_pb not in done
        need_ot = index.at[r, "ot_defect"] and k_ot not in done
        if need_pb or need_ot:
            spb, sot, sh_pb, sh_ot, prob = attention_rollout(
                models["fusion_xattn"], image_tensor(index, r, "pb"),
                image_tensor(index, r, "ot"))
            if need_pb:
                record("fusion_xattn", "attention_rollout", "pb", r, spb, prob,
                       {"modality_share": round(sh_pb, 4)})
                done.add(k_pb)
            if need_ot:
                record("fusion_xattn", "attention_rollout", "ot", r, sot, prob,
                       {"modality_share": round(sh_ot, 4)})
                done.add(k_ot)
        # Integrated Gradients, unimodal models
        for mod in ("pb", "ot"):
            if not index.at[r, f"{mod}_defect"]:
                continue
            key = (f"{mod}_resnet18", "integrated_gradients", mod,
                   index.at[r, "job"], int(index.at[r, "counter"]))
            if key not in done:
                sal, gap, prob = integrated_gradients(
                    models[f"{mod}_resnet18"], image_tensor(index, r, mod),
                    steps=IG_STEPS)
                record(f"{mod}_resnet18", "integrated_gradients", mod, r,
                       sal, prob, {"ig_completeness_gap": round(gap, 4)})
                done.add(key)
        # Integrated Gradients is not computed for the fusion model;
        # attention rollout explains it. The defect logit that each model
        # assigns to the baseline image is recorded by --stage baseline.
        n_flush += 1
        if n_flush % 10 == 0:
            flush()
            print(f"  layers processed this pass: {n_flush}", flush=True)
    flush()

    per = pd.DataFrame(rows)
    agg = (per.groupby(["model", "method", "modality"])
           .agg(n=("mass_in_boxes", "size"),
                mass_in_boxes=("mass_in_boxes", "mean"),
                box_area_frac=("box_area_frac", "mean"),
                concentration=("concentration", "mean"),
                pointing_game=("pointing_game", "mean"),
                iou_equal_area=("iou_equal_area", "mean"),
                iou_at_half_max=("iou_at_half_max", "mean"))
           .round(4).reset_index())
    if "ig_completeness_gap" in per:
        gaps = (per.dropna(subset=["ig_completeness_gap"])
                if per["ig_completeness_gap"].notna().any() else None)
        if gaps is not None and len(gaps):
            g = gaps.groupby(["model"])["ig_completeness_gap"].mean().round(4)
            print("IG mean completeness gap by model:", g.to_dict())
    agg.to_csv(RESULTS / "xai_metrics.csv", index=False, lineterminator="\n")
    agg.to_csv(ASSETS / "xai_metrics.csv", index=False, lineterminator="\n")
    print("===== XAI SUMMARY =====")
    print(agg.to_string(index=False))
    print("wrote results/xai_metrics.csv and publication_assets/xai_metrics.csv")
    print("=======================")


# --------------------------------------------------------------- baseline
def baseline_logits(cfg, index, models) -> dict:
    """Defect logit at the Integrated Gradients baseline and on the test layers.

    The baseline is the ImageNet mean image (zeros after normalization). For each
    model the logit of the baseline is compared with the logits of the annotated
    paired test layers: when the two are close, the change of the logit along the
    path, which the attributions must sum to, is small.
    """
    test_ann = index.index[
        (index["split"] == "test") & index["paired"] & (index["label_any"] == 1)
    ].to_numpy()
    zero = torch.zeros(3, IMG, IMG)
    out = {}
    with torch.no_grad():
        for mod in ("pb", "ot"):
            m = models[f"{mod}_resnet18"]
            b = float(m(zero.unsqueeze(0))[0])
            rows = [r for r in test_ann if index.at[r, f"{mod}_defect"]]
            lg = np.array([float(m(image_tensor(index, r, mod).unsqueeze(0))[0]) for r in rows])
            out[f"{mod}_resnet18"] = {"baseline_logit": round(b, 4), "n_layers": len(rows),
                                     "median_logit": round(float(np.median(lg)), 4),
                                     "share_within_1": round(float(np.mean(np.abs(lg - b) < 1)), 4)}
        m = models["fusion_xattn"]
        b = float(m(zero.unsqueeze(0), zero.unsqueeze(0))[0])
        lg = np.array([float(m(image_tensor(index, r, "pb").unsqueeze(0),
                                 image_tensor(index, r, "ot").unsqueeze(0))[0]) for r in test_ann])
        out["fusion_xattn"] = {"baseline_logit": round(b, 4), "n_layers": len(test_ann),
                               "median_logit": round(float(np.median(lg)), 4),
                               "share_within_1": round(float(np.mean(np.abs(lg - b) < 1)), 4)}
    (RESULTS / "xai_baseline.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print("===== LOGIT AT THE INTEGRATED GRADIENTS BASELINE =====")
    for k, v in out.items():
        print(f"  {k}: {v}")
    return out


# ---------------------------------------------------------------- figures
def denorm(x: torch.Tensor) -> np.ndarray:
    arr = x.numpy().transpose(1, 2, 0)
    return np.clip(arr * IMAGENET_STD + IMAGENET_MEAN, 0, 1)


FIG_STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 7, "axes.titlesize": 7, "pdf.fonttype": 42,
}
MAP_TITLES = ["Image and annotation boxes", "Grad-CAM", "Integrated Gradients",
              "Attention rollout"]


SAL_CMAP, SAL_ALPHA = "inferno", 0.45


def overlay(ax, img, sal, boxes, src_wh):
    """Image with the annotation boxes and, if given, a saliency map scaled to its own maximum."""
    ax.imshow(img)
    if sal is not None:
        top = float(sal.max())
        ax.imshow(sal / top if top > 0 else sal, cmap=SAL_CMAP, alpha=SAL_ALPHA,
                  vmin=0.0, vmax=1.0)
    W, H = src_wh
    for (x1, y1, x2, y2) in boxes:
        ax.add_patch(mpatches.Rectangle(
            (x1 * IMG / W, y1 * IMG / H), (x2 - x1) * IMG / W,
            (y2 - y1) * IMG / H, fill=False, edgecolor="lime", linewidth=0.8, zorder=5))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)


def score_text(p: float) -> str:
    """Defect score of the explained model, without showing a rounded 0 or 1."""
    if p >= 0.9995:
        return "score > 0.999"
    if p < 0.0005:
        return "score < 0.001"
    return f"score {p:.3f}"


def colorbar(fig, rect) -> None:
    """Shared scale of the saliency overlays, each map scaled to its own maximum."""
    cax = fig.add_axes(rect)
    sm = plt.cm.ScalarMappable(cmap=SAL_CMAP, norm=plt.Normalize(0.0, 1.0))
    cb = fig.colorbar(sm, cax=cax, ticks=[0, 0.5, 1])
    cb.set_label("Saliency / map maximum", fontsize=6.5, labelpad=2)
    cb.ax.tick_params(labelsize=6, width=0.4, length=2)
    cb.outline.set_linewidth(0.4)


def draw_example(axes, ex, titles: bool) -> None:
    """One row: the image with its boxes, then Grad-CAM, IG and rollout overlays."""
    maps = [None, ex["cam"], ex["ig"], ex["roll"]]
    notes = ["", f"{score_text(ex['p_single'])}, {ex['mod'].upper()} ResNet-18",
             f"{score_text(ex['p_single'])}, {ex['mod'].upper()} ResNet-18",
             f"{score_text(ex['p_fus'])}, cross-attention"]
    for k, ax in enumerate(axes):
        overlay(ax, ex["img"], maps[k], ex["boxes"], PREP_DIMS[ex["mod"]])
        if titles:
            ax.set_title(MAP_TITLES[k], fontsize=7, pad=3)
        ax.set_xlabel(notes[k], fontsize=6.5, labelpad=2)
    axes[0].set_ylabel(f"{ex['mod'].upper()} image, job {ex['job_no']}\n"
                       f"layer {ex['counter']}, severity {ex['severity']:.1f}",
                       fontsize=6.5, labelpad=3)


def figures(cfg, index, models) -> None:
    plt.rcParams.update(FIG_STYLE)
    out = ASSETS / "qualitative_examples"
    out.mkdir(parents=True, exist_ok=True)
    per = pd.read_csv(PER_IMAGE)
    gc_pb = per[(per.model == "pb_resnet18") & (per.method == "gradcam")]
    merged = gc_pb.merge(
        index.reset_index()[["index", "job", "counter"]], on=["job", "counter"])

    # Deterministic selection rule:
    #  correct high/mid/median-severity PB layers at severity quantiles
    #  0.95/0.75/0.50, the highest-severity false negative, one OT example
    #  at the OT severity 0.9 quantile, the first clean layer of the test split.
    correct = merged[(merged.prob >= 0.5)].sort_values("severity")
    picks = []
    for q, tag in [(0.95, "pb_high"), (0.75, "pb_mid"), (0.50, "pb_median")]:
        row = correct.iloc[min(int(q * (len(correct) - 1)), len(correct) - 1)]
        picks.append((int(row["index"]), tag))
    fn = merged[merged.prob < 0.5].sort_values("severity")
    if len(fn):
        picks.append((int(fn.iloc[-1]["index"]), "pb_false_negative"))
    gc_ot = per[(per.model == "ot_resnet18") & (per.method == "gradcam")].merge(
        index.reset_index()[["index", "job", "counter"]], on=["job", "counter"])
    ot_sorted = gc_ot.sort_values("severity")
    picks.append((int(ot_sorted.iloc[int(0.9 * (len(ot_sorted) - 1))]["index"]),
                  "ot_high"))
    clean = index.index[(index["split"] == "test") & index["paired"]
                        & (index["label_any"] == 0)].to_numpy()
    picks.append((int(clean[0]), "clean_layer"))

    cams = {mod: GradCAM(models[f"{mod}_resnet18"],
                         models[f"{mod}_resnet18"].backbone.features)
            for mod in ("pb", "ot")}
    jobs = sorted(index["job"].unique())
    examples, records = {}, []
    for r, tag in picks:
        mod = "ot" if tag.startswith("ot") else "pb"
        x = image_tensor(index, r, mod)
        cam, p_cam = cams[mod](x)
        sal_ig, gap, _ = integrated_gradients(models[f"{mod}_resnet18"], x,
                                              steps=IG_STEPS)
        spb, sot, sh_pb, sh_ot, p_fus = attention_rollout(
            models["fusion_xattn"], image_tensor(index, r, "pb"),
            image_tensor(index, r, "ot"))
        ex = {"mod": mod, "img": denorm(x), "boxes": boxes_for(index, r, mod),
              "cam": cam, "ig": sal_ig / max(sal_ig.max(), 1e-9),
              "roll": spb if mod == "pb" else sot, "p_single": p_cam, "p_fus": p_fus,
              "job_no": jobs.index(index.at[r, "job"]) + 1,
              "counter": int(index.at[r, "counter"]),
              "severity": float(index.at[r, "severity"])}
        examples[tag] = ex
        records.append({"example": tag, "job": index.at[r, "job"], "counter": ex["counter"],
                        "severity": round(ex["severity"], 3), "modality": mod,
                        "prob_single_sensor": round(p_cam, 4), "prob_cross_attention":
                        round(p_fus, 4), "rollout_share_pb": round(sh_pb, 4),
                        "rollout_share_ot": round(sh_ot, 4), "ig_completeness_gap": round(gap, 4)})
        fig, axes = plt.subplots(1, 4, figsize=(6.47, 1.95))
        draw_example(axes, ex, titles=True)
        fig.subplots_adjust(left=0.07, right=0.91, top=0.88, bottom=0.1, wspace=0.06)
        colorbar(fig, [0.925, 0.16, 0.012, 0.66])
        f = out / f"xai_{tag}.pdf"
        fig.savefig(f, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)
        print("  wrote", f.name, flush=True)
    pd.DataFrame(records).to_csv(out / "selection.csv", index=False, lineterminator="\n")

    # main-text figure: the high-severity PB and OT examples
    fig, axes = plt.subplots(2, 4, figsize=(6.47, 3.75))
    draw_example(axes[0], examples["pb_high"], titles=True)
    draw_example(axes[1], examples["ot_high"], titles=False)
    fig.subplots_adjust(left=0.07, right=0.91, top=0.94, bottom=0.06, wspace=0.06, hspace=0.2)
    colorbar(fig, [0.925, 0.25, 0.012, 0.5])
    f = ASSETS / "figures" / "xai_example.pdf"
    fig.savefig(f, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"{len(picks)} qualitative figures in {out}; main-text example in {f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["verify", "metrics", "baseline", "figures", "all"],
                    default="all")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch CPU threads (default: threads in config.yaml)")
    args = ap.parse_args()
    cfg = load_cfg()
    torch.set_num_threads(args.threads if args.threads > 0 else int(cfg["threads"]))
    index = load_index()
    models = build_models(cfg)
    if args.stage in ("verify", "all"):
        verify(cfg, index, models)
    if args.stage in ("metrics", "all"):
        eval_metrics(cfg, index, models)
    if args.stage in ("baseline", "all"):
        baseline_logits(cfg, index, models)
    if args.stage in ("figures", "all"):
        figures(cfg, index, models)
    return 0


if __name__ == "__main__":
    sys.exit(main())
