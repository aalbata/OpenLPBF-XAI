#!/usr/bin/env python3
"""Generate the manuscript figures (vector PDF) from the data and results files.

Output in publication_assets/figures/:

  pipeline.pdf          study overview (flowchart)
  severity.pdf          severity index by annotated modality and term shares
  splits.pdf            split configuration 1 with buffers, per build job
  comparisons.pdf       paired differences, fusion minus PB-only ResNet-18, per configuration
  transfer.pdf          leave-one-job-out results and threshold reset
  severity_scatter.pdf  predicted against annotation-derived severity

The explanation example (xai_example.pdf) is drawn from the images by
scripts/04_evaluate_xai.py. Every figure is drawn at the text width of the
manuscript (6.47 in) so that its fonts appear at their stated size.

usage: python scripts/06_make_figures.py [figure ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.path import Path as MPath

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "publication_assets" / "figures"
RESULTS = REPO / "results"
WIDTH = 6.47  # text width of the manuscript in inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 0.9,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.dpi": 300,
})

# one color per sensor group, used in every figure: navy (PB), rust (OT) and teal (fusion);
# neutral gray for reference lines and bars that belong to no group
PB, OT, FUS, GRAY = "#1F3A5F", "#B7410E", "#1B7F79", "#7F7F7F"
# one color per split role: slate (training), ochre (validation), burgundy (test), and a
# light gray for the buffer layers
SPLIT_COLOR = {"train": "#708090", "val": "#CC7722", "test": "#800020", "buffer": "#D9D9D9"}
MODELS = ["pb_resnet18", "ot_resnet18", "pb_effb0", "ot_effb0",
          "fusion_early", "fusion_late", "fusion_xattn"]
LABEL = {"pb_resnet18": "PB\nResNet-18", "ot_resnet18": "OT\nResNet-18",
         "pb_effb0": "PB\nEffNet-B0", "ot_effb0": "OT\nEffNet-B0",
         "fusion_early": "Early\nfusion", "fusion_late": "Late\nfusion",
         "fusion_xattn": "Cross-\nattention"}
COLOR = {m: PB if m.startswith("pb") else OT if m.startswith("ot") else FUS for m in MODELS}


def cfg() -> dict:
    return yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))


def load_index() -> pd.DataFrame:
    index = pd.read_csv(REPO / "data" / "processed" / "index.csv")
    for c in ("paired", "pb_defect", "ot_defect"):
        index[c] = index[c].astype(bool)
    return index


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("wrote publication_assets/figures/" + name)


def panel(ax, letter: str, x: float = -0.12, y: float = 1.04) -> None:
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="left", va="bottom", fontsize=8)


# ------------------------------------------------------------- flowchart shapes
SHAPE = {  # role: (fill, border); one flat color per role
    "terminal": ("#F8D5E6", "#C0558E"),
    "process": ("#B8E3DA", "#3F8F80"),
    "alternative": ("#C6E0FF", "#4A86D6"),
    "secondary": ("#D6D3F2", "#6C66B8"),
    "display": ("#FFD9B0", "#E07B1A"),
    "io": ("#FFF2B3", "#D6B03A"),
    "document": ("#E6D5EE", "#8A63A3"),
}


def _flat_fill(ax, patch, role: str) -> None:
    fill, border = SHAPE[role]
    patch.set_facecolor(fill)
    patch.set_edgecolor(border)
    patch.set_linewidth(0.6)
    ax.add_patch(patch)


def node(ax, role: str, x: float, y: float, w: float, h: float, text: str) -> dict:
    """Draw a flowchart shape with its lower left corner at (x, y), sizes in inches."""
    if role == "process":
        verts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        patch = mp.Polygon(verts, closed=True, fc="none", ec="none")
    elif role == "alternative":  # stadium
        patch = mp.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}",
                                  fc="none", ec="none")
    elif role == "terminal":
        patch = mp.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h / 4}",
                                  fc="none", ec="none")
    elif role == "io":  # parallelogram
        s = 0.18 * h
        verts = [(x + s, y + h), (x + w, y + h), (x + w - s, y), (x, y)]
        patch = mp.Polygon(verts, closed=True, fc="none", ec="none")
    elif role == "secondary":  # hexagon
        s = 0.25 * h
        verts = [(x, y + h / 2), (x + s, y + h), (x + w - s, y + h), (x + w, y + h / 2),
                 (x + w - s, y), (x + s, y)]
        patch = mp.Polygon(verts, closed=True, fc="none", ec="none")
    elif role == "document":  # wavy bottom edge
        a = 0.07 * h
        t = np.linspace(0, 1, 60)
        bottom = [(x + w * ti, y + a + a * np.sin(2 * np.pi * ti)) for ti in t]
        verts = [(x, y + h), (x + w, y + h)] + bottom[::-1]
        patch = mp.Polygon(verts, closed=True, fc="none", ec="none")
    elif role == "display":  # pointed left side, rounded right side
        s = 0.16 * w
        t = np.linspace(np.pi / 2, -np.pi / 2, 40)
        r = 0.5 * h
        arc = [(x + w - 0.35 * r + 0.35 * r * np.cos(ti), y + h / 2 + r * np.sin(ti)) for ti in t]
        verts = [(x, y + h / 2), (x + s, y + h)] + arc + [(x + s, y)]
        patch = mp.Polygon(verts, closed=True, fc="none", ec="none")
    else:
        raise ValueError(role)
    patch.set_zorder(1)
    _flat_fill(ax, patch, role)
    ax.text(x + w / 2, y + h / 2 + (0.035 * h if role == "document" else 0), text,
            ha="center", va="center", fontsize=7, zorder=3, linespacing=1.15)
    return {"l": (x, y + h / 2), "r": (x + w, y + h / 2), "t": (x + w / 2, y + h),
            "b": (x + w / 2, y), "x": x, "y": y, "w": w, "h": h}


def arrow(ax, start, end) -> None:
    ax.annotate("", xy=end, xytext=start, zorder=4,
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=0.6,
                                mutation_scale=6, shrinkA=0, shrinkB=0))


def pipeline(index: pd.DataFrame) -> None:
    c = cfg()
    n_paired = int(index["paired"].sum())
    n_jobs = index["job"].nunique()
    fig = plt.figure(figsize=(WIDTH, 2.25))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, 2.25)
    ax.axis("off")
    data = node(ax, "document", 0.03, 1.02, 0.95, 0.82,
                f"Annotated\ndataset\n{n_paired:,} paired layers,\n{n_jobs} build jobs")
    pb = node(ax, "io", 1.18, 1.58, 0.86, 0.40, "PB image\nof the layer")
    ot = node(ax, "io", 1.18, 0.88, 0.86, 0.40, "OT image\nof the layer")
    epb = node(ax, "process", 2.24, 1.58, 0.86, 0.40, "Frozen\nImageNet encoder")
    eot = node(ax, "process", 2.24, 0.88, 0.86, 0.40, "Frozen\nImageNet encoder")
    gx, gw = 3.34, 1.08
    names = ["PB only or OT only", "Early fusion\n(feature maps)",
             "Late fusion\n(decision level)", "Cross-attention\nfusion"]
    ys = [1.86, 1.47, 1.08, 0.69]
    for yy, nm in zip(ys, names):
        node(ax, "alternative", gx, yy, gw, 0.31, nm)
    ax.add_patch(mp.FancyBboxPatch((gx - 0.07, 0.62), gw + 0.14, 1.62,
                                   boxstyle="round,pad=0,rounding_size=0.05",
                                   fc="none", ec="#555555", lw=0.5, ls=(0, (3, 2)), zorder=0))
    head = node(ax, "process", 4.70, 1.10, 0.78, 0.72,
                "Prediction\nhead (one per\nimage in late\nfusion, then\nweighted)")
    outp = node(ax, "display", 5.66, 1.10, 0.78, 0.72, "Defect\nscore and\npredicted\nseverity")
    expl = node(ax, "secondary", gx + gw / 2 - 0.92, 0.05, 1.84, 0.46,
                "Explanation maps: Grad-CAM, Integrated\nGradients, attention rollout")
    score = node(ax, "display", 5.02, 0.04, 1.42, 0.48, "Agreement with\nannotation boxes")
    arrow(ax, (data["r"][0], 1.78), pb["l"])
    arrow(ax, (data["r"][0], 1.08), ot["l"])
    arrow(ax, pb["r"], epb["l"])
    arrow(ax, ot["r"], eot["l"])
    arrow(ax, epb["r"], (gx - 0.07, epb["r"][1]))
    arrow(ax, eot["r"], (gx - 0.07, eot["r"][1]))
    arrow(ax, (gx + gw + 0.07, head["l"][1]), head["l"])
    arrow(ax, head["r"], outp["l"])
    arrow(ax, (gx + gw / 2 + 0.0, 0.62), (gx + gw / 2 + 0.0, expl["t"][1]))
    arrow(ax, expl["r"], score["l"])
    save(fig, "pipeline.pdf")


# --------------------------------------------------------------- severity index
def severity(index: pd.DataFrame) -> None:
    c = cfg()["severity"]["weights"]
    sev = pd.read_csv(REPO / "data" / "processed" / "severity_labels.csv")
    m = sev.merge(index[["job", "counter", "pb_defect", "ot_defect"]], on=["job", "counter"],
                  how="left", validate="one_to_one")
    ann = m[m["label_any"] == 1]
    groups = [("PB only", ann[ann.pb_defect & ~ann.ot_defect], PB),
              ("OT only", ann[~ann.pb_defect & ann.ot_defect], OT),
              ("Both", ann[ann.pb_defect & ann.ot_defect], FUS)]
    assert sum(len(g) for _, g, _ in groups) == len(ann)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    bp = ax.boxplot([g["severity"] for _, g, _ in groups], patch_artist=True, widths=0.5,
                    medianprops=dict(color="black", lw=0.8),
                    whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
                    flierprops=dict(marker="o", ms=1.8, mew=0.3, alpha=0.6))
    for patch, (_, _, col) in zip(bp["boxes"], groups):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
        patch.set_linewidth(0.6)
    ax.set_xticks(range(1, 4))
    ax.set_xticklabels([f"{name}\n({len(g):,} layers)" for name, g, _ in groups])
    ax.set_xlabel("Modalities with annotation boxes")
    ax.set_ylabel("Severity index")
    ax.set_ylim(0, 102)
    panel(ax, "a")
    ax = axes[1]
    terms = [("Total area", "total_area", "t_area"), ("Largest box", "largest_area", "t_largest"),
             ("Box count", "count", "t_count"), ("Agreement", "agreement", "t_agree")]
    contrib = np.array([c[w] * ann[t].sum() for _, w, t in terms])
    share = contrib / contrib.sum()
    ax.bar(range(4), share, width=0.55, color=GRAY, alpha=0.8, lw=0)
    for i, s in enumerate(share):
        ax.text(i, s + 0.008, f"{s:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(4))
    ax.set_xticklabels([n for n, _, _ in terms])
    ax.set_ylabel("Share of the summed index")
    ax.set_ylim(0, max(share) * 1.25)
    panel(ax, "b")
    fig.tight_layout(w_pad=2.0)
    save(fig, "severity.pdf")


# ----------------------------------------------------------------------- splits
def splits(index: pd.DataFrame) -> None:
    conf = pd.read_csv(REPO / "data" / "processed" / "split_configurations.csv")
    chk = index.merge(conf[["job", "counter", "split_c1"]], on=["job", "counter"], how="left")
    assert (chk["split"] == chk["split_c1"]).all(), "index split differs from configuration 1"
    jobs = sorted(index["job"].unique())
    colors = SPLIT_COLOR
    names = {"train": "Training", "val": "Validation", "test": "Test", "buffer": "Buffer"}
    fig, axes = plt.subplots(len(jobs), 1, figsize=(WIDTH, 1.95), sharex=True)
    for i, (ax, job) in enumerate(zip(axes, jobs)):
        g = index[index.job == job].sort_values("counter")
        for s, col in colors.items():
            sel = g[g.split == s]
            ax.vlines(sel["counter"], 0, 1, color=col, lw=0.45)
        ann = g[g.label_any == 1]
        ax.vlines(ann["counter"], 1.15, 1.5, color="black", lw=0.3)
        ax.set_ylim(0, 1.6)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_ylabel(f"Job {i + 1}", rotation=0, ha="right", va="center")
    axes[-1].set_xlabel("Layer counter within the job")
    handles = [mp.Patch(color=col, label=names[s]) for s, col in colors.items()]
    handles.append(plt.Line2D([], [], color="black", lw=0.6, label="Annotated layer"))
    axes[0].legend(handles=handles, ncol=5, frameon=False, loc="lower center",
                   bbox_to_anchor=(0.5, 1.05), handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(h_pad=0.2)
    save(fig, "splits.pdf")


# --------------------------------------------------------------- main benchmark
def comparisons() -> None:
    """Paired differences, each fusion model minus PB-only ResNet-18, one interval per split
    configuration. PB-only ResNet-18 is also the best single-sensor model by validation score
    for every metric, which is checked here, so one comparison per fusion model is drawn."""
    comp = pd.read_csv(RESULTS / "summary" / "main_comparisons.csv")
    n_conf = cfg()["repeated"]["n_configurations"]
    best = comp[comp["comparison"] == "best_single_sensor"]
    assert set(best["model_b"]) == {"pb_resnet18"}, "best single-sensor model is not PB ResNet-18"
    comp = comp[comp["comparison"] == "pb_resnet18"]
    fusion = ["fusion_early", "fusion_late", "fusion_xattn"]
    short = {"fusion_early": "Early fusion", "fusion_late": "Late fusion",
             "fusion_xattn": "Cross-attention\nfusion"}
    metrics = [("balanced_accuracy", "Balanced accuracy", 1), ("roc_auc", "ROC-AUC", 1),
               ("sev_mae", "Severity MAE (index points)", -1)]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.3), sharey=True)
    offsets = np.linspace(0.34, -0.34, n_conf)
    for ax, (col, lab, sign), letter in zip(axes, metrics, "abc"):
        sub = comp[comp["metric"] == col]
        for r_i, fm in enumerate(fusion):
            g = sub[sub["model_a"] == fm].sort_values("configuration")
            assert list(g["configuration"]) == list(range(1, n_conf + 1)), (col, fm)
            y = len(fusion) - 1 - r_i + offsets
            excludes_zero = ((g["ci_low"] > 0) | (g["ci_high"] < 0)).to_numpy()
            ax.hlines(y, g["ci_low"], g["ci_high"], color=FUS, lw=0.8)
            ax.scatter(g["diff"], y, s=10, zorder=3, lw=0.6, edgecolor=FUS,
                       color=np.where(excludes_zero, FUS, "white"))
            if letter == "c":
                # configuration numbers, top to bottom within each model
                for c_i, yy in enumerate(y, start=1):
                    ax.text(1.02, yy, str(c_i), transform=ax.get_yaxis_transform(),
                            ha="left", va="center", fontsize=6.5, color="#333333")
        ax.axvline(0, color=GRAY, lw=0.6, ls=(0, (3, 2)))
        ax.set_title(lab, fontsize=7)
        ax.set_xlabel("Fusion minus PB only")
        lo, hi = ax.get_xlim()
        span = max(abs(lo), abs(hi))
        ax.set_xlim(-span, span)
        ax.text(0.97 if sign > 0 else 0.03, 0.97,
                "fusion better →" if sign > 0 else "← fusion better",
                transform=ax.transAxes, ha="right" if sign > 0 else "left", va="top",
                fontsize=6.5)
        panel(ax, letter, x=-0.06 if letter != "a" else -0.45, y=1.04)
    axes[0].set_yticks(range(len(fusion)))
    axes[0].set_yticklabels([short[f] for f in fusion][::-1], fontsize=7)
    axes[0].set_ylim(-0.5, len(fusion) - 0.25)
    fig.tight_layout(w_pad=1.0)
    save(fig, "comparisons.pdf")


# --------------------------------------------------------- transfer across jobs
MARKER = {"pb_resnet18": "o", "ot_resnet18": "s", "fusion_early": "^", "fusion_late": "v",
          "fusion_xattn": "D"}
NAME = {"pb_resnet18": "PB only", "ot_resnet18": "OT only", "fusion_early": "Early fusion",
        "fusion_late": "Late fusion", "fusion_xattn": "Cross-attention fusion"}


def transfer() -> None:
    lj = pd.read_csv(RESULTS / "summary" / "lojo_summary.csv")
    rc = pd.read_csv(RESULTS / "summary" / "threshold_reset_summary.csv")
    models = cfg()["models"]["lojo"]
    jobs = sorted(lj["test_job"].unique())
    fig = plt.figure(figsize=(WIDTH, 4.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.62, wspace=0.3,
                          left=0.09, right=0.98, top=0.93, bottom=0.17)
    ax = fig.add_subplot(gs[0, :])
    tick_label = {"pb_resnet18": "PB\nonly", "ot_resnet18": "OT\nonly",
                  "fusion_early": "Early\nfusion", "fusion_late": "Late\nfusion",
                  "fusion_xattn": "Cross-\nattention"}
    pos = 0
    ticks, ticklabels = [], []
    for j_i, job in enumerate(jobs):
        for m in models:
            r = lj[(lj.test_job == job) & (lj.model == m)].iloc[0]
            ax.vlines(pos - 0.13, r.roc_auc_min, r.roc_auc_max, color=COLOR[m], lw=0.8)
            ax.scatter([pos - 0.13], [r.roc_auc], s=14, color=COLOR[m], zorder=3)
            ax.vlines(pos + 0.13, r.balanced_accuracy_min, r.balanced_accuracy_max,
                      color=COLOR[m], lw=0.8)
            ax.scatter([pos + 0.13], [r.balanced_accuracy], s=14, marker="s",
                       facecolor="white", edgecolor=COLOR[m], lw=0.7, zorder=3)
            ticks.append(pos)
            ticklabels.append(tick_label[m])
            pos += 1
        if j_i < len(jobs) - 1:
            ax.axvline(pos - 0.5, color="#BBBBBB", lw=0.5)
        ax.text(pos - len(models) / 2 - 0.5, 1.04, f"Held-out job {j_i + 1}", ha="center",
                fontsize=7, transform=ax.get_xaxis_transform())
    ax.axhline(0.5, color=GRAY, lw=0.5, ls=(0, (3, 2)))
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, fontsize=6)
    ax.set_xlim(-0.6, pos - 0.4)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Metric on the held-out job")
    ax.scatter([], [], s=14, color="black", label="ROC-AUC")
    ax.scatter([], [], s=14, marker="s", facecolor="white", edgecolor="black", lw=0.7,
               label="Balanced accuracy at 0.5")
    ax.legend(frameon=False, loc="lower left", ncol=2)
    panel(ax, "a", x=-0.07, y=1.04)
    ns = sorted(rc["n_labeled"].unique())
    x_best = max(ns) + 14
    for j_i, job in enumerate(jobs):
        ax = fig.add_subplot(gs[1, j_i])
        for i_m, m in enumerate(models):
            # threshold 0.5 and best single threshold: the layers that remain after the
            # fewest labeled layers are removed
            r = rc[(rc.test_job == job) & (rc.model == m)].set_index("n_labeled").loc[ns]
            xs = [0] + list(ns)
            ys = [r["fixed_ba"].iloc[0]] + list(r["reset_ba"])
            ax.plot(xs, ys, color=COLOR[m], lw=0.8, marker=MARKER[m], ms=2.6,
                    markerfacecolor="white", markeredgewidth=0.6, label=NAME[m])
            # the best-threshold markers are spread side by side so that close values stay visible
            dx = (i_m - (len(models) - 1) / 2) * 2.6
            ax.plot([x_best + dx], [r["best_ba"].iloc[0]], color=COLOR[m], lw=0,
                    marker=MARKER[m], ms=2.6, markeredgewidth=0.6)
        ax.axvline((max(ns) + x_best) / 2 - 2, color="#BBBBBB", lw=0.5)
        ax.set_xticks([0] + list(ns) + [x_best])
        ax.set_xticklabels(["0"] + [str(n) for n in ns] + ["best"])
        ax.set_xlim(-4, x_best + 9)
        ax.set_ylim(0.35, 0.9)
        ax.set_xlabel("Labeled layers of the job")
        if j_i == 0:
            ax.set_ylabel("Balanced accuracy")
        ax.set_title(f"Held-out job {j_i + 1}", fontsize=7)
        panel(ax, "bcd"[j_i], x=-0.22 if j_i == 0 else -0.12, y=1.04)
        if j_i == 0:
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), frameon=False,
               bbox_to_anchor=(0.53, 0.0), handlelength=2.2, columnspacing=1.4)
    save(fig, "transfer.pdf")


# ------------------------------------------------------------- severity scatter
def severity_scatter() -> None:
    """Severity predictions of the neural model with the lowest validation MAE, primary seed:
    split configuration 1 and each held-out job."""
    summ = pd.read_csv(RESULTS / "summary" / "main_summary.csv").set_index("model")
    model = summ["val_sev_mae"].idxmin()
    assert model in cfg()["models"]["lojo"]
    seed = cfg()["seed"]
    pred = RESULTS / "repeated" / "predictions"
    panels = [(pred / f"main_c1_s{seed}_{model}.csv", "Split configuration 1")]
    panels += [(pred / f"lojo_job{j}_s{seed}_{model}.csv", f"Held-out job {j}") for j in (1, 2, 3)]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.95), sharey=True)
    for ax, (f, title), letter in zip(axes, panels, "abcd"):
        p = pd.read_csv(f)
        ax.scatter(p.sev_true, p.sev_pred, s=3, alpha=0.4, color=COLOR[model], lw=0)
        ax.plot([0, 100], [0, 100], color=GRAY, lw=0.6, ls=(0, (3, 2)))
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
        ax.set_xticks([0, 50, 100])
        ax.set_yticks([0, 50, 100])
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=7)
        ax.set_xlabel("Severity index")
        panel(ax, letter, x=-0.3 if letter == "a" else -0.12, y=1.04)
    axes[0].set_ylabel("Predicted severity")
    fig.tight_layout(w_pad=0.8)
    save(fig, "severity_scatter.pdf")
    print("severity scatter model:", model)


FIGURES = {
    "pipeline": lambda idx: pipeline(idx),
    "severity": lambda idx: severity(idx),
    "splits": lambda idx: splits(idx),
    "comparisons": lambda idx: comparisons(),
    "transfer": lambda idx: transfer(),
    "severity_scatter": lambda idx: severity_scatter(),
}


def main() -> int:
    wanted = sys.argv[1:] or list(FIGURES)
    unknown = [w for w in wanted if w not in FIGURES]
    if unknown:
        raise SystemExit(f"unknown figure(s): {unknown}; choose from {list(FIGURES)}")
    index = load_index()
    for name in wanted:
        FIGURES[name](index)
    print("===== FIGURES DONE =====")
    return 0


if __name__ == "__main__":
    sys.exit(main())
