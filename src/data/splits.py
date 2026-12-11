"""Split construction for the LPBF layer dataset.

Main benchmark: within each build job, layers (ordered by counter) are cut
into ceil(n / block_size) contiguous blocks of nearly equal size; blocks are
assigned to train/val/test with fixed per-job fractions. At every boundary
between two blocks that ended up in different splits, ``buffer`` layers on
each side are dropped (split label ``buffer``) so that defects persisting
across neighboring layers cannot leak between splits. Among ``n_trials``
seeded candidate assignments, the one with the lowest balance score is kept
(see ``rank_block_split_candidates``).

Random splitting of single layers is not offered, because consecutive
layers share defect patterns and such a split would inflate every metric.

Transfer experiment: leave-one-job-out (LOJO). The held-out job is
used in full as the test set, buffer layers included. Of the two remaining
jobs, the validation blocks drive early stopping and every other layer
(training, test and buffer layers of the main split) is used for fitting.
No buffers are needed across jobs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


def _allocate(n_blocks: int, fractions, rng) -> list[str]:
    """Assign n block labels matching the fractions as closely as possible,
    guaranteeing at least one block per split when n_blocks >= 3."""
    targets = np.array(fractions, dtype=float)
    counts = np.floor(targets * n_blocks).astype(int)
    if n_blocks >= 3:
        counts = np.maximum(counts, 1)
    while counts.sum() > n_blocks:
        counts[int(np.argmax(counts))] -= 1
    while counts.sum() < n_blocks:
        deficit = targets * n_blocks - counts
        counts[int(np.argmax(deficit))] += 1
    labels = sum([[s] * c for s, c in zip(SPLITS, counts)], [])
    rng.shuffle(labels)
    return labels


def rank_block_split_candidates(
    index: pd.DataFrame,
    block_size: int = 80,
    fractions=(0.70, 0.15, 0.15),
    buffer: int = 3,
    seed: int = 17,
    label_col: str = "label_any",
    n_trials: int = 500,
    top_k: int = 1,
) -> tuple[pd.DataFrame, list[dict]]:
    """Score ``n_trials`` seeded block assignments and return the best ones.

    Candidate ``t`` is drawn with seed ``seed + t``. The balance score of a
    candidate visits the splits in the order train, val, test; it keeps the
    running maximum of each split's absolute positive-rate deviation from
    the overall rate and adds 0.1 times that split's absolute size
    deviation (share of non-buffer layers minus the target fraction) after
    each split. Lower is better. Candidates are ranked by score, ties by
    trial order, so rank 1 is the assignment ``assign_block_splits`` keeps.

    Returns the index sorted by (job, counter) and a list of ``top_k``
    dicts with keys rank, trial_seed, score, block_id, split (the last two
    are arrays aligned with the returned index).
    """
    missing = [c for c in ("job", "counter", label_col) if c not in index.columns]
    if missing:
        raise ValueError(f"the layer table lacks the columns {missing}")
    if not index[label_col].isin([0, 1]).all():
        raise ValueError(f"the column {label_col} must hold 0 or 1 for every layer")
    if index.duplicated(["job", "counter"]).any():
        raise ValueError("every (job, counter) pair must occur once")
    if len(fractions) != 3 or abs(sum(fractions) - 1.0) > 1e-9 or min(fractions) <= 0:
        raise ValueError("fractions must be three positive numbers that sum to one")
    if block_size < 1 or buffer < 0 or n_trials < 1 or not 1 <= top_k <= n_trials:
        raise ValueError("block_size, n_trials and top_k must be positive, top_k at most "
                         "n_trials, and buffer must not be negative")
    index = index.sort_values(["job", "counter"]).reset_index(drop=True)
    labels_arr = index[label_col].to_numpy()

    # Pre-compute block structure per job
    jobs = []
    for job, grp in index.groupby("job", sort=True):
        pos = grp.index.to_numpy()
        n = len(pos)
        n_blocks = max(1, int(np.ceil(n / block_size)))
        bounds = np.linspace(0, n, n_blocks + 1).astype(int)
        jobs.append((job, pos, n_blocks, bounds))

    overall_rate = labels_arr.mean()
    target_sizes = np.array(fractions, dtype=float)

    def build(trial_seed: int):
        rng = np.random.default_rng(trial_seed)
        block_ids = np.empty(len(index), dtype=object)
        split = np.empty(len(index), dtype=object)
        for job, pos, n_blocks, bounds in jobs:
            job_labels = _allocate(n_blocks, fractions, rng)
            job_split = np.empty(len(pos), dtype=object)
            for b in range(n_blocks):
                sl = slice(bounds[b], bounds[b + 1])
                job_split[sl] = job_labels[b]
                block_ids[pos[sl]] = f"{job}:{b:02d}"
            for b in range(n_blocks - 1):
                if job_labels[b] != job_labels[b + 1]:
                    edge = bounds[b + 1]
                    lo = max(bounds[b], edge - buffer)
                    hi = min(bounds[b + 2] if b + 2 <= n_blocks else len(pos), edge + buffer)
                    job_split[lo:edge] = "buffer"
                    job_split[edge:hi] = "buffer"
            split[pos] = job_split
        return block_ids, split

    def score(split) -> float:
        s = 0.0
        n_active = (split != "buffer").sum()
        for i, name in enumerate(SPLITS):
            m = split == name
            if m.sum() == 0:
                return np.inf
            s = max(s, abs(labels_arr[m].mean() - overall_rate))
            s += 0.1 * abs(m.sum() / n_active - target_sizes[i])
        return s

    scores = [score(build(seed + t)[1]) for t in range(n_trials)]
    if not np.isfinite(min(scores)):
        raise ValueError(
            "no candidate assigns layers to all three splits; every split needs at least one "
            "block, so at least one job must hold three blocks (reduce block_size or add layers)")
    order = sorted(range(n_trials), key=lambda t: (scores[t], t))
    candidates = []
    for rank, t in enumerate(order[:top_k], start=1):
        block_ids, split = build(seed + t)
        candidates.append({"rank": rank, "trial_seed": seed + t,
                           "score": float(scores[t]),
                           "block_id": block_ids, "split": split})
    return index, candidates


def assign_block_splits(
    index: pd.DataFrame,
    block_size: int = 80,
    fractions=(0.70, 0.15, 0.15),
    buffer: int = 3,
    seed: int = 17,
    label_col: str = "label_any",
    n_trials: int = 500,
) -> pd.DataFrame:
    """Add ``block_id`` and ``split`` columns to a per-layer index.

    ``index`` must have columns ``job`` and ``counter`` (one row per layer).

    Defects cluster in contiguous build-height regions, so a single random
    block assignment can leave one split with a very different positive rate
    than the others. The function therefore draws ``n_trials`` seeded
    candidate assignments and keeps the one whose per-split positive rates (buffers
    excluded) deviate least from the overall rate, with a small penalty on
    split-size deviation (see ``rank_block_split_candidates``). Labels are
    used only to balance split composition (standard stratification), never
    to select individual samples.
    """
    index, candidates = rank_block_split_candidates(
        index, block_size=block_size, fractions=fractions, buffer=buffer,
        seed=seed, label_col=label_col, n_trials=n_trials, top_k=1)
    index = index.copy()
    index["block_id"] = candidates[0]["block_id"]
    index["split"] = candidates[0]["split"]
    return index


def lojo_membership(index: pd.DataFrame, test_job: str) -> pd.Series:
    """Return a Series with values train/val/test/none for one LOJO fold."""
    out = pd.Series("none", index=index.index, dtype=object)
    held = index["job"] == test_job
    out[held] = "test"  # entire held-out job, buffers included
    rest = ~held
    out[rest & index["split"].isin(["train", "buffer"])] = "train"
    out[rest & (index["split"] == "val")] = "val"
    out[rest & (index["split"] == "test")] = "train"
    return out
