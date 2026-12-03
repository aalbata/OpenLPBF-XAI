#!/usr/bin/env python3
"""Split the layers of several builds into training, validation and test blocks.

Consecutive layers of a build look alike, so a random split of single layers
places near-copies of the test layers in the training set. This script cuts
every build into blocks of consecutive layers, assigns whole blocks to the
three sets and excludes buffer layers at every boundary between blocks of
different sets (src/data/splits.py).

The input is a CSV file with one row per layer and the columns ``job`` (the
build), ``counter`` (the layer number within the build) and a label column
with 1 for defective and 0 for other layers. The label is used only to
balance the share of defective layers between the three sets.

    python examples/split_layers.py my_layers.csv --label-column label --out my_split.csv

Without a file, the script splits the distributed layer index with the
settings of config.yaml and checks that the result equals the primary split
of the study.

    python examples/split_layers.py

All computation is local and no file is uploaded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.splits import assign_block_splits  # noqa: E402

EXAMPLE = REPO / "data" / "processed" / "index.csv"


def main() -> int:
    settings = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))["splits"]
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv", nargs="?", type=Path, help="layer table (default: distributed layer index)")
    parser.add_argument("--label-column", default="label_any", help="column with the label, 1 or 0")
    parser.add_argument("--block-size", type=int, default=settings["block_size"],
                        help="target number of consecutive layers per block")
    parser.add_argument("--buffer", type=int, default=settings["buffer_layers"],
                        help="layers excluded on each side of a boundary between sets")
    parser.add_argument("--fractions", type=float, nargs=3, default=settings["fractions"],
                        metavar=("TRAIN", "VAL", "TEST"), help="shares of the blocks per set")
    parser.add_argument("--seed", type=int, default=settings["seed"], help="seed of the first candidate")
    parser.add_argument("--trials", type=int, default=500, help="number of candidate assignments")
    parser.add_argument("--out", type=Path, help="write the layer table with its split to this CSV file")
    args = parser.parse_args()

    path = args.csv if args.csv is not None else EXAMPLE
    if not path.is_file():
        raise SystemExit(f"file not found: {path}")
    table = pd.read_csv(path)
    stored = table[["job", "counter", "split"]] if args.csv is None else None
    table = table.drop(columns=[c for c in ("block_id", "split") if c in table.columns])
    try:
        result = assign_block_splits(
            table, block_size=args.block_size, fractions=tuple(args.fractions), buffer=args.buffer,
            seed=args.seed, label_col=args.label_column, n_trials=args.trials)
    except ValueError as error:
        raise SystemExit(f"input problem: {error}") from None

    print(f"file: {path}")
    summary = result.groupby("split")[args.label_column].agg(layers="size", share_defective="mean")
    summary["blocks"] = result.groupby("split")["block_id"].nunique()
    order = [s for s in ("train", "val", "test", "buffer") if s in summary.index]
    print(summary.loc[order].round(3).to_string())
    if stored is not None:
        merged = result.merge(stored, on=["job", "counter"], suffixes=("", "_stored"))
        same = len(merged) == len(stored) and (merged["split"] == merged["split_stored"]).all()
        print("equal to the primary split of the study:", "yes" if same else "NO")
        if not same:
            return 1
    if args.out is not None:
        result.to_csv(args.out, index=False, lineterminator="\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
