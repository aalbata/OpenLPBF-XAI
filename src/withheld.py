"""Files of the external builds without the values taken from the dataset.

A prediction file of the external builds lists, for every test layer of a run, the build,
the layer number, the label and the predicted score. The labels are taken from the Peregrine
dataset, and the rows list the layers of a build by label, so that the layer numbers together
with the order of the rows, the folds of the mixed-build runs and the reported metrics would
show the labels. The repository therefore distributes these files with the build and the
predicted score only, in the original order of the rows, and
scripts/12_external_builds.py --stage restore inserts the layer numbers and the labels again
from a copy of the dataset. The files are handled as text, so columns removed by
``drop_column`` and inserted again by ``insert_column`` give back the original bytes.

The rebuilt files are compared with keyed checksums (HMAC-SHA-256) of the files from which the
reported results were computed. The key is derived from the content of the class statistics
file of the dataset, so that the checksums cannot be used without the dataset to confirm a
guess of a withheld file.
"""

from __future__ import annotations

import hashlib
import hmac

import pandas as pd

KEY_PREFIX = b"OpenLPBF-XAI withheld files\n"


def checksum_key(stats: bytes) -> bytes:
    """Key of the checksums, from the content of info/anomaly_stats.csv of the dataset.

    The prefix makes the key differ from the published SHA-256 of the file.
    """
    return hashlib.sha256(KEY_PREFIX + stats).digest()


def keyed_checksum(key: bytes, data: bytes) -> str:
    """HMAC-SHA-256 of ``data`` under ``key``, as a hexadecimal string."""
    return hmac.new(key, data, hashlib.sha256).hexdigest()


def _rows(text: str) -> list[list[str]]:
    if not text.endswith("\n"):
        raise ValueError("the CSV text must end with a line break")
    rows = [line.split(",") for line in text[:-1].split("\n")]
    if any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("rows with unequal numbers of cells (quoted cells are not supported)")
    return rows


def drop_column(text: str, name: str) -> tuple[str, int, list[str]]:
    """Remove the column ``name`` from CSV text.

    Returns the new text, the position of the removed column and its values,
    one per data row.
    """
    rows = _rows(text)
    if rows[0].count(name) != 1:
        raise ValueError(f"the header holds no single column {name!r}")
    position = rows[0].index(name)
    values = [r.pop(position) for r in rows][1:]
    return "\n".join(",".join(r) for r in rows) + "\n", position, values


def insert_column(text: str, name: str, position: int, values: list[str]) -> str:
    """Insert the column ``name`` with ``values`` (one per data row) at ``position``."""
    rows = _rows(text)
    if name in rows[0]:
        raise ValueError(f"the header already holds a column {name!r}")
    if not 0 <= position <= len(rows[0]):
        raise ValueError(f"position {position} outside the header")
    if len(values) != len(rows) - 1:
        raise ValueError(f"{len(values)} values for {len(rows) - 1} data rows")
    for row, value in zip(rows, [name, *values]):
        if "," in value or "\n" in value:
            raise ValueError(f"value {value!r} would need quoting")
        row.insert(position, value)
    return "\n".join(",".join(r) for r in rows) + "\n"


def test_layers(part: str, layers: pd.DataFrame) -> pd.DataFrame:
    """Test layers of an external-build run, in the order of the rows of its prediction file.

    ``part`` is the column part of results/external_builds/runs.csv, build<b> for a held-out
    build and fold<k> for a fold of the mixed builds. ``layers`` lists the sampled layers in
    the order of layers.csv, with the columns build, layer, label and fold.
    """
    kind = part.rstrip("0123456789")
    if kind not in ("build", "fold") or kind == part:
        raise ValueError(f"unknown part {part!r}")
    chosen = layers[kind] == int(part[len(kind):])
    return layers.loc[chosen, ["build", "layer", "label"]].reset_index(drop=True)
