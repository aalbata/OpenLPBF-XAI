#!/usr/bin/env python3
"""Reproduce the reported results.

Without options, the script regenerates the summaries, tables and figures
from the per-layer predictions, run records and analysis files distributed
with the repository and compares every regenerated file with the distributed one,
byte for byte. It then runs the validation of the result files. No model is
trained and nothing is downloaded.

    python reproduce.py

The summaries and tables hold the reported numbers, and a difference in one
of them fails the reproduction. A figure file that differs only in its bytes
is listed separately, because these bytes also depend on the versions of
Matplotlib and fontTools.

With ``--full``, the script runs the whole pipeline of ``run_all.py`` from
the raw downloads: dataset download, audit, layer index, feature extraction,
the training stages, the analyses, the tables and the figures. A training
stage skips every run whose record is present, so from the distributed
state only the primary runs of scripts/03_train_models.py are trained and
the other runs are taken from the distributed records. README.md explains
how to train a stage again and gives the download sizes, the disk space and
the run time.

    python reproduce.py --full
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent

# stages of the default path: name, script, folder and pattern of the files the stage
# writes, and whether these files hold reported numbers
STAGES = [
    ("summaries and intervals", "scripts/11_summarize_repeated.py", "results/summary", "*.csv", True),
    ("tables", "scripts/05_make_manuscript_tables.py", "publication_assets/tables", "*.tex", True),
    ("figures", "scripts/06_make_figures.py", "publication_assets/figures", "*.pdf", False),
]
# drawn from the images by scripts/04_evaluate_xai.py, so it needs the dataset
NEEDS_IMAGES = {"publication_assets/figures/xai_example.pdf"}

EXIT_PASSED, EXIT_FAILED, EXIT_FIGURE_BYTES = 0, 1, 2


def default_path() -> int:
    """Regenerate the files of every stage and compare them with the distributed files.

    The distributed files of a stage are read into memory and removed before the stage
    runs, so every file compared afterwards was written by this run. A file that the
    stage does not write again is restored from memory and reported.
    """
    identical = {True: 0, False: 0}
    differing = {True: [], False: []}
    missing = []
    for name, script, folder, pattern, numbers in STAGES:
        distributed = {}
        for path in sorted((REPO / folder).glob(pattern)):
            rel = path.relative_to(REPO).as_posix()
            if rel in NEEDS_IMAGES:
                print(f"  kept       {rel} (regenerated only by the full pipeline)")
                continue
            distributed[rel] = path.read_bytes()
            path.unlink()
        print(f"\n===== {name}: {script} =====", flush=True)
        result = subprocess.run([sys.executable, script], cwd=REPO, check=False)
        for rel, content in distributed.items():
            path = REPO / rel
            if not path.is_file():
                path.write_bytes(content)
                missing.append(rel)
                print(f"  NOT WRITTEN {rel} (distributed file restored)")
            elif path.read_bytes() != content:
                differing[numbers].append(rel)
                print(f"  DIFFERENT  {rel}")
            else:
                identical[numbers] += 1
                print(f"  identical  {rel}")
        if result.returncode != 0:
            print(f"The stage did not complete: {name}")
            return result.returncode
    print("\n===== validation: scripts/99_validate_artifacts.py =====", flush=True)
    validation = subprocess.run([sys.executable, "scripts/99_validate_artifacts.py"],
                                cwd=REPO, check=False)
    print()
    print(f"{identical[True]} regenerated summaries and tables are identical to the distributed files.")
    print(f"{identical[False]} regenerated figures are identical to the distributed files.")
    if differing[True]:
        print(f"{len(differing[True])} regenerated summaries or tables differ: {', '.join(differing[True])}")
    if differing[False]:
        print(f"{len(differing[False])} regenerated figures differ in their bytes: {', '.join(differing[False])}")
        print("The bytes of a figure file depend on the data and also on the versions of Matplotlib "
              "and fontTools, which requirements.txt pins, and they can depend on the platform.")
    if missing:
        print(f"{len(missing)} distributed files were not regenerated: {', '.join(missing)}")
    if differing[True] or missing or validation.returncode != 0:
        print("REPRODUCTION FAILED")
        return EXIT_FAILED
    if differing[False]:
        print("NUMBERS REPRODUCED, FIGURE FILES DIFFER")
        return EXIT_FIGURE_BYTES
    print("REPRODUCTION PASSED")
    return EXIT_PASSED


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--full", action="store_true",
                        help="run the whole pipeline from the raw downloads (see README.md)")
    args = parser.parse_args()
    if args.full:
        return subprocess.run([sys.executable, "run_all.py"], cwd=REPO, check=False).returncode
    return default_path()


if __name__ == "__main__":
    sys.exit(main())
