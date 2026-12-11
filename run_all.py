#!/usr/bin/env python3
"""Run the complete OpenLPBF-XAI pipeline from the raw downloads.

The stages run in the order below. A training stage skips every run whose
record is present, and the downloads skip files that are present and intact,
so an interrupted pipeline continues when the script is started again. For
the same reason, the runs whose records are distributed with the repository
are not trained again unless these records are moved aside. README.md gives
the download sizes, the disk space and the run time.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent

STAGES = [
    ("download and verify the dataset", ["scripts/00_download_zenodo.py"]),
    ("audit the dataset", ["scripts/01_audit_dataset.py"]),
    ("build the layer index and the primary split", ["scripts/02_build_index.py"]),
    ("compute the severity index", ["src/severity.py"]),
    ("compare the annotations of the two modalities", ["scripts/13_annotation_alignment.py"]),
    ("extract features and train the primary runs", ["scripts/03_train_models.py"]),
    ("select the split configurations", ["scripts/08_repeated_runs.py", "--stage", "splits"]),
    ("repeated runs of the main benchmark", ["scripts/08_repeated_runs.py", "--stage", "main"]),
    ("repeated runs of the leave-one-job-out folds",
     ["scripts/08_repeated_runs.py", "--stage", "lojo"]),
    ("runs under the alternative severity definitions",
     ["scripts/08_repeated_runs.py", "--stage", "severity"]),
    ("control: single-sensor models trained on the paired layers",
     ["scripts/08_repeated_runs.py", "--stage", "paired"]),
    ("control: stopping epoch selected on the validation severity error",
     ["scripts/08_repeated_runs.py", "--stage", "sevsel"]),
    ("control: validation blocks chosen from the training jobs of each fold",
     ["scripts/08_repeated_runs.py", "--stage", "lojosplit"]),
    ("severity references", ["scripts/09_severity_references.py"]),
    ("cross-job analyses", ["scripts/10_cross_job_analysis.py"]),
    ("cross-job analyses: threshold reset of the fold control",
     ["scripts/10_cross_job_analysis.py", "--control", "lojosplit"]),
    ("evaluate the explanation maps", ["scripts/04_evaluate_xai.py"]),
    ("external builds: sample the layers", ["scripts/12_external_builds.py", "--stage", "sample"]),
    ("external builds: download the layers",
     ["scripts/12_external_builds.py", "--stage", "download"]),
    ("external builds: extract features",
     ["scripts/12_external_builds.py", "--stage", "features"]),
    ("external builds: train", ["scripts/12_external_builds.py", "--stage", "train"]),
    ("external builds: analyze", ["scripts/12_external_builds.py", "--stage", "analyze"]),
    ("summaries and intervals", ["scripts/11_summarize_repeated.py"]),
    ("tables", ["scripts/05_make_manuscript_tables.py"]),
    ("figures", ["scripts/06_make_figures.py"]),
    ("validate the result files", ["scripts/99_validate_artifacts.py"]),
]


def main() -> int:
    for name, command in STAGES:
        print(f"\n===== STAGE: {name} =====", flush=True)
        result = subprocess.run([sys.executable, *command], cwd=REPO, check=False)
        if result.returncode != 0:
            print(f"The stage did not complete: {name}. Resolve the reported issue and run "
                  "the pipeline again; finished runs and verified downloads are kept.")
            return result.returncode
    print("\nAll pipeline stages completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
