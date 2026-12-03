# OpenLPBF-XAI

Code, configuration and result files of the study "Evaluating Powder-Bed and Optical Tomography Image Fusion for Layer-Level Defect Assessment in Laser Powder Bed Fusion" by Ali Al Bataineh and Bandi Vamsi.

Laser powder bed fusion machines can record, for every layer of a build, a
photograph of the powder bed (PB) and an optical tomography (OT) image of the
light emitted by the melt. The study tests whether models that combine the
two images detect layers annotated as defective, and grade them, better than
a model that uses one image. It uses the public dataset of Yin et al. (three
build jobs of 316L stainless steel on an EOS M290, 2,636 layers with both
images). The test on held-out builds is repeated on a second machine, with a
model of the same design trained on five builds of the Peregrine dataset of
Oak Ridge National Laboratory.

## What the repository provides

- One command that regenerates the reported summaries, tables and figures
  from the distributed per-layer predictions and checks that every
  regenerated file is identical to the distributed one. It needs no dataset
  and trains no model.
- The complete pipeline, from the download of the two datasets to the
  figures.
- The records of the study, namely the configuration, the layer index with
  the block splits of all configurations, and the record and per-layer test
  predictions of all 307 training runs.
- Two functions that can be used with other data, each with an example. One
  sets the decision threshold of a classifier from a few labeled layers of a
  new build, and the other splits the layers of several builds into blocks
  with buffer layers.

All computation runs on the local machine. Nothing is uploaded. The only
network access is the download of the two datasets and of the pretrained
encoder weights by the complete pipeline.

## Quick start

The commands below were tested on Windows 11 with Python 3.12.10.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python reproduce.py
```

On Windows, keep the repository in a folder with a short path. The PyTorch
package contains deeply nested files, and its installation fails when a file
path exceeds 260 characters unless long paths are enabled in Windows. On
Linux or macOS the interpreter of the environment is `.venv/bin/python`.

`reproduce.py` runs the summaries with their bootstrap intervals
(`scripts/11_summarize_repeated.py`), the tables
(`scripts/05_make_manuscript_tables.py`) and the figures
(`scripts/06_make_figures.py`), compares every regenerated file with the
distributed one byte for byte and then validates the result files
(`scripts/99_validate_artifacts.py`). It took about 2 minutes on the
machine named below and ends with the line `REPRODUCTION PASSED`.

`requirements.txt` pins the 11 packages that the code uses and the 26
packages that these install as their dependencies. The summaries and tables
hold the reported numbers, and a difference in one of them ends the script
with `REPRODUCTION FAILED`. The figures use the fonts distributed with
Matplotlib, and the bytes of a figure file also depend on the versions of
Matplotlib and fontTools. If only figure files differ, the script lists them
and ends with the line `NUMBERS REPRODUCED, FIGURE FILES DIFFER`. The figure
with the example explanation maps is drawn from the images and is regenerated
only by the complete pipeline.

## Main results

Results of the main benchmark on the paired test layers. Each value is the
mean over 15 runs (five split configurations, three training seeds), followed
in parentheses by the lowest and the highest mean of a split configuration.

| Model | Balanced accuracy | ROC-AUC | Severity MAE |
|---|---|---|---|
| PB only, ResNet-18 | 0.850 (0.769 to 0.882) | 0.939 (0.876 to 0.967) | 7.96 (6.10 to 8.96) |
| OT only, ResNet-18 | 0.743 (0.616 to 0.880) | 0.805 (0.597 to 0.951) | 13.96 (9.59 to 19.21) |
| PB only, EfficientNet-B0 | 0.815 (0.729 to 0.849) | 0.890 (0.796 to 0.967) | 8.81 (7.53 to 10.83) |
| OT only, EfficientNet-B0 | 0.756 (0.572 to 0.889) | 0.789 (0.477 to 0.946) | 13.67 (9.25 to 23.50) |
| Early fusion | 0.807 (0.711 to 0.894) | 0.889 (0.778 to 0.953) | 8.99 (7.51 to 10.65) |
| Late fusion | 0.806 (0.663 to 0.887) | 0.914 (0.831 to 0.962) | 8.53 (7.39 to 10.78) |
| Cross-attention fusion | 0.814 (0.787 to 0.847) | 0.887 (0.830 to 0.949) | 9.29 (7.07 to 13.47) |

- Balanced accuracy is the mean of the recall on annotated layers and the
  recall on layers without annotation, at the decision threshold 0.5. Higher
  is better.
- ROC-AUC is the area under the receiver operating characteristic curve of
  the predicted defect probability. It measures how well a model ranks the
  layers and does not depend on a threshold. Higher is better.
- Severity MAE is the mean absolute error of the predicted severity index in
  index points. The index runs from 0 to 100, is computed from the geometry
  of the annotation boxes and is not a measured material property. Lower is
  better.

In no split configuration did a fusion model reach a higher balanced accuracy
or ROC-AUC than the PB-only ResNet-18 model with a 95% interval that excludes
zero. A ridge regression on the frozen PB features had a mean severity MAE of
7.27, lower than that of every neural model.

Transfer of the PB-only ResNet-18 model to a build job that was held out in
full (mean over three training seeds).

| Held-out job | ROC-AUC | Balanced accuracy at 0.5 | Balanced accuracy after the reset |
|---|---|---|---|
| 1 | 0.864 | 0.566 | 0.752 |
| 2 | 0.901 | 0.517 | 0.773 |
| 3 | 0.896 | 0.504 | 0.775 |

- ROC-AUC and balanced accuracy at 0.5 are measured on all layers of the
  held-out job.
- Balanced accuracy after the reset is measured on the remaining layers of
  the job after the threshold has been set from 10 of its labeled layers
  (mean over 500 random draws of the 10 layers).

The model ranked the layers of an unseen job well, but its fixed threshold did
not carry over, and a threshold set from a few labeled layers of the job
recovered most of the loss. `REPRODUCIBILITY.md` describes the protocol
behind every number, and `results/summary/` holds the summaries with their
intervals.

## Complete pipeline

```powershell
.venv\Scripts\python reproduce.py --full
```

This runs every stage of `run_all.py`, namely the downloads, the dataset
audit, the layer index and splits, the feature extraction, the training
stages, the analyses, the tables and the figures.

- What is trained again. Every training stage skips a run whose record is
  present. The repository distributes the records of the repeated runs
  (`results/repeated/*_runs.csv`), of the external builds
  (`results/external_builds/runs.csv`) and the explanation measures
  (`results/xai_per_image.csv`), so from the distributed state the command
  trains only the 22 primary runs of `scripts/03_train_models.py` and
  takes the other runs from these files. To train a stage again, move its
  record file and its prediction files aside before starting the command.
- Validation. The last stage compares the new primary predictions with the
  distributed ones byte for byte and checks the reported values. On other
  hardware or package versions the trained models can differ in the last
  digits, and the stage then reports a failure although the pipeline ran
  correctly.

- Downloads. The three archives of the dataset of Yin et al. from Zenodo
  (1.6 GB, checked against the MD5 sums of the record) and 400 layer files of the
  Peregrine dataset from a public Hugging Face copy (9.6 GB, each checked against
  its size and SHA-256 sum). torchvision downloads the ImageNet weights of
  the two encoders at first use.
- Disk space. The complete working copy, with the downloads, the extracted
  images, the cached features and the trained weights, occupied about 15 GB.
- Run time. The training times recorded for the 307 runs sum to about 30
  hours on the machine named below, on which several runs trained in
  parallel. This figure excludes the downloads, the feature extraction and
  the explanation stage.
- Interruptions. For the same reason, an interrupted command can be started
  again, and the downloads skip files that are present and intact.
- Determinism. The number of PyTorch threads is fixed in `config.yaml` because it
  changes the order of floating-point operations. With the same machine,
  thread count and package versions, a repeated training run reproduced its
  predictions exactly. On other hardware the trained models, and with them
  the predictions, can differ slightly from the distributed ones.

## Using the functions with other data

Threshold from a few labeled layers. The study recommends setting the
decision threshold of a PB model for each new build from a small labeled
sample that contains both classes. The study did not evaluate whether such
a sample can also show that the ranking of the model has failed on the
build. The input is a CSV file with one row per layer, the predicted defect
probability and a label for the layers that were inspected.

```powershell
.venv\Scripts\python examples\reset_threshold.py
.venv\Scripts\python examples\reset_threshold.py my_build.csv --label-column label --out decisions.csv
```

The first command uses the distributed predictions of a PB-only model on
build job 1, which it did not see in training. The second sets the threshold
from the labeled rows of `my_build.csv` and writes the decision for every
layer.

Block splits with buffer layers. The input is a CSV file with one row per
layer and the columns `job`, `counter` and a label column with 1 or 0.

```powershell
.venv\Scripts\python examples\split_layers.py
.venv\Scripts\python examples\split_layers.py my_layers.csv --label-column label --out my_split.csv
```

The first command splits the distributed layer index and checks that the
result equals the primary split of the study. Both scripts explain their
options with `--help`. The functions are `reset_threshold` in
`src/thresholds.py` and `assign_block_splits` in `src/data/splits.py`, and
`python -m unittest discover tests` runs their tests.

## Repository layout

```text
reproduce.py            regenerate and check the reported files, or run the complete pipeline
run_all.py              stages of the complete pipeline, in order
config.yaml             shared settings of the stages
requirements.txt        pinned versions of the packages and of their dependencies
REPRODUCIBILITY.md      protocol behind the reported numbers
DATASET_NOTES.md        findings of the dataset audit and the handling rules
scripts/                numbered pipeline stages
src/                    data handling, models, training, explanation methods, severity index, thresholds
examples/               the two examples for other data
tests/                  tests of the functions used by the examples and of the severity and saliency measures
data/processed/         layer index, severity labels, split configurations
results/                run records, per-layer predictions, analyses, summaries
publication_assets/     tables and figures generated from the results
SHA256SUMS              checksums of the distributed files
```

## Data and licenses

- The code is released under the MIT license (`LICENSE`).
- The dataset of Yin et al. is available from Zenodo under the CC BY 4.0
  license (https://doi.org/10.5281/zenodo.14996806). Its image files are not
  redistributed here. The repository holds the layer index derived from its
  file names and annotation boxes, and the example explanation maps under
  `publication_assets/` show six of its layers.
- The Peregrine dataset, version 2023-11, is described at
  https://doi.org/10.13139/ORNLNCCS/2001425, where its terms of use can be
  found. Its files are not redistributed here. The repository holds the list
  of the sampled layers, the labels derived from the per-layer class pixel
  counts and the predictions for these layers.

## Tested environment

The reported results and this quick start were run on Windows 11 with an
Intel Core Ultra 7 155U processor (CPU only) and Python 3.12.10, with the package
versions of `requirements.txt` (PyTorch 2.14.0, torchvision 0.29.0, scikit-learn
1.9.0). The quick start was also run from the release archive in a new
virtual environment on the same machine. Other operating systems and Python
versions were not tested.

## Citation

`CITATION.cff` holds the citation data of this repository.
