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
  from the distributed per-layer predictions and analysis files, and then
  checks that every regenerated file is identical to the distributed one. It
  needs no dataset and trains no model.
- The complete pipeline, from the download of the two datasets to the
  figures.
- The records of the study, namely the configuration, the layer index with
  the block splits of all configurations, and the record and per-layer test
  predictions of all 535 training runs, those of the Peregrine builds without
  layer numbers.
- Two functions that can be used with other data, each with an example. One
  sets the decision threshold of a classifier from a few labeled layers of a
  new build, and the other splits the layers of several builds into blocks
  with buffer layers.
- A script that rebuilds the per-layer values of the Peregrine builds, which
  are not redistributed, from a copy of the dataset and checks every rebuilt
  file against the checksum of the file from which the reported results were
  computed.

All computation runs on the local machine. Nothing is uploaded. The only
network access is the download of the two datasets and of the pretrained
encoder weights by the complete pipeline and the download of Peregrine files
and of their file listing when their per-layer values are rebuilt.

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
These systems were not tested, and on them pip may install a different build
of PyTorch with dependencies that `requirements.txt` does not pin.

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
  the defect score, the sigmoid output of the model. It measures how well a
  model ranks the layers and does not depend on a threshold. Higher is
  better. The score is not a calibrated probability that a layer is
  defective.
- Severity MAE is the mean absolute error of the predicted severity index in
  index points. The index runs from 0 to 100, is computed from the geometry
  of the annotation boxes and is not a measured material property. Lower is
  better.

In these runs, no fusion model reached a higher balanced accuracy or ROC-AUC
than the PB-only ResNet-18 model with a 95% interval that excludes zero in
any split configuration. A ridge regression on the frozen PB features had a
mean severity MAE of 7.27, lower than that of every model in
the table. These models keep the training epoch with the highest validation
balanced accuracy, whereas the setting of the ridge regression is chosen on
the validation MAE. Retrained with the epoch of the lowest validation MAE,
late fusion reached a mean MAE of 7.24 and the PB-only
ResNet-18 model 7.36 (`results/summary/control_summary.csv`).
In that control, late fusion was better than the PB-only model with a 95%
interval that excludes zero in all three metrics on split configuration 1
and in severity MAE on configuration 2, and no fusion model was better in
any other comparison (`results/summary/control_comparisons.csv`).

Transfer of the PB-only ResNet-18 model to a build job that was held out in
full (mean over three training seeds). Early stopping used either the
validation blocks of split configuration 1 that lie in the two training jobs
or validation blocks chosen by the same rule from the two training jobs alone.
Configuration 1 was selected with the labels of all three jobs, so the second
choice keeps the labels of the held-out job out of the training entirely.

| Validation blocks | Held-out job | ROC-AUC | Balanced accuracy at 0.5, all layers | At 0.5, remaining layers | Threshold set from 10 labeled layers, remaining layers | Best single threshold, remaining layers |
|---|---|---|---|---|---|---|
| Split configuration 1 | 1 | 0.864 | 0.566 | 0.566 | 0.748 | 0.802 |
| Split configuration 1 | 2 | 0.901 | 0.517 | 0.517 | 0.771 | 0.824 |
| Split configuration 1 | 3 | 0.896 | 0.504 | 0.504 | 0.774 | 0.836 |
| Training jobs only | 1 | 0.729 | 0.633 | 0.633 | 0.649 | 0.695 |
| Training jobs only | 2 | 0.868 | 0.505 | 0.505 | 0.747 | 0.792 |
| Training jobs only | 3 | 0.883 | 0.503 | 0.503 | 0.768 | 0.825 |

- ROC-AUC and the first balanced accuracy are measured on all layers of the
  held-out job.
- The last three columns are measured on the same layers, those that remain
  after 10 labeled layers of the job have been drawn, and are means over 500
  random draws. They give the balanced accuracy at the threshold 0.5, at a
  threshold set from the labels of the 10 drawn layers, and at the single
  threshold that is best for the remaining layers themselves, which uses
  their labels and serves only as an upper reference.

With the validation blocks of configuration 1, the model ranked the layers
of an unseen job well, but at the threshold 0.5 it classified them little
better than a constant decision, and a threshold set from 10 labeled layers
of the job closed most of the gap to the best single threshold. With
validation blocks chosen from the training jobs alone, it ranked the layers
of job 1 clearly less well (ROC-AUC 0.729), and the new
threshold closed less than half of a smaller gap there, so the ranking on a
new job depends on which training layers decide when training stops. `REPRODUCIBILITY.md` describes the protocol behind every
number, and `results/summary/` holds the summaries with their intervals.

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
- Run time. The training times recorded for the 535 runs sum to about 37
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

## Per-layer values of the Peregrine builds

The repository does not redistribute per-layer values taken from the
Peregrine dataset, such as the labels of the sampled layers and the
gray-level statistics of their images, nor the list of the sampled layers,
which depends on their labels. The 30 prediction files of the external
builds hold the build and the predicted score of every test layer, in the
order of the study, but not its layer number. The stage `restore` of
`scripts/12_external_builds.py` rebuilds these values from a copy of the
dataset and compares every rebuilt file with a checksum, listed in
`results/external_builds/withheld_files.csv`, of the file from which the
reported results were computed. The checksums are keyed SHA-256 sums
(HMAC-SHA-256) whose key is derived from the content of
`info/anomaly_stats.csv`, so that they can be checked only with a copy of
the dataset.

```powershell
.venv\Scripts\python scripts\12_external_builds.py --stage restore --labels-only
.venv\Scripts\python scripts\12_external_builds.py --stage restore
.venv\Scripts\python scripts\12_external_builds.py --stage restore --source D:\Peregrine
```

The first command downloads the class pixel counts of all layers
(`info/anomaly_stats.csv`, 0.9 MB), draws the sample of the study again,
takes the sizes and SHA-256 sums of its files from the file listing of the
Hugging Face copy and rebuilds the list of the sampled layers with their
labels (`sample.csv`). The second command also downloads the 400 sampled
layer files (9.6 GB) to `data/external/peregrine/` and rebuilds the
gray-level statistics of their images (`layers.csv`) and the comparison of
the masks in these files with the class pixel counts
(`mask_count_check.csv`). The third command reads the files from a local
copy of the dataset in the folder layout of the Hugging Face copy
(`info/anomaly_stats.csv` and files such as
`data/build/1/layer_0100.parquet`) and downloads only the files that it does
not find there. The rebuilt files are written to `results/external_builds/`,
where `.gitignore` excludes them from version control, and no distributed
file is changed. The script also completes each of the 30 prediction files
in memory with the layer numbers and labels of its rows and compares the
completed file with its checksum. It ends with the line `RESTORE PASSED`
when every rebuilt file is identical to the file of the reported results.
Afterwards `scripts/99_validate_artifacts.py` also recomputes the metrics of
the 30 external-build runs from their prediction files. After the second or
the third command, `scripts/12_external_builds.py --stage analyze`
regenerates the analysis files of the external builds, except the build
separability, which needs the image features of the complete pipeline.

## Using the functions with other data

Threshold from a few labeled layers. The study recommends setting the
decision threshold of a PB model for each completed build from a small
labeled sample that is drawn across the build and contains both classes. The study did not evaluate whether such
a sample can also show that the ranking of the model has failed on the
build. The input is a CSV file with one row per layer, the defect score of
the model and a label for the layers that were inspected.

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
- The Peregrine dataset, version 2023-11, is published by Oak Ridge National
  Laboratory at https://doi.org/10.13139/ORNLNCCS/2001425. Its files and the
  per-layer values taken from them are not redistributed here. The
  repository holds the scores that the models predicted for the sampled
  layers, without the layer numbers, and summary statistics per build, and
  `scripts/12_external_builds.py --stage restore` rebuilds the per-layer
  values from a copy of the dataset.

## Tested environment

The reported results were computed on Windows 11 with an Intel Core Ultra 7 155U processor
(CPU only), 16 GB of memory and Python 3.12.10, with the package versions of
`requirements.txt`. PyTorch was the build 2.14.0+cpu from the CPU package index of PyTorch
(https://download.pytorch.org/whl/cpu), with torchvision 0.29.0 and scikit-learn
1.9.0. `requirements.txt` pins PyTorch 2.14.0 without the build suffix, so the
quick start installs PyTorch from the Python Package Index. The quick start was run in this way
from the release archive in a new virtual environment on the same machine. Retraining the models
with that build of PyTorch was not tested. The encoders use the torchvision weights
IMAGENET1K_V1 of ResNet-18 and IMAGENET1K_V1 of EfficientNet-B0. Other operating systems and
Python versions were not tested.

## Citation

`CITATION.cff` holds the citation data of this repository.
