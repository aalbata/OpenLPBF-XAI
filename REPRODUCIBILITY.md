# Reproducibility protocol

This document describes the protocol implemented by the code, the
configuration and the result files of this repository. It covers the data,
the splits, the models, the training settings, the evaluations and the files
from which the reported numbers are computed.

## 1. Dataset and layer pairing

The source dataset of Yin et al. (Zenodo, DOI 10.5281/zenodo.14996806) holds
three build jobs of 316L stainless steel printed on an EOS M290, with powder-bed
(PB) images and optical tomography (OT) images indexed by a per-job layer
counter. The audit (`scripts/01_audit_dataset.py`) finds

- 2,638 PB images and 2,674 OT images,
- 2,636 layers with both images (paired layers),
- 2 PB images and 38 OT images without a partner image.

An image counts as annotated when its annotation file holds at least one box
of positive area, which gives 1,529 annotated PB images and 1,122 annotated OT
images. Among the paired layers,

- 1,090 are annotated in both modalities,
- 438 are annotated in the PB image only,
- 15 are annotated in the OT image only,
- 1,093 have no annotation.

Pairing is defined by the layer counter. The PB and OT images come from
different cameras and are not registered to each other, and their annotation
boxes mark different phenomena, so the boxes of one modality are never used
as targets for the other. `scripts/13_annotation_alignment.py` measures how
the annotations of the two modalities relate across layer offsets of up to
10 layers and in image position. `DATASET_NOTES.md` lists the handling rules
that follow from the audit.

## 2. Prediction targets

Layer label. A paired layer is positive when at least one of its two images
carries an annotation box. The classification task therefore predicts
annotation presence at the layer level.

Severity index. A deterministic score on [0, 100] computed from the boxes of
both images (`src/severity.py`):

```text
severity = 100 * (0.40 * t_area + 0.25 * t_largest + 0.20 * t_count + 0.15 * t_agree)

t_area    = clip(max(PB_total_frac, OT_total_frac) / 0.15, 0, 1)
t_largest = clip(max(PB_largest_frac, OT_largest_frac) / 0.08, 0, 1)
t_count   = 1 - exp(-(n_PB + n_OT) / 4)
t_agree   = 1 when both images are annotated, otherwise 0
```

`*_total_frac` is the sum of the box areas divided by the image area (the
areas of overlapping boxes are added, so an overlap is counted once for each
box), `*_largest_frac` the share covered by the largest box and `n_*` the
number of boxes. The index is rounded to three decimals. It summarizes
annotation geometry and the presence of annotations in both images. It is
not a measured material property and not an expert defect grade. The
saturation points and the count scale were set after the annotation
statistics of the dataset had been inspected, and the weights follow no
external standard; the five alternative definitions under `severity_variants` in `config.yaml` (equal
weights, no agreement term, area terms only, both area caps raised by half,
both area caps halved) test whether the ranking of the models depends on
them.

## 3. Block splits within each job

Within each job, the layers, ordered by counter, are cut into ceil(n / 80)
contiguous blocks of nearly equal size, and the blocks are assigned to
training, validation and test with the fractions 0.70, 0.15 and 0.15. At
every boundary between blocks of different splits, 3 layers on each side
are excluded (buffer layers), so that a defect that persists over neighboring
layers cannot appear in two splits.

Selection rule (`src/data/splits.py`). 500 candidate assignments are
drawn with the seeds 17 to 516. Each candidate receives a balance score.
Visiting the splits in the order training, validation, test, the score keeps
the running maximum of the absolute difference between the positive rate of
the split and the overall positive rate, and after each split adds 0.1 times
the absolute difference between the split's share of non-buffer layers and
its target fraction. Lower scores are better and ties are broken by candidate
order. Labels enter only through these split-level rates; no layer is moved
because of its own label.

Split configurations. The 5 best candidates form the split configurations
of the repeated runs (`scripts/08_repeated_runs.py --stage splits`).
Configuration 1, the best candidate (seed 459, score 0.0096), is the primary split,
with 1,680 training, 428 validation and 420 test layer pairs and 108 layer pairs in
buffers. Every configuration has 6 test blocks and between 417 and 422 paired test
layers. `results/repeated/split_configurations.csv` lists the seed, score, sizes and
positive rates of each configuration, and
`data/processed/split_configurations.csv` gives the assignment of every layer.

Single-sensor models also use the images of their modality that have no
partner image, in the split of the block they belong to. All models are
scored on the paired test layers of the configuration.

## 4. Leave-one-job-out evaluation

Each of the three folds holds out one job in full as the test set, buffer
layers included. In the two remaining jobs, the validation blocks of the
primary split drive early stopping and all other layers (training, test and
buffer layers of the primary split) are used for fitting. The five models
listed under `models.lojo` in `config.yaml` are trained in every fold with
every training seed. `scripts/09_severity_references.py` fits three kinds of
severity reference that train no neural network on the same training layers
of every fold, with their settings chosen on the same validation layers: the
mean index of the training layers, and ridge regression and gradient
boosting on the frozen pooled ResNet-18 features of the PB image, the OT
image or both (`results/references/lojo_reference_metrics.csv`).

The primary split was selected with a balance score computed over all three
jobs, so the labels of the held-out job had an indirect part in choosing the
validation blocks of a fold. The control stage `lojosplit` of
`scripts/08_repeated_runs.py` therefore repeats every fold with validation
blocks chosen by the same selection rule (500 candidates, the same seeds)
from the two training jobs alone (`results/repeated/lojosplit_runs.csv`).

`scripts/10_cross_job_analysis.py` resets the decision threshold from
n = 10, 20 or 50 labeled layers of the held-out job. For each job and n it
draws 500 random sets of layers, the same sets for every model and seed, and
draws again when a set holds a single class. The threshold is chosen from the
labels of the drawn layers alone (`src/thresholds.py`). A layer is classified
as defective when its defect score, the sigmoid output of the model, is at
least the threshold. The candidates are the midpoints between consecutive
distinct scores of the drawn layers and the two constant decisions (every
layer defective, no layer defective), which together give every division of
the drawn layers that a single threshold can make. The candidate with the
highest balanced accuracy on the drawn layers is used, with balanced accuracy
compared exactly as the integer TP * N + TN * P. When several candidates
reach the maximum, the median of them in increasing order is used, and for
an even number the lower of the two central ones, so the chosen threshold
always reaches the maximum. Balanced accuracy is then measured on the
remaining layers of the job at the fixed threshold of 0.5, at the new
threshold and, as an upper bound that uses the labels of these layers, at
the best single threshold for them (`results/cross_job/threshold_reset.csv`).
The same script writes the ranking diagnostics, the gray-level statistics of
the images and the separability of the jobs in the frozen features. Run with
`--control lojosplit`, it repeats the threshold reset for the runs of the
control stage `lojosplit`, with the same draws of labeled layers
(`results/cross_job/threshold_reset_lojosplit.csv`).

## 5. External builds of a second machine

`scripts/12_external_builds.py` tests a powder-bed classifier of the same
design as the PB-only ResNet-18 model on the 5 builds of the Peregrine
v2023-11 dataset of Oak Ridge National Laboratory (DOI
10.13139/ORNLNCCS/2001425), printed in 316L on a Concept Laser M2. The files
are read from the public Hugging Face copy `ppak10/Peregrine-Dataset-v2023-11`
at commit `987d36da0fcb1e28fccb32077261d31bff3e64d6`, and the size and SHA-256 of every
downloaded file are checked.

A layer is positive when the pixels that the dataset's segmentation network
assigns to recoater hopping, recoater streaking, incomplete spreading,
swelling and super-elevation together cover more than 0.5% of the image,
that is at least 16,965 of its 3,392,964 pixels. Per build, 40 positive and 40 negative layers are
sampled. Two protocols are scored on the same layers.

- Unseen build: train and validate on the other four builds, test on the
  held-out build.
- Mixed builds: five folds stratified by build and class, so that every
  training set contains layers of every build.

Each protocol runs with every training seed (30 runs in all). The analysis
reports, per build, ROC-AUC and balanced accuracy at 0.5, the difference
between the protocols with 95% bootstrap intervals (2,000 resamples of the
layers, stratified by class), the threshold reset of Section 4 from 10 or 20
labeled layers of the unseen build (500 draws, scored on the remaining 70 or
60 layers, `threshold_reset.csv`), the separability of the builds in
the frozen features, and the ROC-AUC of the layer number and of the mean gray
level of the image as scores for the label. `label_counts.csv` holds the
numbers of imaged, positive and negative layers of every build for each
examined label threshold. Because the labels are network
predictions, the results measure agreement with that network.

No image, image feature or per-layer value of the dataset is redistributed,
and neither is the list of the sampled layers, which depends on their
labels. With the seed of the draw and the class counts of
`label_counts.csv`, the layer numbers of the sample would show most labels.
The prediction files of the 30 runs hold the build and the predicted score
of every test layer, in the order of `layers.csv`, but not its layer number.
The stage `restore` rebuilds the withheld files from a copy of the dataset,
namely `sample.csv` (the sampled layers and the reserve layers, 5 per build
and class, with their labels and the sizes and SHA-256 sums of their files),
`layers.csv` (the gray-level statistics of the images of the sampled layers)
and `mask_count_check.csv` (the differences between the class pixel counts
of the masks in the layer files and the counts of `info/anomaly_stats.csv`).
It draws the sample again from `info/anomaly_stats.csv` with the seed of the
study and takes the sizes and SHA-256 sums of its files from the file
listing of the Hugging Face copy. It compares every rebuilt file, and every
prediction file completed in memory with the columns `layer` and `y_true`,
with its checksum in `withheld_files.csv`. These checksums are HMAC-SHA-256
values whose key is the SHA-256 of a fixed prefix followed by the content of
`info/anomaly_stats.csv` (`src/withheld.py`), so that without a copy of the
dataset they cannot confirm a guess of a withheld file. The restore changes
no distributed file; the stage `analyze` and the validation script complete
the prediction files in the same way when they read them. With
`--labels-only` it reads `info/anomaly_stats.csv` alone and rebuilds
`sample.csv`.

## 6. Models

| Model | Input | Fusion |
|---|---|---|
| PB ResNet-18, OT ResNet-18 | pooled features of one modality | none |
| PB EfficientNet-B0, OT EfficientNet-B0 | pooled features of one modality | none |
| Early fusion | 7 x 7 ResNet-18 feature maps of both modalities | maps concatenated along the channels, two convolution layers, pooling |
| Late fusion | ResNet-18 feature maps of both modalities, averaged over the spatial positions | one head per modality, logits and severity outputs combined with learned convex weights |
| Cross-attention fusion | 7 x 7 ResNet-18 feature maps of both modalities | 49 + 49 tokens and a class token, 2 transformer blocks with joint self-attention |

The encoders are ImageNet-pretrained and frozen. Their features are computed
once and cached, and only the prediction heads and fusion modules are
trained. Every model ends in a head of the same design (late fusion has one
per modality), a hidden layer of 256 units with dropout followed by a defect
logit and a severity output. The dropout rate of the head is 0.3, except in
the cross-attention model, whose head uses the rate of its transformer
blocks. The cross-attention model uses a token dimension of 192, 4 attention
heads and a dropout rate of 0.1. The end-to-end image models in `src/models` are
used by the explanation stage, which needs gradients through the encoders.

## 7. Training

| Setting | Value |
|---|---|
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0001 |
| Batch size, epochs | 64, at most 60 |
| Early stopping | validation balanced accuracy, patience 12; the control stage `sevsel` selects the epoch on the validation severity MAE instead |
| Loss | binary cross-entropy with positive-class weight from the training set, plus Smooth L1 on severity / 100 |
| Input | cropped images of the dataset (three-channel files in both modalities), resized to 224 x 224, ImageNet normalization, no augmentation |
| Training seeds | 17, 18 and 19 (17 is the primary seed) |
| PyTorch threads | 3 |

The training seed sets the initialization, the dropout masks and the order of
the training batches; the split configuration sets which blocks form the
training, validation and test sets. With the same thread count, machine and
software versions, training is deterministic. Configuration 1 with seed 17
in `scripts/08_repeated_runs.py` repeats the primary runs of
`scripts/03_train_models.py`, and `scripts/99_validate_artifacts.py` checks
that the two sets of predictions are identical.

## 8. Run coverage

| Script | Runs | Output |
|---|---|---|
| `03_train_models.py` | 7 models on the primary split and 5 models in each of the 3 leave-one-job-out folds, seed 17 | `results/model_metrics.csv`, `results/predictions/` |
| `08_repeated_runs.py --stage main` | 7 models x 5 split configurations x 3 seeds | `results/repeated/main_runs.csv` |
| `08_repeated_runs.py --stage lojo` | 5 models x 3 folds x 3 seeds | `results/repeated/lojo_runs.csv` |
| `08_repeated_runs.py --stage severity` | 7 models x 5 alternative severity definitions x 3 seeds, primary split | `results/repeated/severity_runs.csv` |
| `08_repeated_runs.py --stage paired` | control: the 4 single-sensor models x 5 split configurations x 3 seeds and the 2 single-sensor models x 3 leave-one-job-out folds x 3 seeds, trained and validated on the paired layers only | `results/repeated/paired_runs.csv` |
| `08_repeated_runs.py --stage sevsel` | control: 7 models x 5 split configurations x 3 seeds, stopping epoch selected on the validation severity MAE | `results/repeated/sevsel_runs.csv` |
| `08_repeated_runs.py --stage lojosplit` | control: 5 models x 3 folds x 3 seeds, validation blocks chosen from the two training jobs alone | `results/repeated/lojosplit_runs.csv` |
| `09_severity_references.py` | simple severity references, every configuration and every leave-one-job-out fold | `results/references/` |
| `12_external_builds.py` | 1 model x 2 protocols x 5 folds x 3 seeds | `results/external_builds/` |

Every run writes its per-layer test predictions, so every metric can be
recomputed from the prediction files. For the external builds this needs the
layer numbers and labels that the stage `restore` of Section 5 rebuilds. The run records hold the test metrics
rounded to four decimals; the summaries, the tables and the reported values
use the metrics recomputed at full precision from the prediction files
(`exact_records` in `src/training/metrics.py`). The three control stages were added
after the results of the other stages had been obtained. They test whether
the main comparisons depend on the training layers of the single-sensor
models, on the selection of the stopping epoch and on the choice of the
validation blocks of the folds, and they do not replace the runs of the
other stages.

The 535 training runs consist of the 22
primary runs of `03_train_models.py`, 255 runs of the
stages `main`, `lojo` and `severity`, 30 runs on the
external builds and 228 control runs. The primary runs
are repeated by design: the runs with seed 17 of the stage
`main` on configuration 1 and of the stage `lojo` reproduce them with
identical predictions, so 513 of the runs are distinct.
The severity references of `09_severity_references.py` are fitted without
training a network and are not counted as runs.

## 9. Intervals

`scripts/11_summarize_repeated.py` computes 95% percentile intervals with a
paired bootstrap over chunks of 10 consecutive test layers inside each test
block (2,000 replicates). In every replicate, the difference between two models
is computed for each training seed on the same resampled layers and then
averaged over the seeds. One interval is computed per split configuration.
The intervals are not adjusted for multiple comparisons. The last chunk of a
block can hold fewer layers.

The same script writes further summaries.

- `interval_sensitivity.csv` repeats the intervals of the main comparisons
  with chunks of 20 and 40 layers and with whole test blocks as the resampled
  unit, and counts the comparisons whose interval excludes zero.
- `position_reference.csv` scores, per split configuration, a reference that
  uses no image and gives every test layer the label of the nearest training
  layer of its job. It also gives the number of test blocks, the share of the
  defective paired test layers whose run of consecutive annotated layers also
  reaches a training layer, the median distance in layers from a paired test
  layer to the nearest training layer of its job, and the number of distinct
  paired layers tested in configurations 1 to the current one.
- `layer_position.csv` holds, per job, the ROC-AUC of the layer number as a
  score for the label and the number of runs of consecutive paired layers
  with the same label.
- `severity_order_stability.csv` holds Kendall's tau between the orderings of
  the models by severity error for pairs of training seeds on configuration 1
  and for pairs of split configurations.
- `threshold_reset_summary.csv` holds, per held-out job, model and number of
  labeled layers, the balanced accuracy on the remaining layers at 0.5, at
  the new threshold and at the best single threshold, and the share of draws
  in which the new threshold flagged every layer or none.
  `threshold_reset_lojosplit_summary.csv` holds the same values for the runs
  of the control stage `lojosplit`.
- `control_summary.csv` sets the mean metrics of every control stage against
  those of the original runs of the same models on the same test layers, and
  `control_comparisons.csv` holds the paired intervals of the control
  comparisons, computed with the bootstrap replicates of the original
  comparisons they are set against.

## 10. Explanation analysis

`scripts/04_evaluate_xai.py` scores

- Grad-CAM on the PB-only and OT-only ResNet-18 models,
- Integrated Gradients on the same models (64 steps, ImageNet mean image as
  the baseline),
- attention rollout on the cross-attention model (one map per modality),
- a uniform map as the reference,

on every annotated paired test layer of the primary split, 242 PB layers and
206 OT layers, so all methods are compared on the same layers. The reported
measures are the share of saliency inside the boxes (mass), the mass divided
by the share of the image covered by the boxes (concentration), the
pointing game (whether the maximum of the map lies in a box) and the
intersection over union between the boxes and the same number of
highest-saliency pixels. `results/xai_metrics.csv` also lists the
intersection over union at half of the maximum. Before scoring, the
end-to-end models are checked against the cached-feature predictions on
16 layers (`results/xai_verification.json`).

These measures describe agreement with the annotators' boxes (plausibility).
They do not test whether the model's decision depends on the marked regions.

## 11. Traceability

The numbers reported for this study are computed from these files.

- `results/dataset_audit.json`, `data/processed/index.csv`,
  `data/processed/severity_labels.csv`
- `results/repeated/split_configurations.csv`,
  `data/processed/split_configurations.csv`
- `results/model_metrics.csv` and `results/predictions/` (primary runs)
- `results/repeated/*_runs.csv` and `results/repeated/predictions/`
- `results/references/`
- `results/cross_job/`
- `results/external_builds/`, with the per-layer files that the stage
  `restore` rebuilds (Section 5)
- `results/xai_per_image.csv`, `results/xai_metrics.csv`,
  `results/xai_verification.json`, `results/xai_baseline.json`
- `results/annotation_alignment.csv`, `results/annotation_registration.csv`
- `results/summary/` (summaries and intervals)

The tables and figures are generated from these files by
`scripts/05_make_manuscript_tables.py` and `scripts/06_make_figures.py`. The
figure with the example explanation maps and the six examples under
`publication_assets/qualitative_examples/` are drawn from the images by
`scripts/04_evaluate_xai.py`.

## 12. Environment

The reported results were produced on Windows 11 with an Intel Core Ultra 7 155U processor
(CPU only) and 16 GB of memory, Python 3.12.10, PyTorch 2.14.0+cpu (the
build of the CPU package index of PyTorch, https://download.pytorch.org/whl/cpu), torchvision
0.29.0 and scikit-learn 1.9.0, with PyTorch limited to 3 threads.
`requirements.txt` pins the versions of all packages, PyTorch without its build suffix, so
`pip install -r requirements.txt` installs PyTorch 2.14.0 from the Python Package Index.
`reproduce.py` was run with that installation in a new virtual environment; the training runs
were made only with the build named above. The encoders use the
ImageNet weights of torchvision, IMAGENET1K_V1 for ResNet-18 and IMAGENET1K_V1 for
EfficientNet-B0, which torchvision downloads at first use and checks against
the hash in the file name.

| Weights file | Size (bytes) | SHA-256 |
|---|---|---|
| `resnet18-f37072fd.pth` | 46830571 | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |
| `efficientnet_b0_rwightman-7f5810bc.pth` | 21444401 | `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934` |

## 13. Scope

- The main benchmark and the leave-one-job-out folds use the three jobs of one
  public dataset. The test on the second machine trains and tests a model of
  the PB-only design on five builds of that machine, with labels predicted by
  that dataset's segmentation network. No model trained on the main dataset
  is applied to these builds.
- The encoders are frozen ImageNet encoders.
- The severity index is derived from annotation geometry. It is not a measure
  of porosity, density, mechanical performance or part qualification.
- The PB and OT annotations are paired by layer, not registered in space.
- The explanation measures assess plausibility, not faithfulness.
