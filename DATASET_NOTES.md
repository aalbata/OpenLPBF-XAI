# Dataset notes

These notes list what the audit of the source dataset found
(`scripts/01_audit_dataset.py`, `scripts/13_annotation_alignment.py`) and the
handling rules that follow from it. Anyone who reuses the dataset meets the
same points.

## Source

X. Yin, J. S. Akmal, M. Salmi and R. Björkstrand, "Annotated Image Dataset
for defects detection in Laser Powder Bed Fusion", Zenodo, 2025,
[10.5281/zenodo.14996806](https://doi.org/10.5281/zenodo.14996806), CC BY 4.0.
The image files are not redistributed in this repository;
`scripts/00_download_zenodo.py` downloads the three archives and checks them
against the MD5 sums of the record.

The dataset holds 2,638 powder-bed (PB) images of 1280 x 1024 pixels and 2,674
optical tomography (OT) images of 2000 x 2000 pixels from three build jobs, with
5,001 annotation boxes in 1,530 PB annotation files and 4,339 boxes in 1,124 OT
annotation files. It also holds both image sets cropped to the build plate
(PB 1096 x 754, OT 1660 x 1611 pixels), which this study uses as model input.

## Layer pairing

PB and OT files are paired by the job identifier and the layer counter in
their file names. This gives 2,636 layers with both images; 2 PB images and
38 OT images have no partner.

The pairing supports analyses at the level of layers. It does not register
the two images to each other, and the dataset provides no transformation
between them. On the layers annotated in both modalities, the positions of
the PB boxes and of the OT boxes correlate weakly
(`results/annotation_registration.csv`).

The dataset record states that PB images were taken before and after the
exposure of each layer. The released files contain one PB image per layer
counter, so pairs of images taken before and after exposure are not
available.

## Annotation files

- The annotation files of the cropped images keep the size of the original
  images in their size fields, while their box coordinates refer to the
  cropped frame. The pipeline uses the true sizes of the cropped images.
- One PB box of the original annotations has zero width and is missing from
  the cropped set (5,000 instead of 5,001 boxes), so one PB annotation file of the
  cropped set holds no box. Two OT annotation files hold no box either.
- An image counts as annotated when its annotation file holds at least one
  box of positive area. The images of these three files therefore count as
  not annotated, which leaves 1,529 annotated PB images and 1,122 annotated OT
  images.

Of the paired layers, 1,090 are annotated in both modalities, 438 in the PB
image only, 15 in the OT image only and 1,093 in neither.

## Classification subset

The classification subset of the dataset is not used. Its defect-free class
consists of full frames and its defect class of crops of varying size, so the
image size reveals the label. The pipeline builds the layer labels from the
presence of annotation boxes on the full cropped frames.

## What the two modalities mark

All PB boxes carry the class "defects" and mark visible anomalies of the
powder bed. All OT boxes carry the class "overheated" and mark overheated
regions. The two classes describe related but different phenomena.
Agreement between the modalities is therefore defined at the level of the
layer (both images annotated), and the overlap of PB and OT boxes is not
used.

## Splits

The dataset defines no division into training and test data. Consecutive
layers look alike, so the pipeline splits every job into blocks of
consecutive layers with buffer layers between blocks of different sets
(`src/data/splits.py`, `REPRODUCIBILITY.md`).

## Severity index

The severity index is computed from the annotation boxes of a layer, namely
their total area, the area of the largest box, their number and the presence
of annotations in both modalities
(`publication_assets/severity_definition.md`). It grades how strongly a layer
is annotated. It is not a measured material property, an expert grade or a
measure of the quality of the finished part.
