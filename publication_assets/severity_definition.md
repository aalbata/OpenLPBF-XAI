# Severity index definition

The severity index is a per-layer value in [0, 100] computed from the
geometry of the manual annotation boxes of the dataset of Yin et al.
(Zenodo, 10.5281/zenodo.14996806). It measures how strongly a layer is
annotated. It is not an expert-assigned material severity grade and holds
no information beyond the annotations. The models of the study predict the
index from the images, so no annotations are needed at inference time.

## Formula

```
severity = 100 * ( 0.40 * t_area
                 + 0.25 * t_largest
                 + 0.20 * t_count
                 + 0.15 * t_agree )

t_area    = clip( max(PB_total_area_frac, OT_total_area_frac) / 0.15, 0, 1 )
t_largest = clip( max(PB_largest_box_frac, OT_largest_box_frac) / 0.08, 0, 1 )
t_count   = 1 - exp( -(n_PB_boxes + n_OT_boxes) / 4.0 )
t_agree   = 1 if the layer is annotated in both modalities else 0
```

Area fractions are box areas divided by the area of the preprocessed
(cropped) image of the modality, 1096 x 754 pixels for PB and 1660 x 1611
pixels for OT.

## Reasons for the definition

- The area terms take the larger value of the two modalities, so the index
  follows the more strongly annotated image. Agreement between the
  modalities is counted once, through its own term, and not through
  averaging.
- Agreement is defined per layer. The PB and OT boxes of a layer are not
  spatially registered (results/annotation_registration.csv, written by
  scripts/13_annotation_alignment.py), and the two modalities mark
  different phenomena, the state of the powder surface and the light
  emitted by the melt. Overlap between PB and OT boxes is therefore not
  used.
- The caps (0.15 of the image area for the total area and
  0.08 for the largest box) and the count scale (4.0
  boxes) are fixed constants in config.yaml. The index of a layer therefore
  does not depend on other layers and can be computed for a single new
  layer.
- A layer without annotation in either modality scores 0.
- The 40 unpaired layers are scored from the available modality
  with an agreement term of 0 and are flagged in the column
  `severity_partial`.

## Distribution on this dataset

```
count    2676.00
mean       31.05
std        37.02
min         0.00
25%         0.00
50%        13.76
75%        58.85
90%        95.50
max        99.22
```

Share of each weighted term in the index summed over the annotated layers
(area, largest box, box count, agreement): 0.342, 0.211, 0.250, 0.197
