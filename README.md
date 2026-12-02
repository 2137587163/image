# PMDR Pointer-Meter Images

This repository contains 607 PNG images of pointer meters, including industrial scenes with varied viewpoints and lighting conditions. Image filenames are preserved as `0.png` to `606.png`.

## Dataset split

This release provides a newly prepared, fixed image-group split for reproducible experiments. The [English split manifest](dataset_split.txt) lists the image filenames in each subset.

| Subset | Images | Purpose |
| --- | ---: | --- |
| Training | 485 | Model parameter optimization |
| Validation | 61 | Hyperparameter and checkpoint selection |
| Test | 61 | Final evaluation after model development |

The split is randomized at the image-group level using seed 42, with an approximate training:validation:test ratio of 8:1:1. Exact duplicates and detected near-duplicate images are kept in the same subset. All 607 image files are retained.

Use the same split for all compared models and training seeds. Apply training augmentation only to the training subset.

## Repository contents

- `0.png` to `606.png`: pointer-meter images.
- `dataset_split.txt`: English image lists and the split method.
