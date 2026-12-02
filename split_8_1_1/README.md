# Fixed image-group split for Dataset

This is a **new prospective split** created on 2026-12-02. It does not reconstruct the split used to train previously saved models.

| Subset | Files | Percentage | Use |
| --- | ---: | ---: | --- |
| Training | 485 | 79.9012% | Parameter fitting and training augmentation |
| Validation | 61 | 10.0494% | Checkpoint selection and hyperparameter development |
| Test | 61 | 10.0494% | Final evaluation after the protocol is fixed |

## Protocol

The dataset contains 607 PNG files and 579 distinct decoded RGB pixel contents. All original files are retained. The 28 exact-duplicate pairs are grouped before splitting. Nonidentical images of the same size are also connected when their 64-bit pHash distance is at most 8, dHash distance is at most 12, and Pearson correlation of 32×32 grayscale thumbnails is at least 0.93. There are 27 such near-duplicate links and 554 connected image groups in total.

Groups are allocated as complete units using a fixed random seed of **42**. Allocation is stratified by aspect ratio and foreground-area quartiles derived from the associated binary masks. Largest-remainder integer allocation gives 485/61/61 files. The eight 640×480 images are distributed 6/1/1; square images are balanced across foreground-area strata.

Physical meter IDs and acquisition-sequence IDs are unavailable. The checks establish disjoint filenames, disjoint exact pixel contents, and disjoint detected image groups; they do not certify complete physical-meter separation.

Use the same frozen split for all compared models and all training seeds. Apply random training augmentation only after splitting. Validation and test images are evaluated without random training augmentation. Select checkpoints and tune development choices using validation data; keep the test set out of those decisions.

## Files and paths

- `train.txt`, `val.txt`, `test.txt`: image filenames relative to the **parent Dataset directory**, one per line.
- `split_manifest.csv`: per-file assignment, image group, stratum, dimensions, foreground fraction and hashes.
- `image_groups.csv`: complete image-group memberships.
- `pairs_to_keep_together.csv`: exact/near-duplicate links and similarity measurements.
- `image_metadata.csv`: frozen inventory and foreground-area metadata used by the generator.
- `split_summary.json`: counts, ratios, checks and runtime versions.
- `source_image_mapping.csv`: content-based matches to the original `searchobj` image and binary-mask paths.
- `original_partition_overlap.csv`, `source_audit.json`: overlap checks on the old source folders.
- `train_unique.txt`, `val_unique.txt`, `test_unique.txt`: optional exact-pixel-deduplicated views containing 462/58/59 files. These differ from the default 607-file protocol; report the counts actually used.

The files in `audit/` document image inspection and are not training inputs.

## Reproduction

Install NumPy and Pillow, then run `generate_split.py` directly. The generator reads the PNG files from its parent directory, verifies image hashes, constructs image groups, and writes the lists here. It does not move or edit original images. The runtime used for the supplied split is recorded in `split_summary.json`.

## Relationship to earlier experiments

All 607 images match the original `searchobj/data/images` folders, which contained 485 training, 60 validation and 62 test files. Twelve exact-content groups crossed those original partitions; seventeen groups crossed when the detected near-duplicate links were included. Both overlap counts are zero in this new split.

The source masks are binary PNG masks. This inventory is not, by itself, a historical manifest for the paper's four-class component-segmentation experiments. Models trained on images now assigned to the test set require retraining under the new protocol before that test set can be treated as an independent final evaluation.
