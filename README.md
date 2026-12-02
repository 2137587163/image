# PMDR Dataset

## Fixed 8:1:1 image-group split

A new, reproducible split of the 607 images is available in [`split_8_1_1`](split_8_1_1/).

| Subset | Images | File list |
| --- | ---: | --- |
| Training | 485 | [train.txt](split_8_1_1/train.txt) |
| Validation | 61 | [val.txt](split_8_1_1/val.txt) |
| Test | 61 | [test.txt](split_8_1_1/test.txt) |

The split uses seed 42 and keeps exact duplicates and detected near-duplicate image groups within one subset. Original images remain unchanged.

See the [split protocol and reproduction instructions](split_8_1_1/README.md), [per-image manifest](split_8_1_1/split_manifest.csv), and [generator](split_8_1_1/generate_split.py).

This is a new prospective split released on 2026-12-02. It does not establish which images were used to train or evaluate previously saved models.
