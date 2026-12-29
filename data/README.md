# Local dataset

`cifar10_classroom_subset.zip` is the small, balanced classroom subset supplied in the bootcamp repository at `week4/day1/03_cnns/data/`. It contains 1,200 train/validation images and 300 separate held-out test images (10 CIFAR-10 classes, RGB 32×32).

The archive is included in the local assignment ZIP so the project can be trained without downloading the dataset. It is ignored by Git and must not be committed to the public assignment repository. The training script extracts `cifar10_subset.npz` automatically on first run; the extracted file is also ignored.
