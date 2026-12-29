# Assignment 4 — CIFAR-10 Prediction Studio

## Route and task

**Route:** Transfer learning with a pretrained ResNet18.

**Task:** classify a small RGB image into one of the ten CIFAR-10 categories. One input is a colour image. The output is one of: airplane, automobile, bird, cat, deer, dog, frog, horse, ship or truck. The Streamlit interface displays the three highest-scoring labels.

This is a teaching demonstration, not a production classifier. It always chooses from these ten labels, even when an uploaded image does not belong to CIFAR-10.

## Dataset, source and terms

The project uses the balanced classroom subset supplied in the NED AI Bootcamp repository at `week4/day1/03_cnns/data/cifar10_classroom_subset.zip`. The archive contains 1,200 images for training/validation and 300 separate test images, across ten classes. Each image is RGB and 32 × 32 pixels. The subset is provided for this course exercise and is stored locally in `data/`.

The upstream dataset is [CIFAR-10, University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html). The supplied classroom archive does not include a separate licence file. Do not redistribute the dataset; consult the upstream dataset page for its current terms. No private or personal data is used.

### Labels

| ID | Label |
|---:|---|
| 0 | airplane |
| 1 | automobile |
| 2 | bird |
| 3 | cat |
| 4 | deer |
| 5 | dog |
| 6 | frog |
| 7 | horse |
| 8 | ship |
| 9 | truck |

## Data split and baseline

The training script uses a fixed seed (`42`) to make a stratified split of the 1,200 train/validation images. With the default `--per-class 30` setting:

- **Training:** 90 images per class (900 total).
- **Validation:** 30 images per class (300 total).
- **Held-out test:** 30 images per class (300 total), selected only from the separate test partition.

The validation baseline predicts the most frequent training class for every validation image. Because the selected training and validation subsets are balanced, its expected accuracy is 10%. The script calculates and records the actual validation baseline when it runs. The test split is not used for training, checkpoint selection or hyperparameter decisions; it is evaluated once at the end of a training run using the selected checkpoint.

## Model and training

- **Backbone:** ResNet18 initialized with `ResNet18_Weights.DEFAULT` (ImageNet-pretrained weights).
- **Classifier:** replace the original 1,000-output fully connected layer with a 10-output linear layer.
- **Default training mode:** freeze the ResNet18 feature extractor and train the new classifier head. Optional `--fine-tune` also unfreezes `layer4`.
- **Loss:** cross-entropy.
- **Optimizer:** AdamW.
- **Learning rate:** `0.0005`.
- **Batch size:** `16`.
- **Epochs:** `2` by default.
- **Seed:** `42`.
- **Device:** CUDA when available; otherwise CPU.

Training augmentation uses resize, random resized crop and random horizontal flip. Validation, test and inference use the deterministic preprocessing associated with the ResNet18 pretrained weights: resize/crop, tensor conversion and ImageNet normalization. Inference therefore uses the same evaluation preprocessing as validation and test.

## Setup

Use Python 3.10–3.12. From this project folder:

```bash
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The CIFAR-10 classroom archive is included in the local `data/` folder. The first training run extracts it automatically. The first model-training run also downloads the approximately 45 MB pretrained ResNet18 weights from PyTorch, so internet access is required unless those weights are already cached.

## Train, evaluate and save artifacts

Run from this folder:

```bash
python train.py --per-class 30 --epochs 2
```

For a smaller/faster run:

```bash
python train.py --per-class 10 --epochs 1 --batch-size 8
```

The training script saves these local files under `artifacts/`:

- `resnet18_cifar10_best.pt` — checkpoint selected by highest validation accuracy.
- `training_history.json` and `learning_curves.png` — training/validation loss and accuracy by epoch.
- `evaluation_results.json` — baseline, best validation result, held-out test metrics, class-wise metrics and representative errors.
- `confusion_matrix.csv` and `confusion_matrix.png` — held-out test confusion matrix.
- `test_predictions.csv` — actual and predicted label for each held-out test example.

The checkpoint is saved whenever validation accuracy improves. The held-out test set is not involved in this selection. The script reloads the best validation checkpoint before its final test evaluation.

## Run the Streamlit app

After training has created the checkpoint:

```bash
streamlit run app.py
```

The app lets the user upload a PNG/JPEG or choose one of the supplied sample images. It displays the top three labels and their model probabilities. If the checkpoint is missing, the app tells the user to run training first.

## Reusable inference

`inference.py` provides:

- `load_model()` — restores the saved checkpoint, model architecture, class labels and deterministic preprocessing.
- `predict_image(image, model, preprocessing, class_names, top_k=3)` — validates a PIL image and returns ranked label/probability dictionaries.
- `validate_image_upload(image)` — checks image type and dimensions.

## Results and error analysis

Run the training command above to generate the measured results. The script writes the validation baseline, best validation accuracy/epoch, held-out test accuracy, macro precision/recall/F1, per-class precision/recall/F1, confusion matrix and up to ten representative mistakes to `artifacts/evaluation_results.json` and related files.

**Do not copy placeholder or guessed metrics into a submission.** After training, open `artifacts/evaluation_results.json` and use those actual values here. Compare training and validation curves: a widening gap with improving training performance but stalled/worsening validation performance suggests overfitting; both remaining weak suggests underfitting; similar improving curves suggest useful learning. With only two default epochs and a small subset, conclusions should be cautious.

## Limitations and known failure cases

- The training subset is small; results can vary with the sampled examples and training settings.
- CIFAR-10 images are tiny (32 × 32). Enlarging them to the ResNet18 input size does not restore missing detail.
- Visually similar classes can be confused, for example automobile/truck or cat/dog.
- The model is not an open-set detector. An unrelated image still receives one of the ten labels.
- Model probabilities are not calibrated guarantees of correctness.
- Low-resolution, blurry, cropped or unusual images may be misclassified.
- The default frozen-backbone setup is a small classroom experiment, not a comprehensive fine-tuning study.

## Compute and reproducibility

CPU is supported; a compatible CUDA GPU can reduce training time. The default subset and two-epoch run are intentionally small, although ResNet18 preprocessing at 224 × 224 can still take several minutes on a CPU. Fixed random seeds are used for the split and initialization. Exact numerical reproducibility can still vary across hardware and library versions.

## Tests

```bash
python -m pytest -q
```

The tests cover image validation and the prediction output contract without requiring a trained checkpoint.

## Git/submission hygiene

`data/`, `artifacts/`, extracted dataset files, `.venv/`, Python caches and model checkpoints (`*.pt`, `*.pth`) are ignored by `.gitignore`. Keep the dataset and generated artifacts local; do not commit them to the public repository. Commit the source code, README, model card, tests and sample images.
