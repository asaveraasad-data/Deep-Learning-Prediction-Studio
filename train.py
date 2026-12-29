"""Reproducible CIFAR-10 transfer-learning training and evaluation.

Run from this folder: python train.py --per-class 30 --epochs 2
The held-out test split is evaluated once, after best-validation checkpoint selection.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
DATA_ARCHIVE = DATA_DIR / "cifar10_classroom_subset.zip"
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
SEED = 42


class CIFARArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: list[int], transform):
        self.images = images
        self.targets = labels
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = Image.fromarray(self.images[index])
        return self.transform(image), int(self.targets[index])


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset_arrays():
    if not DATA_ARCHIVE.exists():
        raise FileNotFoundError(
            f"Dataset archive not found: {DATA_ARCHIVE}\n"
            "Place the supplied cifar10_classroom_subset.zip inside the data/ folder."
        )
    extracted = DATA_DIR / "cifar10_subset.npz"
    if not extracted.exists():
        with zipfile.ZipFile(DATA_ARCHIVE) as archive:
            archive.extract("cifar10_subset.npz", DATA_DIR)
    with np.load(extracted, allow_pickle=False) as bundle:
        return (
            bundle["train_images"], bundle["train_labels"].astype(int).tolist(),
            bundle["test_images"], bundle["test_labels"].astype(int).tolist(),
        )


def stratified_train_validation_indices(labels, val_per_class: int, seed: int):
    """Select 3*val_per_class train and val_per_class validation rows per class."""
    rng = random.Random(seed)
    train_indices, validation_indices = [], []
    for class_id in range(len(CLASS_NAMES)):
        class_indices = [i for i, label in enumerate(labels) if label == class_id]
        if len(class_indices) < 4 * val_per_class:
            raise ValueError(f"Not enough examples for class {CLASS_NAMES[class_id]}.")
        rng.shuffle(class_indices)
        train_indices.extend(class_indices[: 3 * val_per_class])
        validation_indices.extend(class_indices[3 * val_per_class : 4 * val_per_class])
    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    return train_indices, validation_indices


def evaluate(model, loader, device, loss_function=None):
    model.eval()
    actual, predicted = [], []
    total_loss, total = 0.0, 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            if loss_function is not None:
                total_loss += loss_function(logits, labels).item() * labels.size(0)
            actual.extend(labels.cpu().tolist())
            predicted.extend(logits.argmax(dim=1).cpu().tolist())
            total += labels.size(0)
    return actual, predicted, (total_loss / total if loss_function is not None else None)


def main():
    parser = argparse.ArgumentParser(description="Train a small ResNet18 CIFAR-10 transfer-learning model.")
    parser.add_argument("--per-class", type=int, default=30, help="Validation and test examples per class; training uses 3x this amount.")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0005)
    parser.add_argument("--fine-tune", action="store_true", help="Also unfreeze ResNet18 layer4.")
    args = parser.parse_args()
    if args.per_class < 1 or args.epochs < 1 or args.batch_size < 1:
        parser.error("per-class, epochs and batch-size must be positive.")

    set_seed()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_images, train_labels, test_images, test_labels = load_dataset_arrays()
    weights = ResNet18_Weights.DEFAULT
    mean, std = weights.transforms().mean, weights.transforms().std
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    evaluation_transform = weights.transforms()

    training_dataset = CIFARArrayDataset(train_images, train_labels, train_transform)
    evaluation_dataset = CIFARArrayDataset(train_images, train_labels, evaluation_transform)
    test_dataset = CIFARArrayDataset(test_images, test_labels, evaluation_transform)
    train_indices, validation_indices = stratified_train_validation_indices(train_labels, args.per_class, SEED)
    test_indices = []
    test_rng = random.Random(99)
    for class_id in range(len(CLASS_NAMES)):
        class_indices = [i for i, label in enumerate(test_labels) if label == class_id]
        if len(class_indices) < args.per_class:
            raise ValueError(f"Not enough held-out test images for class {CLASS_NAMES[class_id]}.")
        test_indices.extend(test_rng.sample(class_indices, args.per_class))
    test_indices.sort()

    train_loader = DataLoader(Subset(training_dataset, train_indices), batch_size=args.batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(Subset(evaluation_dataset, validation_indices), batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(Subset(test_dataset, test_indices), batch_size=32, shuffle=False, num_workers=0)

    # Majority-class baseline is selected from training labels and measured on validation only.
    counts = np.bincount([train_labels[i] for i in train_indices], minlength=len(CLASS_NAMES))
    majority_class = int(np.argmax(counts))
    validation_actual = [train_labels[i] for i in validation_indices]
    baseline_accuracy = float(accuracy_score(validation_actual, [majority_class] * len(validation_actual)))
    print(f"Validation majority-class baseline ({CLASS_NAMES[majority_class]}): {baseline_accuracy:.3f}")

    try:
        model = resnet18(weights=weights)
    except Exception as error:
        raise RuntimeError(
            "Could not load the pretrained ResNet18 weights. Check your internet "
            "connection, or run again after the weights have been cached by PyTorch."
        ) from error
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    if args.fine_tune:
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
    model = model.to(device)

    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.learning_rate)
    loss_function = nn.CrossEntropyLoss()
    history = {"train_loss": [], "train_accuracy": [], "validation_loss": [], "validation_accuracy": []}
    best_validation_accuracy = -1.0
    best_epoch = 0
    checkpoint_path = ARTIFACTS_DIR / "resnet18_cifar10_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        if not args.fine_tune:
            # Keep the frozen feature extractor and its BatchNorm layers fixed.
            model.eval()
            model.fc.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)

        train_loss = loss_sum / seen
        train_accuracy = correct / seen
        _, val_predictions, val_loss = evaluate(model, validation_loader, device, loss_function)
        val_accuracy = accuracy_score(validation_actual, val_predictions)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(float(train_accuracy))
        history["validation_loss"].append(float(val_loss))
        history["validation_accuracy"].append(float(val_accuracy))
        print(f"Epoch {epoch}/{args.epochs} | train loss {train_loss:.4f} | train acc {train_accuracy:.3f} | val loss {val_loss:.4f} | val acc {val_accuracy:.3f}")

        if val_accuracy > best_validation_accuracy:
            best_validation_accuracy = float(val_accuracy)
            best_epoch = epoch
            config = {
                "route": "transfer_learning", "architecture": "ResNet18",
                "pretrained_weights": "ResNet18_Weights.DEFAULT (ImageNet)",
                "classifier_classes": CLASS_NAMES, "fine_tune_layer4": args.fine_tune,
                "loss": "CrossEntropyLoss", "optimizer": "AdamW",
                "learning_rate": args.learning_rate, "batch_size": args.batch_size,
                "epochs_requested": args.epochs, "best_epoch": best_epoch,
                "per_class_validation": args.per_class,
                "per_class_training": args.per_class * 3,
                "seed": SEED, "device": str(device),
                "preprocessing": "ResNet18 default resize/crop/normalize; train adds random resized crop and horizontal flip",
            }
            torch.save({"state_dict": model.state_dict(), "class_names": CLASS_NAMES, "config": config}, checkpoint_path)

    # Persist learning history and plot before the one-time held-out test evaluation.
    with (ARTIFACTS_DIR / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    epochs = list(range(1, args.epochs + 1))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train")
    axes[0].plot(epochs, history["validation_loss"], marker="o", label="Validation")
    axes[0].set(title="Loss by epoch", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[0].legend()
    axes[1].plot(epochs, history["train_accuracy"], marker="o", label="Train")
    axes[1].plot(epochs, history["validation_accuracy"], marker="o", label="Validation")
    axes[1].set(title="Accuracy by epoch", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "learning_curves.png", dpi=150)
    plt.close(fig)

    # Reload the best validation checkpoint. The test set is not used in training or selection.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    test_actual, test_predicted, _ = evaluate(model, test_loader, device)
    test_accuracy = float(accuracy_score(test_actual, test_predicted))
    report = classification_report(test_actual, test_predicted, labels=list(range(10)), target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    matrix = confusion_matrix(test_actual, test_predicted, labels=list(range(10)))
    np.savetxt(ARTIFACTS_DIR / "confusion_matrix.csv", matrix, delimiter=",", fmt="%d", header=",".join(CLASS_NAMES), comments="")
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Held-out test confusion matrix")
    for row in range(10):
        for col in range(10):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    predictions_file = ARTIFACTS_DIR / "test_predictions.csv"
    errors = []
    with predictions_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["test_dataset_index", "actual_label", "predicted_label", "correct"])
        for index, actual, predicted in zip(test_indices, test_actual, test_predicted):
            writer.writerow([index, CLASS_NAMES[actual], CLASS_NAMES[predicted], actual == predicted])
            if actual != predicted and len(errors) < 10:
                errors.append({"dataset_index": index, "actual": CLASS_NAMES[actual], "predicted": CLASS_NAMES[predicted]})

    results = {
        "baseline_validation_accuracy": baseline_accuracy,
        "baseline_class": CLASS_NAMES[majority_class],
        "best_validation_accuracy": best_validation_accuracy,
        "best_epoch": best_epoch,
        "test_accuracy": test_accuracy,
        "test_macro_precision": float(report["macro avg"]["precision"]),
        "test_macro_recall": float(report["macro avg"]["recall"]),
        "test_macro_f1": float(report["macro avg"]["f1-score"]),
        "class_metrics": {name: {metric: float(report[name][metric]) for metric in ("precision", "recall", "f1-score", "support")} for name in CLASS_NAMES},
        "representative_errors_first_10": errors,
        "test_examples": len(test_actual),
        "config": checkpoint["config"],
    }
    with (ARTIFACTS_DIR / "evaluation_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Best validation accuracy: {best_validation_accuracy:.3f} (epoch {best_epoch})")
    print(f"Held-out test accuracy: {test_accuracy:.3f}; macro F1: {results['test_macro_f1']:.3f}")
    print(f"Saved training outputs in: {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
