from pathlib import Path
import sys

PROJECT_FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_FOLDER))

import torch
from PIL import Image
from inference import predict_image, validate_image_upload


def test_image_validation_accepts_rgb_and_grayscale_images():
    assert validate_image_upload(Image.new("RGB", (32, 32)))
    assert validate_image_upload(Image.new("L", (32, 32)))


def test_image_validation_rejects_non_images_and_oversized_images():
    assert not validate_image_upload(None)
    assert not validate_image_upload("not an image")
    assert not validate_image_upload(Image.new("RGB", (2049, 10)))


class DummyModel:
    def __call__(self, batch):
        # Deterministic scores for the contract test; this is not a trained model.
        return torch.tensor([[4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0]])


def test_prediction_returns_sorted_top_k_records():
    identity_preprocessing = lambda image: torch.zeros((3, 224, 224))
    labels = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    result = predict_image(Image.new("L", (32, 32)), DummyModel(), identity_preprocessing, labels, top_k=3)
    assert [row["class_name"] for row in result] == ["airplane", "automobile", "bird"]
    assert all(0.0 <= row["confidence"] <= 1.0 for row in result)
    assert result[0]["confidence"] > result[1]["confidence"] > result[2]["confidence"]


def test_stratified_split_is_balanced_and_disjoint():
    from train import stratified_train_validation_indices

    labels = [class_id for class_id in range(10) for _ in range(12)]
    train_indices, validation_indices = stratified_train_validation_indices(labels, val_per_class=3, seed=42)
    assert len(train_indices) == 90
    assert len(validation_indices) == 30
    assert set(train_indices).isdisjoint(validation_indices)
    assert all(sum(labels[i] == class_id for i in train_indices) == 9 for class_id in range(10))
    assert all(sum(labels[i] == class_id for i in validation_indices) == 3 for class_id in range(10))
