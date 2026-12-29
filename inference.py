"""Reusable inference API for the trained CIFAR-10 ResNet18 model."""
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_DIR / "artifacts" / "resnet18_cifar10_best.pt"
DEFAULT_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def validate_image_upload(image: Image.Image) -> bool:
    return isinstance(image, Image.Image) and 0 < image.width <= 2048 and 0 < image.height <= 2048


def load_model(checkpoint_path: str | Path = CHECKPOINT_PATH):
    """Load model weights and the exact deterministic preprocessing used for evaluation."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Run python train.py first.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(DEFAULT_CLASSES))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE).eval()
    class_names = checkpoint.get("class_names", DEFAULT_CLASSES)
    preprocessing = ResNet18_Weights.DEFAULT.transforms()
    return model, preprocessing, class_names


def predict_image(image: Image.Image, model, preprocessing, class_names, top_k: int = 3):
    """Return top-k class labels and probabilities for a PIL image."""
    if not validate_image_upload(image):
        raise ValueError("Upload a valid image no larger than 2048 × 2048 pixels.")
    if not 1 <= top_k <= len(class_names):
        raise ValueError(f"top_k must be between 1 and {len(class_names)}.")
    tensor = preprocessing(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
        values, indices = probabilities.topk(top_k)
    return [
        {"class_name": class_names[int(index)], "confidence": float(value)}
        for value, index in zip(values.cpu(), indices.cpu())
    ]
