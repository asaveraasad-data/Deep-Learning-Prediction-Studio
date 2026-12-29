"""Backward-compatible aliases for the starter's original inference module."""
from inference import load_model, predict_image, validate_image_upload


def load_vision_model():
    return load_model()


__all__ = ["load_model", "load_vision_model", "predict_image", "validate_image_upload"]
