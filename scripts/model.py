"""Shared reference contract for the original app and conversion tools."""
import hashlib
from pathlib import Path

import torch
from fastai.vision.all import PILImage, load_learner

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models/dogs_online_resnet50_cpu.pkl"
SOURCE_SHA = "70e5f212caf2f8db6c84e6659911d2c2b193bf0144f1cb1f50f0f391e0a098ec"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_reference():
    # Pickles can execute code. Accept only the known original CPU checkpoint.
    if digest(CHECKPOINT) != SOURCE_SHA:
        raise ValueError(f"Unexpected checkpoint hash: {CHECKPOINT}")
    torch.set_num_threads(2)
    learner = load_learner(CHECKPOINT, cpu=True)
    learner.model.eval()
    return learner


def legacy_image(path):
    image = PILImage.create(path)
    degrees = {3: 180, 6: 270, 8: 90}.get(image.getexif().get(274), 0)
    if degrees:
        image = image.rotate(degrees, expand=True)
        image.__class__ = PILImage
    return image
