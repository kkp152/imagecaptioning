"""
Pretrained image captioning for the web demo (MS COCO–style).
Uses Hugging Face models so the app runs without training custom checkpoints.
"""

from __future__ import annotations

import threading
from typing import Any

import torch
from PIL import Image

# Lazy singletons (models are large)
_lock = threading.Lock()
_models: dict[str, Any] = {}


MODEL_SPECS = {
    "blip": {
        "id": "Salesforce/blip-image-captioning-base",
        "label": "BLIP (Salesforce, COCO)",
        "notes": "Vision transformer + multimodal encoder; strong COCO baseline.",
    },
    "git": {
        "id": "microsoft/git-base-coco",
        "label": "GIT (Microsoft, COCO)",
        "notes": "Generative image-to-text transformer trained on COCO.",
    },
}


def _load_model(key: str) -> Any:
    from transformers import (
        BlipForConditionalGeneration,
        BlipProcessor,
        GitForCausalLM,
        GitProcessor,
    )

    spec = MODEL_SPECS[key]
    model_id = spec["id"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if key == "blip":
        processor = BlipProcessor.from_pretrained(model_id)
        model = BlipForConditionalGeneration.from_pretrained(model_id).to(device)
    else:
        processor = GitProcessor.from_pretrained(model_id)
        model = GitForCausalLM.from_pretrained(model_id).to(device)

    model.eval()
    return {"processor": processor, "model": model, "device": device, "key": key}


def get_pipeline(key: str) -> dict[str, Any]:
    if key not in MODEL_SPECS:
        raise ValueError(f"Unknown model key: {key}")
    with _lock:
        if key not in _models:
            _models[key] = _load_model(key)
        return _models[key]


@torch.inference_mode()
def caption_image_key(image: Image.Image, key: str, max_length: int = 50) -> str:
    pipe = get_pipeline(key)
    processor = pipe["processor"]
    model = pipe["model"]
    device = pipe["device"]

    if key == "blip":
        inputs = processor(images=image, return_tensors="pt").to(device)
        out = model.generate(**inputs, max_length=max_length)
        text = processor.decode(out[0], skip_special_tokens=True)
        return text.strip()

    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)
    gen_ids = model.generate(pixel_values=pixel_values, max_length=max_length)
    text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
    return text.strip()


def compare_two(image: Image.Image) -> dict[str, str]:
    """Run both demo models for side-by-side comparison."""
    return {
        "blip": caption_image_key(image, "blip"),
        "git": caption_image_key(image, "git"),
    }


def list_models() -> list[dict[str, str]]:
    return [
        {"key": k, "label": v["label"], "notes": v["notes"]}
        for k, v in MODEL_SPECS.items()
    ]
