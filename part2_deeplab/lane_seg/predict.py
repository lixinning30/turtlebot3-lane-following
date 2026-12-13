"""Infer one image or a directory; save class IDs, per-color masks and overlays."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from . import PALETTE
from .data import image_tensor
from .model import choose_device, load_model
from .prepare import IMAGE_EXTENSIONS, write_json


class LanePredictor:
    """Convert RGB frames to discrete background, yellow and white labels."""
    def __init__(self, checkpoint, device="auto"):
        self.device = choose_device(device)
        self.model, state = load_model(checkpoint, self.device)
        self.model.aux_classifier = None
        self.model.to(memory_format=torch.channels_last)
        self.size = tuple(state["size"])

    @torch.inference_mode()
    def predict(self, image: Image.Image, *, native_size=False) -> np.ndarray:
        tensor = image_tensor(image, self.size).unsqueeze(0).to(self.device)
        logits = self.model(tensor)["out"]
        # Restore logits before argmax to avoid coarse nearest-neighbor boundaries.
        if not native_size and logits.shape[-2:] != (image.height, image.width):
            logits = F.interpolate(logits, size=(image.height, image.width), mode="bilinear", align_corners=False)
        return logits.argmax(1)[0].to("cpu", dtype=torch.uint8).numpy()


def overlay(image: Image.Image, mask: np.ndarray, alpha=0.5):
    pixels = np.array(image.convert("RGB"), dtype=np.float32)
    foreground = mask != 0
    colors = np.asarray(PALETTE, dtype=np.float32)[mask]
    pixels[foreground] = (1 - alpha) * pixels[foreground] + alpha * colors[foreground]
    return Image.fromarray(pixels.astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("predictions"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    source_root = args.input.resolve()
    if source_root.is_dir():
        output_root = args.output.resolve()
        files = sorted(p for p in source_root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
                       and output_root != p.parent and output_root not in p.parents)
    else:
        files = [source_root] if source_root.is_file() else []
    if not files:
        raise ValueError("No input images found")
    predictor = LanePredictor(args.checkpoint, args.device)
    timing = []
    for path in files:
        with Image.open(path) as source:
            image = source.convert("RGB")
        if not timing:
            predictor.predict(image)  # warm-up, not included in timing
        start = time.perf_counter()
        mask = predictor.predict(image)
        seconds = time.perf_counter() - start
        relative = path.relative_to(source_root) if source_root.is_dir() else Path(path.name)
        # Keep the original extension in the stem to distinguish a.jpg and a.png.
        prefix = args.output / relative.parent / relative.name
        prefix.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(str(prefix) + ".mask.png")
        for class_id, name in ((1, "yellow"), (2, "white")):
            Image.fromarray((mask == class_id).astype(np.uint8) * 255).save(str(prefix) + f".{name}.png")
        overlay(image, mask).save(str(prefix) + ".overlay.png")
        timing.append({"image": str(path), "seconds": seconds})
        print(f"{relative}: {seconds * 1000:.1f} ms", flush=True)
    write_json(args.output / "timing.json", {"device": str(predictor.device), "input_size": list(predictor.size),
               "mean_ms": sum(t["seconds"] for t in timing) / len(timing) * 1000,
               "scope": "preprocessing + inference + resize + CPU mask; excludes image I/O, ROS transport and control",
               "images": timing})


if __name__ == "__main__":
    main()
