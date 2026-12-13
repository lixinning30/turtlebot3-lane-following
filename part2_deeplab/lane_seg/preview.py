"""Build a contact sheet to inspect source images and converted ground-truth masks."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import PALETTE
from .prepare import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("prepared/manifest.json"))
    parser.add_argument("--split", choices=["train", "validation", "test"], default="train")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("prepared/preview.jpg"))
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    manifest = read_json(args.manifest)
    root = args.data_root or Path(manifest["dataset_root"])
    records = manifest["splits"][args.split]
    if not records:
        raise ValueError("No prepared samples to preview")
    indices = np.linspace(0, len(records) - 1, min(args.count, len(records)), dtype=int)
    sheet = Image.new("RGB", (640, len(indices) * 268), "#20242b")
    draw = ImageDraw.Draw(sheet)
    for row, index in enumerate(indices):
        record = records[int(index)]
        with Image.open(root / record["image"]) as source:
            image = source.convert("RGB")
        with Image.open(args.manifest.parent / record["mask"]) as source:
            mask = np.array(source)
        pixels = np.array(image, dtype=np.float32)
        for class_id, color in enumerate(PALETTE[1:], start=1):
            pixels[mask == class_id] = 0.45 * pixels[mask == class_id] + 0.55 * np.array(color)
        pixels[mask == 255] = [255, 0, 255]
        for column, frame in enumerate((image, Image.fromarray(pixels.astype(np.uint8)))):
            sheet.paste(frame.resize((320, 240)), (column * 320, row * 268 + 28))
        draw.text((6, row * 268 + 6), f"{record['image']}  |  original / ground truth", fill="white")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
