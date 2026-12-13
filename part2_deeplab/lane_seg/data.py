"""Joint image/mask transforms; photometric augmentation preserves polygon labels."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from .prepare import read_json

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def image_tensor(image: Image.Image, size: tuple[int, int]) -> torch.Tensor:
    image = image.convert("RGB").resize((size[1], size[0]), Image.Resampling.BILINEAR)
    return TF.normalize(TF.to_tensor(image), MEAN, STD)


class LaneDataset(Dataset):
    def __init__(self, manifest_path: Path, split: str, size=(288, 384), augment=False,
                 data_root: Path | None = None, allow_incomplete=False, limit: int | None = None):
        manifest_path = Path(manifest_path).resolve()
        manifest = read_json(manifest_path)
        if not manifest.get("audit_ready", False) and not allow_incomplete:
            raise ValueError("Data audit has errors. Fix prepared/audit.json and rerun prepare; "
                             "use --allow-incomplete only for an explicit partial-data experiment.")
        self.root = Path(data_root or manifest["dataset_root"])
        self.prepared = manifest_path.parent
        self.records = manifest["splits"][split]
        if limit:
            self.records = self.records[:limit]
        if not self.records:
            raise ValueError(f"No usable image/mask pairs in split {split!r}")
        self.size, self.augment = tuple(size), augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.root / record["image"]) as source:
            image = source.convert("RGB")
        with Image.open(self.prepared / record["mask"]) as source:
            mask = source.copy()
        height, width = self.size
        image = image.resize((width, height), Image.Resampling.BILINEAR)
        mask = mask.resize((width, height), Image.Resampling.NEAREST)
        if self.augment:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.55, 1.45))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.7, 1.3))
            image = ImageEnhance.Color(image).enhance(random.uniform(0.7, 1.3))
            if random.random() < 0.35:
                shadow = Image.new("L", image.size, 255)
                x = random.randint(0, width)
                ImageDraw.Draw(shadow).polygon([(0, 0), (x, 0), (width, height), (0, height)],
                                              fill=random.randint(90, 180))
                shadow = shadow.filter(ImageFilter.GaussianBlur(max(1, width / 40)))
                pixels = np.asarray(image, dtype=np.float32) * (np.asarray(shadow, dtype=np.float32)[..., None] / 255)
                image = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
            if random.random() < 0.2:
                image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 1.0)))
        tensor = TF.normalize(TF.to_tensor(image), MEAN, STD)
        target = torch.from_numpy(np.array(mask, dtype=np.int64))
        return tensor, target
