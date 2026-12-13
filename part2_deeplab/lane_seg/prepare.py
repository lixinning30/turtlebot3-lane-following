"""Audit LabelMe/X-AnyLabeling polygons and create masks without changing sources."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import CLASS_NAMES

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
LABEL_IDS = {"yellow_line": 1, "yellow": 1, "white_line": 2, "white": 2}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def find_image(annotation: Path, item: dict, split_dir: Path, images: list[Path]) -> Path:
    """Prefer parallel images/labels paths, then exact relative paths, never guess a basename."""
    rel = annotation.relative_to(split_dir)
    parallel = None
    if rel.parts[0] == "labels":
        if rel.parent.name == "seg":
            parallel = Path(*rel.parts[1:-2], rel.stem)
        else:
            parallel = Path(*rel.parts[1:]).with_suffix("")
    elif rel.parent.name == "seg":
        parallel = rel.parent.parent / annotation.stem
    if parallel is not None:
        matches = [p for p in images if p.relative_to(split_dir / "images" if
                   (split_dir / "images").is_dir() else split_dir).with_suffix("") == parallel]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError("multiple images match the annotation's relative path")
    raw = str(item.get("imagePath", "")).replace("\\", "/")
    if raw:
        candidate = (annotation.parent / raw).resolve()
        if candidate in images:
            return candidate
    # A basename is accepted only within the same recording sequence.
    sequence = annotation.parent.parent.name if annotation.parent.name == "seg" else annotation.parent.name
    matches = [p for p in images if p.stem == annotation.stem and p.parent.name == sequence]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"image not found (imagePath={raw!r}, sequence={sequence!r})")


def rasterize(item: dict, size: tuple[int, int]) -> tuple[Image.Image, dict]:
    if (item.get("imageWidth"), item.get("imageHeight")) != size:
        raise ValueError(f"annotation size differs from actual image size {size}")
    layers = {i: Image.new("L", size, 0) for i in (1, 2)}
    counts = Counter()
    for shape in item.get("shapes", []):
        label = str(shape.get("label", "")).strip().lower().replace(" ", "_")
        if label == "track":
            counts["ignored_track"] += 1
            continue
        if label not in LABEL_IDS:
            raise ValueError(f"unknown label {shape.get('label')!r}; expected yellow_line/white_line/track")
        if shape.get("shape_type", "polygon") != "polygon":
            raise ValueError(f"unsupported shape type {shape.get('shape_type')!r}; use polygons")
        points = shape.get("points", [])
        if len(points) < 3:
            raise ValueError("a lane polygon needs at least 3 points")
        points = [(float(x), float(y)) for x, y in points]
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in points):
            raise ValueError("polygon contains non-finite coordinates")
        if not all(-1 <= x <= size[0] + 1 and -1 <= y <= size[1] + 1 for x, y in points):
            raise ValueError("polygon coordinates exceed the image boundary by more than one pixel")
        clipped = [(min(size[0], max(0, x)), min(size[1], max(0, y))) for x, y in points]
        counts["clipped_boundary_points"] += sum(a != b for a, b in zip(points, clipped))
        points = clipped
        class_id = LABEL_IDS[label]
        ImageDraw.Draw(layers[class_id]).polygon(points, fill=1)
        counts[CLASS_NAMES[class_id]] += 1
    yellow, white = (np.asarray(layers[i], dtype=bool) for i in (1, 2))
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    mask[yellow] = 1
    mask[white] = 2
    # Conflicting boundary pixels do not teach an arbitrary class ordering.
    mask[yellow & white] = 255
    counts["overlap_pixels_ignored"] = int((yellow & white).sum())
    return Image.fromarray(mask), dict(counts)


def load_mask(mask_path: Path, size: tuple[int, int]) -> Image.Image:
    with Image.open(mask_path) as source:
        pixels = np.asarray(source)
        if source.size != size or pixels.ndim != 2 or not np.isin(pixels, [0, 1, 2, 255]).all():
            raise ValueError(f"PNG label must be a class-ID mask of size {size} with values 0, 1, 2, 255")
        return Image.fromarray(pixels.astype(np.uint8))


def prepare(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    if not root.is_dir():
        raise ValueError(f"dataset directory not found: {root}")
    if output == root or root in output.parents:
        raise ValueError("output must be outside the original dataset directory")
    manifest = {"format_version": 1, "dataset_root": str(root), "classes": list(CLASS_NAMES),
                "ignore_index": 255, "splits": {}}
    report = {"dataset_root": str(root), "splits": {}, "errors": [], "warnings": [],
              "cross_split_duplicates": []}
    fingerprints = defaultdict(list)
    for split in ("train", "validation", "test"):
        split_dir = root / split
        if split == "validation" and not split_dir.exists():
            split_dir = root / "val"
        if not split_dir.is_dir():
            report["errors"].append({"split": split, "error": "split directory missing"})
            manifest["splits"][split] = []
            continue
        image_base = split_dir / "images" if (split_dir / "images").is_dir() else split_dir
        images = sorted(p.resolve() for p in image_base.rglob("*") if p.is_file()
                        and p.suffix.lower() in IMAGE_EXTENSIONS
                        and not any(v in {"seg", "labels", "masks"} for v in p.relative_to(image_base).parts[:-1]))
        mask_sources = {}
        if image_base != split_dir:
            for source in images:
                relative_mask = source.relative_to(image_base).with_suffix(".png")
                label_path = split_dir / "labels" / relative_mask
                if label_path.is_file():
                    mask_sources[label_path] = source
        if image_base != split_dir:
            extra_images = [p.relative_to(root).as_posix() for p in split_dir.rglob("*")
                            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                            and image_base not in p.parents and p not in mask_sources]
            if extra_images:
                report["warnings"].append({"split": split, "warning": "images outside images/ are not training inputs",
                                           "images": extra_images})
        annotations = sorted(split_dir.rglob("*.json"))
        records, used, shape_counts = [], set(), Counter()
        for annotation in [*annotations, *sorted(mask_sources)]:
            try:
                is_mask = annotation in mask_sources
                source = mask_sources[annotation] if is_mask else find_image(
                    annotation, read_json(annotation), split_dir, images)
                if source in used:
                    if is_mask:
                        continue  # Polygon annotations take precedence over a pre-rendered mask.
                    raise ValueError("multiple JSON annotations refer to the same image")
                with Image.open(source) as im:
                    im.load()
                    size = im.size
                    if is_mask:
                        mask, counts = load_mask(annotation, size), {"indexed_masks": 1}
                    else:
                        mask, counts = rasterize(read_json(annotation), size)
                    digest = hashlib.sha256(im.convert("RGB").tobytes() + str(size).encode()).hexdigest()
                relative = source.relative_to(image_base)
                mask_path = Path("masks") / split / relative.with_suffix(".png")
                target = output / mask_path
                target.parent.mkdir(parents=True, exist_ok=True)
                mask.save(target)
                values, pixels = np.unique(np.asarray(mask), return_counts=True)
                record = {"image": source.relative_to(root).as_posix(), "mask": mask_path.as_posix(),
                          "annotation": annotation.relative_to(root).as_posix(), "width": size[0],
                          "height": size[1], "pixel_counts": {str(int(v)): int(n) for v, n in zip(values, pixels)}}
                if not any(str(i) in record["pixel_counts"] for i in (1, 2)):
                    report["warnings"].append({"image": record["image"], "warning": "no lane pixels; verify this is an intentional negative"})
                if counts.get("clipped_boundary_points", 0):
                    report["warnings"].append({"image": record["image"], "warning": "subpixel boundary overshoot clipped during rasterization",
                                               "points": counts["clipped_boundary_points"]})
                if counts.get("overlap_pixels_ignored", 0):
                    report["warnings"].append({"image": record["image"], "warning": "yellow/white polygon overlap excluded from supervision; inspect annotation",
                                               "pixels": counts["overlap_pixels_ignored"]})
                records.append(record)
                used.add(source)
                shape_counts.update(counts)
                fingerprints[digest].append({"split": split, "image": record["image"]})
            except (ValueError, KeyError, TypeError, OSError) as exc:
                report["errors"].append({"annotation": annotation.relative_to(root).as_posix(), "error": str(exc)})
        unpaired = [p.relative_to(root).as_posix() for p in images if p not in used]
        if unpaired:
            report["errors"].append({"split": split, "error": "images without a usable annotation", "images": unpaired})
        if not records:
            report["errors"].append({"split": split, "error": "no usable annotated images"})
        manifest["splits"][split] = records
        report["splits"][split] = {"images": len(images), "annotations": len(annotations),
                                   "usable_pairs": len(records), "unpaired_images": len(unpaired),
                                   "shapes": dict(shape_counts)}
    report["cross_split_duplicates"] = [v for v in fingerprints.values() if len({r["split"] for r in v}) > 1]
    if report["cross_split_duplicates"]:
        report["errors"].append({"error": "identical image pixels occur in multiple splits",
                                 "groups": len(report["cross_split_duplicates"])})
    report["ready"] = not report["errors"]
    manifest["audit_ready"] = report["ready"]
    write_json(output / "manifest.json", manifest)
    write_json(output / "audit.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("prepared"))
    parser.add_argument("--allow-incomplete", action="store_true", help="keep usable pairs and return success despite audit errors")
    args = parser.parse_args()
    report = prepare(args.data, args.output)
    print(json.dumps({"ready": report["ready"], "splits": report["splits"],
                      "error_groups": len(report["errors"]), "warnings": len(report["warnings"])}, indent=2))
    print(f"Full audit: {(args.output / 'audit.json').resolve()}")
    if not report["ready"] and not args.allow_incomplete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
