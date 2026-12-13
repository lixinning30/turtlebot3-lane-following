"""Evaluate a fixed checkpoint without using the test set for model selection."""
import argparse
from pathlib import Path
import json

import torch
from torch.utils.data import DataLoader, Subset

from .data import LaneDataset
from .engine import validate
from .model import choose_device, load_model
from .prepare import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--by-lighting", action="store_true", help="also report lights_on and lights_off sequence metrics")
    parser.add_argument("--output", type=Path, default=Path("runs/test_metrics.json"))
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch-size and threads must be positive")
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    dataset = LaneDataset(args.manifest, args.split, checkpoint["size"], data_root=args.data_root,
                          allow_incomplete=args.allow_incomplete)
    result = validate(model, DataLoader(dataset, batch_size=args.batch_size), device)
    result.update({"split": args.split, "samples": len(dataset), "checkpoint": str(args.checkpoint.resolve()),
                   "epoch": checkpoint["epoch"], "input_size": checkpoint["size"],
                   "allow_incomplete": args.allow_incomplete, "resolution": "model input size"})
    if args.by_lighting:
        result["lighting"] = {}
        for lighting in ("lights_on", "lights_off"):
            indices = [index for index, record in enumerate(dataset.records)
                       if lighting in Path(record["image"]).parent.name]
            if indices:
                batches = DataLoader(Subset(dataset, indices), batch_size=args.batch_size)
                result["lighting"][lighting] = {"samples": len(indices), **validate(model, batches, device)}
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
