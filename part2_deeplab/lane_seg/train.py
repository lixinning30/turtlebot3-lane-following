"""Fine-tune DeepLabV3/MobileNetV3 on audited lane masks."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import CLASS_NAMES
from .data import LaneDataset
from .engine import LaneLoss, validate
from .model import build_model, choose_device, freeze_batch_norm
from .prepare import read_json, write_json


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def save_checkpoint(path, checkpoint):
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, help="override source root after copying the project")
    parser.add_argument("--run", type=Path, default=Path("runs/lane_v1"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--lr", type=float, default=1e-3, help="head LR; backbone uses LR / 10")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--class-weights", type=float, nargs=3, default=[1.0, 4.0, 4.0])
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4, help="CPU intra-op threads")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="enable mixed precision on CUDA")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--limit-train", type=int, help="smoke-test sample limit, not a full training run")
    parser.add_argument("--limit-val", type=int)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--no-pretrained", action="store_true", help="random weights for offline smoke tests only")
    initialization.add_argument("--resume", type=Path, help="resume last.pt with matching training settings")
    initialization.add_argument("--init-checkpoint", type=Path, help="initialize model weights and start a fresh training run")
    args = parser.parse_args()
    if args.resume and args.resume.resolve().parent != args.run.resolve():
        parser.error("--resume must point to a checkpoint inside --run so history and best.pt stay together")
    if min(args.epochs, args.batch_size, args.threads) < 1 or min(args.height, args.width) < 32:
        parser.error("epochs/batch-size/threads must be positive, image dimensions >= 32")
    if args.workers < 0 or args.lr <= 0 or args.dice_weight < 0 or min(args.class_weights) <= 0:
        parser.error("invalid workers, learning rate, or loss weights")
    if any(v is not None and v < 1 for v in (args.limit_train, args.limit_val)):
        parser.error("sample limits must be positive")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = choose_device(args.device)
    size = (args.height, args.width)
    train_data = LaneDataset(args.manifest, "train", size, not args.no_augment, args.data_root,
                             args.allow_incomplete, args.limit_train)
    val_data = LaneDataset(args.manifest, "validation", size, False, args.data_root,
                           args.allow_incomplete, args.limit_val)
    if not args.resume and args.run.exists() and any(args.run.iterdir()):
        raise ValueError(f"Run directory is not empty: {args.run}. Choose a new --run or use --resume.")
    generator = torch.Generator().manual_seed(args.seed)
    common = {"batch_size": args.batch_size, "num_workers": args.workers,
              "pin_memory": device.type == "cuda", "worker_init_fn": seed_worker}
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_data, shuffle=False, **common)
    model = build_model(pretrained=not (args.no_pretrained or args.resume or args.init_checkpoint))
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if initial["classes"] != list(CLASS_NAMES):
            raise ValueError("Initialization checkpoint classes do not match")
        model.load_state_dict(initial["model"])
    model.to(device)
    criterion = LaneLoss(args.class_weights, args.dice_weight).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr / 10},
        {"params": model.classifier.parameters(), "lr": args.lr},
        {"params": model.aux_classifier.parameters(), "lr": args.lr},
    ], weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    checkpoint, first_epoch, best = None, 1, -1.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        for key in ("height", "width", "batch_size", "lr", "weight_decay", "class_weights", "dice_weight",
                    "no_augment", "limit_train", "limit_val", "seed", "workers", "amp"):
            if checkpoint["config"][key] != config[key]:
                raise ValueError(f"Resume setting differs: {key}; use {checkpoint['config'][key]!r}")
        if checkpoint["classes"] != list(CLASS_NAMES):
            raise ValueError("Checkpoint classes do not match")
        if read_json(args.manifest) != checkpoint["manifest"]:
            # Only a source-root override is allowed; manifest samples must stay fixed.
            raise ValueError("Prepared manifest changed since the checkpoint; start a new run")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        first_epoch, best = checkpoint["epoch"] + 1, checkpoint["best_lane_iou"]
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        generator.set_state(checkpoint["loader_rng"])
        if device.type == "cuda" and checkpoint.get("cuda_rng"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        if args.epochs < first_epoch:
            raise ValueError(f"Checkpoint already reached epoch {first_epoch - 1}; increase --epochs")
    args.run.mkdir(parents=True, exist_ok=True)
    write_json(args.run / ("resume_config.json" if args.resume else "config.json"), config)
    print(f"device={device}; train={len(train_data)}; validation={len(val_data)}; input={size}", flush=True)
    if args.no_pretrained and not args.resume:
        print("Random initialization: suitable for pipeline verification; use pretrained weights for the real experiment.", flush=True)
    log_path = args.run / "history.csv"
    fields = ["epoch", "train_loss", "val_loss", "lane_mean_iou", "yellow_iou", "white_iou", "seconds"]
    for epoch in range(first_epoch, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        freeze_batch_norm(model)
        loss_sum = 0.0
        for step, (images, target) in enumerate(train_loader, start=1):
            images, target = images.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                outputs = model(images)
                loss = criterion(outputs["out"], target) + 0.4 * criterion(outputs["aux"], target)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * images.shape[0]
            if step == 1 or step % 10 == 0 or step == len(train_loader):
                print(f"epoch {epoch}/{args.epochs} step {step}/{len(train_loader)} loss={float(loss.detach()):.4f}", flush=True)
        result = validate(model, val_loader, device, criterion)
        score = result["lane_mean_iou"]
        if score is None:
            raise ValueError("Validation set contains no lane pixels; cannot select a model")
        scheduler.step(score)
        improved = score > best
        best = max(best, score)
        state = {"format_version": 1, "architecture": "deeplabv3_mobilenet_v3_large", "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "epoch": epoch, "best_lane_iou": best, "classes": list(CLASS_NAMES), "size": list(size),
                 "config": config, "metrics": result, "manifest": read_json(args.manifest),
                 "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(), "loader_rng": generator.get_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                 "created_utc": datetime.now(timezone.utc).isoformat(), "torch_version": str(torch.__version__)}
        save_checkpoint(args.run / "last.pt", state)
        if improved:
            save_checkpoint(args.run / "best.pt", state)
        write_json(args.run / "last_validation.json", result)
        row = {"epoch": epoch, "train_loss": loss_sum / len(train_data), "val_loss": result["loss"],
               "lane_mean_iou": score, "yellow_iou": result["iou"]["yellow_line"],
               "white_iou": result["iou"]["white_line"], "seconds": time.perf_counter() - start}
        new_log = not log_path.exists()
        with log_path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if new_log:
                writer.writeheader()
            writer.writerow(row)
        print(f"epoch {epoch}: val lane IoU={score:.4f}; best={best:.4f}; {row['seconds']:.1f}s", flush=True)
    print(f"Best checkpoint: {(args.run / 'best.pt').resolve()}")


if __name__ == "__main__":
    main()
