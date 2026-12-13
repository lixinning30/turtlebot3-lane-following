# Offline inference and training

Run these commands from `part2_deeplab`. Use the virtual environment from the [main README](../README.md). For training and prediction alone, Python with the packages from `requirements.txt` is sufficient. No ROS node runs during these steps.

## Predict a single image

Replace the example path with an RGB image or a directory of frames.

```bash
.venv/bin/python -m lane_seg.predict --checkpoint models/lane_model.pt \
  --input /path/to/frame.png --output predictions --device cpu
```

The command writes a class mask, two binary masks, an overlay and a timing report. The timing excludes the first warm-up pass, image I/O and transport.

## Prepare the dataset

The raw course images and annotations stay outside the repository. Place them in `dataset/` or set `ROBOTPART2_DATASET` for the training script. Use matching file stems inside each recording sequence.

```text
dataset/
  train/
    images/<sequence>/000001.png
    labels/<sequence>/000001.json
  validation/
    images/<sequence>/...
    labels/<sequence>/...
  test/
    images/<sequence>/...
    labels/<sequence>/...
```

LabelMe polygons use `yellow_line` and `white_line`. The preparation script also accepts indexed PNG label maps with IDs 0, 1, 2 and 255. It ignores ID 255 during scoring. It checks annotation geometry and duplicate images across splits.

```bash
.venv/bin/python -m lane_seg.prepare --data dataset --output prepared
```

Read `prepared/audit.json` before training. The original course directory contains 39 annotations without matching images. The strict check reports these and exits with an error. For that known partial dataset, add `--allow-incomplete` to prepare and evaluate only the usable pairs. All three splits must still contain valid samples.

## Evaluate the deployment model

```bash
.venv/bin/python -m lane_seg.evaluate --checkpoint models/lane_model.pt \
  --manifest prepared/manifest.json --split test --by-lighting \
  --allow-incomplete --output runs/test_metrics.json
```

This evaluates the full model input. See [scoring details](RESULTS.md) for the separate HSV comparison.

## Train a new model

The wrapper runs data preparation, training, test evaluation and export. It allows the known incomplete annotations, so inspect the audit first. Choose a fresh run directory each time.

```bash
ROBOTPART2_RUN=runs/new_model bash train_lane.sh --height 288 --width 384
```

A new run uses pretrained TorchVision weights by default and may download them. For further fine-tuning, initialize from the deployment checkpoint.

```bash
ROBOTPART2_RUN=runs/refine bash train_lane.sh --init-checkpoint models/lane_model.pt \
  --epochs 2 --height 288 --width 384 --threads 5 --lr 0.00025
```

This starts a new experiment from the selected model. The reported two-epoch run started from an earlier checkpoint that is outside this repository. Validation mean lane IoU determines which epoch supplies `best.pt`. The wrapper exports `lane_model.pt` in the run directory and leaves the original deployment model untouched.
