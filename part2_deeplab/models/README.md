# Deployment checkpoint

The ROS 2 node expects `lane_model.pt` in this directory. The full Git folder includes it. If you have the source-only archive, copy the separate checkpoint here or supply a compatible checkpoint with `--checkpoint`.

| Property | Value |
| --- | --- |
| Architecture | DeepLabV3 with MobileNetV3-Large |
| Input | 384 × 288 RGB |
| Output | 0 background, 1 yellow line, 2 white line |
| Selected refinement epoch | 1 |
| File size | 44,331,001 bytes |

From `part2_deeplab`, verify the original file with `sha256sum models/lane_model.pt`. The expected SHA-256 digest is

```text
419b40135b43dd3a723e7979da25a37a168244dabccea2ff0335724e0823060c
```

The deployment file contains model parameters and metadata. To resume training with optimizer state, use a training run's `last.pt`.
