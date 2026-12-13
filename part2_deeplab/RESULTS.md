# Evaluation notes

## Segmentation

The [dataset audit](reports/dataset_audit.json) lists 194 usable training images, 61 validation images and 40 test images. Some splits contain different frames from the same recording sequence. These scores describe this particular split. The [training history](reports/training_history.csv) shows why the first refinement epoch supplied the [selected model](reports/validation_metrics.json).

| Mean lane IoU | Lights on, 21 frames | Lights off, 19 frames | All 40 frames |
| --- | ---: | ---: | ---: |
| HSV in the scan region | 52.4% | 62.9% | 56.9% |
| DeepLabV3 in the scan region | 58.6% | 66.3% | 62.3% |
| DeepLabV3 over the full image | 57.6% | 66.5% | 61.8% |

For the [matched-region comparison](reports/scan_region_iou.json), resize each RGB image to 384 × 288 with bilinear interpolation and resize the target with nearest-neighbor interpolation. Run the HSV script's `make_masks` on BGR pixels and the model on RGB pixels. Score rows 178 through 270 inclusive, counting from zero. Ignore pixels with target 255. For each color, divide the pooled intersection by the pooled union across frames, then average the two color scores. Treat the two HSV masks independently where they overlap.

The [full-frame report](reports/test_metrics.json) covers all 288 rows. The lighting groups contain different scenes, so the scores alone cannot isolate the effect of lighting.

## Controller and track

The LI v3 controller retains the earlier segmentation weights and increases the speed targets through bends. It can estimate the center from one reliable marking after seeing a valid pair. A brief loss of both lines and a stale camera frame trigger different responses.

| Measurement | Result | Scope |
| --- | ---: | --- |
| v1 odometry | 73.8 s over 6.10 m | Earlier physical run at a 0.16 m/s straight target |
| v2 simulation | 53.0 s | Simplified circuit, 0.22 m/s straight target |
| v3 simulation | 44.4 s | Same simulated circuit and straight target |
| External recording | About 45.5 s | One pass from 14.3 s to 59.8 s in the original footage |

Only the two simulated laps share the same test protocol. The external recording does not identify a controller version. The time estimate comes from matching the robot's position on the front straight.

The [original ROS 2 loopback report](reports/ros_loopback.json) used recorded frames and no hardware. It measured 30.0 ms median inference time and checked timeout, lane loss and recovery for raw and compressed input. The test did not measure end-to-end delay on a moving robot.
