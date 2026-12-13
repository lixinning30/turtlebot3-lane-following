# Camera-only lane following on TurtleBot3 Burger

**Robotics Project, MSc Computer Vision, Université Bourgogne Europe, 2026**

Li Xinning and Agbani Miracle

The robot follows yellow and white lane markings with a forward-facing camera. Part I finds the markings with OpenCV. Part II uses a DeepLabV3 model with a MobileNetV3-Large backbone and runs inference on a remote computer. Both controllers estimate a path from the lane boundaries and send linear speed and yaw rate to the robot over ROS 2.

| Component | Entry point | What it does |
| --- | --- | --- |
| Part I | [HSV follower](part1_hsv/line_follow_ros2_v6.py) | Applies color and local contrast thresholds, pairs line segments and estimates lane width. |
| Part II | [ROS 2 follower](part2_deeplab/lane_follower.py) | Runs segmentation and publishes the lane overlay. The default mode previews the result. |
| Steering | [LI v3 controller](part2_deeplab/lane_control.py) | Tracks paired or single boundaries and limits speed in curves. |
| Model | [Training and inference](part2_deeplab/lane_seg/) | Prepares labels, trains the model, evaluates it and exports a deployment checkpoint. |

## Results

We compared both detectors on 40 test frames at 384 × 288 pixels. We scored the part of the image that the HSV controller scans. The scores measure pixel overlap with the annotations before steering or lane fitting.

| Marking | HSV IoU | DeepLabV3 IoU |
| --- | ---: | ---: |
| Yellow | 66.4% | 62.8% |
| White | 47.4% | 61.8% |
| **Mean** | **56.9%** | **62.3%** |

DeepLabV3 gained 14.4 percentage points on white and lost 3.6 points on yellow. Its **full-frame** mean lane IoU was 61.8%. The [evaluation notes](part2_deeplab/RESULTS.md) explain the two scoring regions, lighting groups and lap times.

## Try the offline tests

Run these commands from the repository root in an environment with Python 3.10+, NumPy and OpenCV. The HSV tests use a ROS test double. Neither suite needs the robot, training data or model weights.

```bash
python3 -m unittest discover -s part1_hsv -v
(cd part2_deeplab && python3 -m unittest discover -s tests -v)
```

## Run on the robot

Use Ubuntu 22.04 and ROS 2 Humble with the TurtleBot3 bringup packages, OpenCV, cv_bridge and the ROS Python packages. Set the same ROS domain on both machines. In each new ROS terminal run the following commands.

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=30 ROS_LOCALHOST_ONLY=0 TURTLEBOT3_MODEL=burger
```

On the Raspberry Pi, start the base and camera in separate terminals. Skip the camera command if a driver already publishes `/camera/image_raw`. Run the camera script from the repository root.

```bash
# Terminal 1
ros2 launch turtlebot3_bringup robot.launch.py

# Terminal 2
bash part2_deeplab/start_camera.sh pi
```

Use one controller at a time. Stop teleoperation and other publishers to `/cmd_vel` before starting either follower. Start with both lane boundaries visible. Use Ctrl+C to stop the follower.

### Part I / HSV baseline

On the robot, start the follower in an interactive terminal. It publishes zero velocity during preview. Press Enter to request motion after checking the preview. The default trial lasts 10 seconds.

```bash
python3 part1_hsv/line_follow_ros2_v6.py --duration 10
```

The node subscribes to `/camera/image_raw` and publishes JPEG previews on `/lane/debug/compressed`. It saves diagnostic frames in `~/lane_failures/`. The original file name ends in `v6` and the script prints `SHADOW_TRACK_V8` at startup.

### Part II / DeepLabV3 and LI v3

On the remote computer, use the system Python for ROS 2 Humble. The virtual environment inherits the system installation of ROS and OpenCV.

```bash
cd part2_deeplab
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
```

Check the [model file and checksum](part2_deeplab/models/README.md) before previewing. Run each command below in a separate terminal inside `part2_deeplab`.

```bash
# Terminal 1. Preview only.
bash run_lane.sh

# Terminal 2. Compare the camera view with /lane/overlay.
bash monitor_camera.sh
```

For `/camera/image_raw/compressed`, add `--transport compressed` to both commands. The monitor needs a graphical desktop. The overlay marks the yellow and white boundaries in yellow and cyan. Red dots indicate the estimated lane center.

Stop the preview follower before a short drive. Keep the camera transport consistent with the preview.

```bash
bash run_lane.sh --drive --speed 0.10 --duration 10
```

With `--drive`, omitting `--duration` lets the controller run until interrupted. The default straight speed target is 0.22 m/s. See [training and offline inference](part2_deeplab/TRAINING.md) to use the model without ROS.

## Project history and acknowledgments

The baseline comes from the team's standalone HSV script. The deployed Part II controller comes from LI v3. The earlier Robotpart2 implementation supplied the training workflow, evaluation reports and the same model weights. This repository keeps one copy of each component.

The course project follows the ROBOTIS TurtleBot3 AutoRace task. The segmentation code uses TorchVision's DeepLabV3 implementation. The original Robotpart2 documentation credits OpenAI Codex for implementation assistance. Codex also helped organize the repository, adapt the offline tests and verify the reported scores.

The course restricts code sharing. Keep this submission private and follow the instructor's rules on collaboration and AI assistance.
