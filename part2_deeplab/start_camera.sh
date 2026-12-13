#!/usr/bin/env bash
# Run this on the TurtleBot3 Raspberry Pi.
set -eo pipefail

usage() {
    cat <<'HELP'
Usage: start_camera.sh [pi [camera_id] | usb [device]]
  pi   Raspberry Pi ribbon camera, camera ID defaults to 0.
  usb  Video4Linux USB camera, device defaults to /dev/video0.

Runs on the TurtleBot3 Raspberry Pi and publishes /camera/image_raw
in ROS 2 Humble (default domain 30). Press Ctrl-C to stop the camera.
HELP
}

case ${1:-pi} in
    -h|--help) usage; exit 0 ;;
    pi|usb) ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 2 )); then
    usage >&2
    exit 2
fi
if [[ ! -r /opt/ros/humble/setup.bash ]]; then
    printf '%s\n' 'ROS 2 Humble was not found at /opt/ros/humble/setup.bash.' >&2
    exit 1
fi

source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-30}" ROS_LOCALHOST_ONLY=0 TURTLEBOT3_MODEL=burger

case ${1:-pi} in
    pi)
        exec ros2 launch turtlebot3_bringup camera.launch.py \
            "camera:=${2:-0}" format:=BGR888 width:=640 height:=480
        ;;
    usb)
        device=${2:-/dev/video0}
        if [[ ! -c $device ]]; then
            printf 'Camera device not found: %s\n' "$device" >&2
            exit 1
        fi
        exec ros2 run v4l2_camera v4l2_camera_node --ros-args \
            -r __ns:=/camera -p "video_device:=$device" -p 'image_size:=[640,480]'
        ;;
esac
