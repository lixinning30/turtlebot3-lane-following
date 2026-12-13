#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-30}" ROS_LOCALHOST_ONLY=0 TURTLEBOT3_MODEL=burger
source ./project_python.sh
exec "$project_python" camera_monitor.py "$@"
