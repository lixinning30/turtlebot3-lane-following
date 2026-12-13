#!/usr/bin/env python3
"""Run the LI v3 camera lane follower on the ROS 2 Humble computer."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import math
import signal
import threading
import time

import cv2
import numpy as np
from PIL import Image as PILImage
import rclpy
import torch
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CompressedImage, Image

from lane_control import BURGER_MAX_SPEED, DEFAULT_GAP_LIMIT, Command, LaneController
from lane_seg.predict import LanePredictor


@dataclass(frozen=True)
class Observation:
    arrival: float
    source_age: float
    image: np.ndarray | None = None
    labels: np.ndarray | None = None
    header: object = None
    error: str = ''


class LaneFollower(Node):
    def __init__(self, args, predictor):
        super().__init__('part2_lane_follower')
        self.args = args
        self.predictor = predictor
        self.controller = LaneController(args.speed, single_limit=args.single_limit,
                                         camera_center=args.camera_center,
                                         gap_limit=getattr(args, 'gap_limit', DEFAULT_GAP_LIMIT))
        self.bridge = CvBridge()
        self.motor = self.create_publisher(Twist, args.cmd_topic, 1) if args.drive else None
        self.overlay = self.create_publisher(Image, args.overlay_topic, 1)
        self.pending = None
        self.observation = None
        self.consumed = None
        self.available = threading.Condition()
        self.closing = False
        self.finished = False
        self.drive_started = None
        self.command = Command('WAIT FOR CAMERA')
        self.last_log = self.last_overlay = -math.inf
        self.logged_mode = ''
        self.previous_stamp = 0

        camera_type = CompressedImage if args.transport == 'compressed' else Image
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.subscription = self.create_subscription(camera_type, args.image_topic, self.receive, qos)
        self.timer = self.create_timer(0.04, self.control)
        self.worker = threading.Thread(target=self.process, name='lane-inference', daemon=True)
        self.worker.start()
        self.get_logger().info(
            f"{'DRIVE' if args.drive else 'PREVIEW'} {args.image_topic} "
            f"({args.transport}) -> {args.cmd_topic if args.drive else args.overlay_topic}; "
            f"LI v3, configured straight speed {args.speed:.2f} m/s")

    def receive(self, message):
        arrival = time.monotonic()
        stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        source_age = 0.0
        if stamp and self.args.check_stamp:
            now = self.get_clock().now().nanoseconds
            source_age = (now - stamp) * 1e-9
            if (source_age < -self.args.timeout or source_age >= self.args.timeout
                    or stamp <= self.previous_stamp):
                return
            self.previous_stamp = stamp
        with self.available:
            self.pending = (arrival, max(0.0, source_age), message)
            self.available.notify()

    def process(self):
        while True:
            with self.available:
                self.available.wait_for(lambda: self.closing or self.pending is not None)
                if self.closing:
                    return
                arrival, source_age, message = self.pending
                self.pending = None
            try:
                if isinstance(message, CompressedImage):
                    bgr = cv2.imdecode(np.frombuffer(message.data, dtype=np.uint8), cv2.IMREAD_COLOR)
                else:
                    bgr = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
                if bgr is None or min(bgr.shape[:2]) < 32:
                    raise ValueError('Camera image is empty or smaller than 32 pixels')
                rgb = PILImage.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                labels = self.predictor.predict(rgb, native_size=True)
                observation = Observation(arrival, source_age, bgr, labels, message.header)
            except Exception as exc:
                observation = Observation(arrival, source_age, error=str(exc))
            with self.available:
                self.observation = observation

    def control(self):
        now = time.monotonic()
        with self.available:
            observation = self.observation
        newest = observation is not self.consumed
        self.consumed = observation
        age = math.inf if observation is None else now - observation.arrival + observation.source_age
        motor_conflict = self.motor is not None and self.count_publishers(self.args.cmd_topic) > 1
        if self.drive_started is not None and self.args.duration > 0 and now - self.drive_started >= self.args.duration:
            self.finished = True
            self.command = Command('DURATION REACHED')
        elif age >= self.args.timeout:
            self.controller.camera_timeout(now, self.args.timeout)
            self.command = Command('CAMERA TIMEOUT' if observation is not None else 'WAIT FOR CAMERA')
        elif observation.error:
            self.controller.reset()
            self.command = Command('IMAGE ERROR')
            if newest:
                self.get_logger().error(observation.error, throttle_duration_sec=2.0)
        elif motor_conflict:
            self.controller.reset()
            self.command = Command('ANOTHER MOTOR PUBLISHER')
        elif self.motor and not self.motor.get_subscription_count():
            self.controller.reset()
            self.command = Command('WAIT FOR MOTOR SUBSCRIBER')
        elif newest:
            frame_time = observation.arrival - observation.source_age
            self.command = self.controller.update(observation.labels, frame_time)

        # Check the blind-motion deadline even between inference results.
        if self.command.mode == 'LANE GAP':
            self.command = self.controller.gap_command(now)
        elif self.command.mode == 'ALIGN TO LANE' and now >= self.controller.align_deadline:
            path = self.command.path
            self.controller.stop()
            self.command = Command('EDGE STOP', path=path)

        if self.motor:
            if not motor_conflict:
                self.publish(self.command)
            if self.drive_started is None and self.command.speed > 0:
                self.drive_started = now
        if newest and observation is not None and observation.image is not None:
            if self.overlay.get_subscription_count() and now - self.last_overlay >= 0.10:
                self.publish_overlay(observation)
                self.last_overlay = now
        log_age = now - self.last_log
        if (self.command.mode != self.logged_mode and log_age >= 0.35) or log_age >= 3.0:
            self.get_logger().info(f'{self.command.mode}: v={self.command.speed:.3f} m/s '
                                   f'w={self.command.turn:+.3f} rad/s, age={age * 1000:.0f} ms')
            self.logged_mode, self.last_log = self.command.mode, now

    def publish(self, command):
        msg = Twist()
        msg.linear.x, msg.angular.z = command.speed, command.turn
        self.motor.publish(msg)

    def publish_overlay(self, observation):
        bgr = observation.image
        height, width = bgr.shape[:2]
        labels = cv2.resize(observation.labels, (width, height), interpolation=cv2.INTER_NEAREST)
        colored = np.array([(0, 0, 0), (0, 255, 255), (255, 255, 0)], dtype=np.uint8)[labels]
        image = bgr.copy()
        foreground = labels != 0
        image[foreground] = cv2.addWeighted(bgr, 0.60, colored, 0.40, 0)[foreground]
        for y, x in self.command.path:
            if 0 <= x <= 1:
                cv2.circle(image, (round(x * (width - 1)), round(y * (height - 1))), 3, (0, 0, 255), -1)
        cv2.putText(image, f'{self.command.mode}  {self.command.speed:.3f} m/s', (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (5, 245, 255), 2)
        msg = self.bridge.cv2_to_imgmsg(image, encoding='bgr8')
        msg.header = observation.header
        self.overlay.publish(msg)

    def close(self):
        self.timer.cancel()
        if self.motor is not None and self.count_publishers(self.args.cmd_topic) == 1:
            for _ in range(4):
                self.publish(Command('STOP'))
                time.sleep(0.04)
        with self.available:
            self.closing = True
            self.available.notify()
        self.worker.join(timeout=1.0)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('models/lane_model.pt'))
    parser.add_argument('--drive', action='store_true', help='enable velocity publishing; default previews only')
    parser.add_argument('--speed', type=float, default=BURGER_MAX_SPEED,
                        help='straight speed in m/s (0 < speed <= 0.22, default: %(default)s)')
    parser.add_argument('--duration', type=float, default=0.0, help='seconds after first motion; 0 runs until Ctrl-C')
    parser.add_argument('--transport', choices=['raw', 'compressed'], default='raw')
    parser.add_argument('--image-topic', help='defaults to /camera/image_raw, or its /compressed topic')
    parser.add_argument('--cmd-topic', default='/cmd_vel')
    parser.add_argument('--overlay-topic', default='/lane/overlay')
    parser.add_argument('--timeout', type=float, default=0.30, help='maximum usable image age in seconds')
    parser.add_argument('--check-stamp', action=argparse.BooleanOptionalAction, default=True,
                        help='validate camera timestamps against the computer ROS clock')
    parser.add_argument('--single-limit', type=float, metavar='SECONDS',
                        help='optional time limit since a paired view for single-line tracking '
                             '(0 disables it; default: while the visible line stays reliable)')
    parser.add_argument('--gap-limit', type=float, default=DEFAULT_GAP_LIMIT, metavar='SECONDS',
                        help='maximum visual gap to bridge on fresh camera frames, 0 to 3 seconds '
                             '(0 stops immediately; default: %(default)s)')
    parser.add_argument('--camera-center', type=float, default=0.5, help='horizontal center of robot in image, 0 to 1')
    parser.add_argument('--device', default='auto', help='auto, cpu, or cuda:0')
    parser.add_argument('--threads', type=int, default=4, help='PyTorch CPU threads')
    args = parser.parse_args()
    args.image_topic = args.image_topic or (
        '/camera/image_raw/compressed' if args.transport == 'compressed' else '/camera/image_raw')
    if not 0 < args.speed <= BURGER_MAX_SPEED:
        parser.error('--speed must be greater than 0 and at most 0.22')
    if not math.isfinite(args.duration) or args.duration < 0 or args.threads < 1:
        parser.error('--duration must be finite and nonnegative; --threads must be positive')
    if not 0.10 <= args.timeout <= 0.75 or not 0 <= args.gap_limit <= 3.0:
        parser.error('--timeout must be between 0.10 and 0.75 and --gap-limit between 0 and 3')
    if args.single_limit is not None and (not math.isfinite(args.single_limit) or args.single_limit < 0):
        parser.error('--single-limit must be finite and nonnegative')
    if not 0.35 <= args.camera_center <= 0.65:
        parser.error('--camera-center must be between 0.35 and 0.65')
    if not all(name.startswith('/') for name in (args.image_topic, args.cmd_topic, args.overlay_topic)):
        parser.error('ROS topic arguments must be absolute names starting with /')
    if not args.checkpoint.is_file():
        parser.error(f'checkpoint not found: {args.checkpoint}')
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    predictor = LanePredictor(args.checkpoint, args.device)
    predictor.predict(PILImage.new('RGB', predictor.size[::-1]), native_size=True)
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, handle_stop)
    node = None
    try:
        node = LaneFollower(args, predictor)
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()


def handle_stop(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == '__main__':
    main()
