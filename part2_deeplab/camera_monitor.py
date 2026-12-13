#!/usr/bin/env python3
"""Display the TurtleBot3 camera and the Part 2 lane overlay on the computer."""
import argparse
from collections import deque
import os
import time

import cv2
from cv_bridge import CvBridge, CvBridgeError
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image


WINDOW = 'TurtleBot3 Camera Monitor'
PANEL_WIDTH, PANEL_HEIGHT = 532, 446
FRAME_WIDTH, FRAME_HEIGHT = 510, 366
MUTED = (171, 159, 147)
TEXT = (244, 241, 238)
LIVE = (130, 212, 111)
WAITING = (111, 190, 248)


def label(canvas, value, point, size=0.46, color=TEXT):
    cv2.putText(canvas, value, point, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


class Feed:
    def __init__(self, title, topic):
        self.title = title
        self.topic = topic
        self.image = None
        self.arrivals = deque(maxlen=50)

    def update(self, image):
        if image is None or image.size == 0:
            raise ValueError('empty camera frame')
        self.image = image
        self.arrivals.append(time.monotonic())

    def draw(self, now):
        panel = np.full((PANEL_HEIGHT, PANEL_WIDTH, 3), (37, 32, 27), dtype=np.uint8)
        label(panel, self.title, (14, 25), size=0.63)
        label(panel, self.topic, (14, 46), color=MUTED)
        cv2.rectangle(panel, (10, 59), (521, 426), (23, 20, 17), cv2.FILLED)
        if self.image is None:
            hint = 'Waiting for camera' if self.title == 'Camera' else 'Start ./run_lane.sh for the lane overlay'
            label(panel, hint, (32, 244), size=0.60, color=MUTED)
            return panel

        height, width = self.image.shape[:2]
        factor = min(FRAME_WIDTH / width, FRAME_HEIGHT / height)
        fitted = (max(1, round(width * factor)), max(1, round(height * factor)))
        if fitted != (width, height):
            method = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
            image = cv2.resize(self.image, fitted, interpolation=method)
        else:
            image = self.image
        left = 11 + (FRAME_WIDTH - fitted[0]) // 2
        top = 60 + (FRAME_HEIGHT - fitted[1]) // 2
        panel[top:top + fitted[1], left:left + fitted[0]] = image

        age = now - self.arrivals[-1]
        while len(self.arrivals) > 1 and now - self.arrivals[0] > 2:
            self.arrivals.popleft()
        if age > 1:
            status, color = f'NO SIGNAL  {age:.1f}s since last frame', WAITING
            cv2.rectangle(panel, (11, 60), (521, 92), (23, 20, 17), cv2.FILLED)
            label(panel, status, (22, 82), color=color)
        else:
            elapsed = self.arrivals[-1] - self.arrivals[0]
            fps = f'{(len(self.arrivals) - 1) / elapsed:4.1f} fps' if elapsed > 0 else ''
            status, color = f'LIVE  {width} x {height}   {fps}', LIVE
        label(panel, status, (14, 441), color=color)
        return panel


class CameraMonitor(Node):
    def __init__(self, args):
        super().__init__('part2_camera_monitor')
        self.bridge = CvBridge()
        self.feeds = []
        self.watch('Camera', args.image_topic, args.transport == 'compressed')
        if not args.raw_only:
            self.watch('Lane overlay', args.overlay_topic)

    def watch(self, title, topic, compressed=False):
        feed = Feed(title, topic)
        self.feeds.append(feed)
        message_type = CompressedImage if compressed else Image
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(message_type, topic, lambda msg: self.receive(feed, msg),
                                 qos)

    def receive(self, feed, message):
        try:
            if isinstance(message, CompressedImage):
                image = cv2.imdecode(np.frombuffer(message.data, dtype=np.uint8), cv2.IMREAD_COLOR)
            else:
                image = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
            feed.update(image)
        except (ValueError, RuntimeError, CvBridgeError, cv2.error) as error:
            self.get_logger().warning(f'{feed.topic}: {error}', throttle_duration_sec=2.0)

    def render(self, now):
        panels = [feed.draw(now) for feed in self.feeds]
        if len(panels) == 1:
            return panels[0]
        gutter = np.full((PANEL_HEIGHT, 8, 3), (23, 20, 17), dtype=np.uint8)
        return np.hstack((panels[0], gutter, panels[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transport', choices=('raw', 'compressed'), default='raw')
    parser.add_argument('--image-topic', help='default /camera/image_raw or /camera/image_raw/compressed')
    parser.add_argument('--overlay-topic', default='/lane/overlay')
    parser.add_argument('--raw-only', action='store_true', help='show the camera without the lane panel')
    args = parser.parse_args()
    args.image_topic = args.image_topic or (
        '/camera/image_raw/compressed' if args.transport == 'compressed' else '/camera/image_raw')
    if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
        parser.error('open this monitor in a terminal on the computer desktop')
    cv2.setNumThreads(1)
    rclpy.init(args=[])
    monitor = None
    opened = False
    try:
        monitor = CameraMonitor(args)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        opened = True
        cv2.resizeWindow(WINDOW, PANEL_WIDTH if args.raw_only else 2 * PANEL_WIDTH + 8, PANEL_HEIGHT)
        next_render = 0.0
        while rclpy.ok():
            rclpy.spin_once(monitor, timeout_sec=0.02)
            now = time.monotonic()
            if now >= next_render:
                cv2.imshow(WINDOW, monitor.render(now))
                next_render = now + 0.07
            if (cv2.waitKey(1) & 0xFF) in (27, ord('q')):
                break
            try:
                # GTK on Humble supports the image rectangle even when WND_PROP_VISIBLE is unavailable.
                _, _, width, height = cv2.getWindowImageRect(WINDOW)
            except cv2.error:
                break
            if min(width, height) < 0:
                break
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if opened:
            cv2.destroyAllWindows()
        if monitor is not None:
            monitor.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
