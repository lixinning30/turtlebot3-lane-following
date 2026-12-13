"""离线回归：真实 OpenCV/NumPy + ROS 外壳替身，不发送运动命令。

python test_line_follow_ros2_v6.py
不验证 ROS 连接、相机实景或实车动力学。
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import cv2
import numpy as np


class FakeNode:
    def __init__(self, name):
        pass

    def create_publisher(self, *args):
        return SimpleNamespace(publish=lambda msg: None)

    def create_subscription(self, *args):
        return None

    def get_logger(self):
        return SimpleNamespace(error=lambda message: None)


class FakeBridge:
    def imgmsg_to_cv2(self, msg, encoding):
        if msg.image is None:
            raise ValueError("bad image")
        return msg.image


# 仅替换 ROS 导入；直接运行交付文件中的图像处理和控制代码。
path = Path(__file__).with_name("line_follow_ros2_v6.py")
tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
tree.body = [item for item in tree.body
             if not isinstance(item, ast.If)
             and not (isinstance(item, ast.ImportFrom) and
                      item.module.split(".")[0] in
                      {"cv_bridge", "geometry_msgs", "rclpy", "sensor_msgs"})
             and not (isinstance(item, ast.Import) and
                      any(alias.name == "rclpy" for alias in item.names))]
ns = dict(Node=FakeNode, CvBridge=FakeBridge, Twist=SimpleNamespace,
          Image=SimpleNamespace, CompressedImage=SimpleNamespace,
          QoSProfile=lambda **kw: kw,
          ReliabilityPolicy=SimpleNamespace(BEST_EFFORT=1))
exec(compile(tree, str(path), "exec"), ns)
clock = SimpleNamespace(value=10.0)
ns["time"] = SimpleNamespace(monotonic=lambda: clock.value)
DriveController = ns["DriveController"]


def road(shift=0, swapped=False):
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    colors = [(0, 255, 255), (255, 255, 255)]
    if swapped:
        colors.reverse()
    for x, color in zip((80 + shift, 240 + shift), colors):
        cv2.line(image, (x, 150), (x, 239), color, 5)
    return image


def receive(follower, image, at=10.0):
    clock.value = at
    follower.receive(SimpleNamespace(image=image, header=None))


def running_controller(error=.12, heading=.15):
    controller = DriveController(0.0)
    for tick in range(1, 101):
        now = tick * .02
        speed, omega = controller.update(now, error, heading, True, False, now)
    return controller, speed, omega


class ControllerTests(unittest.TestCase):
    def test_single_line_uses_current_steering_and_lower_speed(self):
        controller, _, _ = running_controller()
        v, w = controller.update(2.02, -.15, -.1, True, False, 2.02,
                                 "WHITE_ONLY")
        self.assertEqual(controller.mode, "WHITE_ONLY")
        self.assertAlmostEqual(v, .020)
        self.assertGreater(w, 0)
        controller.update(2.1, 0, 0, False, True, 2.02, "NONE")
        self.assertEqual(controller.mode, "OCCLUSION")
        v, _ = controller.update(2.2, 0, 0, True, False, 2.2, "DUAL")
        self.assertEqual(controller.mode, "RUNNING")
        self.assertGreater(v, .020)

    def test_turn_sign_symmetry_and_reduced_gain(self):
        steer = ns["steering"]
        self.assertLess(steer(.2, .2), 0)
        self.assertAlmostEqual(steer(-.2, -.2), -steer(.2, .2))
        self.assertLess(abs(steer(.2, .2)), .90*.2 + .08*.2)
        self.assertLessEqual(abs(steer(10, 10)), ns["MAX_OMEGA"])

    def test_straight_and_curve_speeds(self):
        controller, speed, omega = running_controller(0, 0)
        self.assertAlmostEqual(speed, .045)
        self.assertEqual(omega, 0)
        _, curve_speed, curve_omega = running_controller(.3, .3)
        self.assertGreaterEqual(curve_speed, .024)
        self.assertLess(curve_speed, speed)
        self.assertLess(curve_omega, 0)

    def test_occlusion_preserves_actual_curvature_and_deadline(self):
        controller, speed, omega = running_controller()
        for now in (2.02, 2.8, 3.49):
            v, w = controller.update(now, .4, -.4, False, True, 2.0)
            self.assertAlmostEqual(v, .020)
            self.assertAlmostEqual(w/v, omega/speed)
            self.assertEqual(controller.mode, "OCCLUSION")
        with self.assertRaises(RuntimeError):
            controller.update(3.5, 0, 0, False, True, 2.0)

    def test_recognition_recovery_and_second_occlusion(self):
        controller, _, _ = running_controller()
        controller.update(2.1, 0, 0, False, True, 2)
        controller.update(2.5, -.1, -.1, True, False, 2.5)
        self.assertEqual(controller.mode, "RUNNING")
        self.assertGreaterEqual(controller.previous_omega, 0)
        controller.update(3.9, 0, 0, False, True, 2.5)
        self.assertEqual(controller.mode, "OCCLUSION")

    def test_no_history_fault_and_disabled_grace_stop(self):
        with self.assertRaises(RuntimeError):
            DriveController(0).update(.1, 0, 0, False, True, 0)
        controller, _, _ = running_controller()
        with self.assertRaises(RuntimeError):
            controller.update(2.02, 0, 0, False, False, 2)
        controller.loss_grace = 0
        with self.assertRaises(RuntimeError):
            controller.update(2.02, 0, 0, False, True, 2)

    def test_no_acceleration_during_startup_occlusion(self):
        controller = DriveController(0)
        initial, _ = controller.update(.1, 0, 0, True, False, .1)
        for now in (.12, .3, 1.0):
            v, _ = controller.update(now, 0, 0, False, True, .1)
            self.assertLessEqual(v, initial)


class VisionTests(unittest.TestCase):
    def test_single_boundary_requires_prior_dual_detection(self):
        for color in ((255, 255, 255), (0, 255, 255)):
            follower = ns["Follower"]()
            image = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.line(image, (240, 150), (240, 239), color, 5)
            receive(follower, image)
            self.assertFalse(follower.valid)
            self.assertIsNone(follower.lane_memory)

    def test_either_boundary_and_color_order_use_half_width(self):
        for swapped in (False, True):
            for visible in ("WHITE_ONLY", "YELLOW_ONLY"):
                follower = ns["Follower"]()
                receive(follower, road(swapped=swapped))
                width = follower.lane_memory["width"].copy()
                image = road(swapped=swapped)
                # 根据真实颜色删除一条线，不假设黄色总在左边。
                missing = ((image[:, :, 0] == 0) if visible == "WHITE_ONLY"
                           else (image[:, :, 0] > 0))
                image[missing] = 0
                receive(follower, image, 10.1)
                self.assertTrue(follower.valid, follower.reason)
                self.assertEqual(follower.tracking_mode, visible)
                self.assertAlmostEqual(follower.error, 0, places=5)
                np.testing.assert_array_equal(follower.lane_memory["width"], width)

    def test_tiny_yellow_patch_does_not_override_continuous_white(self):
        follower = ns["Follower"]()
        receive(follower, road())
        image = road()
        image[:, :160] = 0
        cv2.circle(image, (80, 218), 2, (0, 255, 255), -1)
        receive(follower, image, 10.1)
        self.assertTrue(follower.valid, follower.reason)
        self.assertEqual(follower.tracking_mode, "WHITE_ONLY")

    def test_single_boundary_updates_steering_for_turn_both_directions(self):
        for direction in (-1, 1):
            follower = ns["Follower"]()
            receive(follower, road())
            image = np.zeros((240, 320, 3), dtype=np.uint8)
            points = np.array([(round(240+direction*(239-y)*.25), y)
                               for y in range(150, 240)], dtype=np.int32)
            cv2.polylines(image, [points], False, (255, 255, 255), 5)
            receive(follower, image, 10.1)
            self.assertTrue(follower.valid, follower.reason)
            self.assertEqual(follower.tracking_mode, "WHITE_ONLY")
            self.assertGreater(direction*follower.heading, .01)
            self.assertLess(direction*ns["steering"](follower.error,
                                                    follower.heading), 0)

    def test_perspective_width_is_learned_per_row(self):
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.line(image, (70, 150), (100, 239), (0, 255, 255), 5)
        cv2.line(image, (250, 150), (225, 239), (255, 255, 255), 5)
        follower = ns["Follower"]()
        receive(follower, image)
        self.assertTrue(follower.valid)
        error, heading = follower.error, follower.heading
        image[:, :160] = 0
        receive(follower, image, 10.1)
        self.assertTrue(follower.valid, follower.reason)
        self.assertEqual(follower.tracking_mode, "WHITE_ONLY")
        self.assertAlmostEqual(follower.error, error, delta=.01)
        self.assertAlmostEqual(follower.heading, heading, delta=.02)

    def test_white_only_can_continue_beyond_blind_grace(self):
        follower = ns["Follower"]()
        receive(follower, road(), 10)
        controller = DriveController(8)
        controller.update(10, 0, 0, True, False, 10)
        width = follower.lane_memory["width"].copy()
        for tick in range(1, 161):
            at = 10+tick*.05
            shift = round(12*np.sin(tick*.04))
            image = road(shift=shift)
            image[image[:, :, 0] == 0] = 0
            receive(follower, image, at)
            self.assertTrue(follower.valid, follower.reason)
            v, w = controller.update(at, follower.error, follower.heading,
                                     follower.valid, follower.recoverable,
                                     follower.last_valid, follower.tracking_mode)
            self.assertEqual(controller.mode, "WHITE_ONLY")
            self.assertAlmostEqual(v, .020)
            self.assertLessEqual(abs(w), ns["MAX_OMEGA"])
            np.testing.assert_array_equal(follower.lane_memory["width"], width)
        receive(follower, np.zeros((240, 320, 3), dtype=np.uint8), 18.02)
        controller.update(18.02, follower.error, follower.heading, follower.valid,
                          follower.recoverable, follower.last_valid,
                          follower.tracking_mode)
        self.assertEqual(controller.mode, "OCCLUSION")
        with self.assertRaises(RuntimeError):
            controller.update(20, 0, 0, False, True, follower.last_valid)

    def test_single_blob_and_distant_white_distractor_are_rejected(self):
        for x, short in ((240, True), (170, False)):
            follower = ns["Follower"]()
            receive(follower, road())
            image = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.line(image, (x, 218 if short else 150), (x, 225 if short else 239),
                     (255, 255, 255), 5)
            receive(follower, image, 10.1)
            self.assertFalse(follower.valid)
            self.assertTrue(follower.recoverable)
            self.assertEqual(follower.last_valid, 10)

    def test_resolution_change_discards_old_geometry(self):
        follower = ns["Follower"]()
        receive(follower, road())
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.line(image, (480, 300), (480, 479), (255, 255, 255), 7)
        receive(follower, image, 10.1)
        self.assertFalse(follower.valid)
        self.assertIsNone(follower.lane_memory)

    def test_reacquisition_learns_real_width_again(self):
        follower = ns["Follower"]()
        receive(follower, road())
        original = follower.lane_memory["width"].copy()
        image = road()
        image[:, :160] = 0
        receive(follower, image, 10.1)
        np.testing.assert_array_equal(follower.lane_memory["width"], original)
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.line(image, (90, 150), (90, 239), (0, 255, 255), 5)
        cv2.line(image, (230, 150), (230, 239), (255, 255, 255), 5)
        receive(follower, image, 10.2)
        self.assertTrue(follower.valid)
        self.assertEqual(follower.tracking_mode, "DUAL")
        self.assertAlmostEqual(np.polyval(follower.lane_memory["width"], .9),
                               140/320)

    def test_both_color_orders_find_center(self):
        for swapped in (False, True):
            follower = ns["Follower"]()
            receive(follower, road(swapped=swapped))
            self.assertTrue(follower.valid)
            self.assertAlmostEqual(follower.error, 0, places=5)
            self.assertEqual(follower.last_valid, 10.0)

    def test_occlusion_does_not_refresh_good_detection_time(self):
        follower = ns["Follower"]()
        receive(follower, road())
        for at in (10.1, 10.9, 12.0):
            receive(follower, np.zeros((240, 320, 3), dtype=np.uint8), at)
            self.assertFalse(follower.valid)
            self.assertTrue(follower.recoverable)
            self.assertEqual(follower.last_valid, 10)
        receive(follower, road(shift=10), 12.1)
        self.assertTrue(follower.valid)
        self.assertEqual(follower.last_valid, 12.1)

    def test_edge_ratio_and_recovery_are_separate_checks(self):
        for shift in (-60, 60, -65, 65):
            with self.subTest(shift=shift):
                follower = ns["Follower"]()
                receive(follower, road(shift=shift))
                self.assertAlmostEqual(follower.edge_ratio, abs(shift) / 80)
                self.assertEqual(follower.valid, abs(shift) == 60)
                self.assertTrue(follower.recoverable)
                if not follower.valid:
                    self.assertTrue(follower.reason.startswith("OFF CENTER"))
                    self.assertIsNone(follower.lane_memory)
                    self.assertEqual(follower.last_valid, 0)

    def test_image_error_is_not_an_occlusion(self):
        follower = ns["Follower"]()
        receive(follower, road())
        receive(follower, None, 10.1)
        self.assertFalse(follower.valid)
        self.assertFalse(follower.recoverable)
        self.assertFalse(follower.was_valid)
        self.assertEqual(follower.reason, "IMAGE ERROR")

    def test_image_to_controller_occlusion_and_reacquisition(self):
        follower = ns["Follower"]()
        controller, _, _ = running_controller()
        for at, image, expected in (
                (2.02, np.zeros((240, 320, 3), dtype=np.uint8), "OCCLUSION"),
                (2.2, road(), "RUNNING")):
            follower.last_valid = 2.0
            receive(follower, image, at)
            v, w = controller.update(at, follower.error, follower.heading,
                                     follower.valid, follower.recoverable,
                                     follower.last_valid)
            self.assertGreater(v, 0)
            self.assertLessEqual(abs(w), ns["MAX_OMEGA"])
            self.assertEqual(controller.mode, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
