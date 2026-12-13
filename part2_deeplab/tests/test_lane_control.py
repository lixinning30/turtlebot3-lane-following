import unittest

import numpy as np

from lane_control import LaneController


def markings(colors=(1, 2), order=1, offset=0.0, bend=0.0):
    height, width = 144, 192
    labels = np.zeros((height, width), dtype=np.uint8)
    for row in range(int(0.55 * height), height):
        y = row / (height - 1)
        center = 0.5 + offset + bend * (0.93 - y)
        half_width = 0.32 * (y - 0.5) / 0.43
        for color in colors:
            side = -order if color == 1 else order
            x = round((center + side * half_width) * (width - 1))
            if 1 <= x < width - 1:
                labels[row, x-1:x+2] = color
    return labels


def acquire(controller, start=0.0, **geometry):
    pair = markings(**geometry)
    for frame in range(11):
        command = controller.update(pair, start + frame / 10)
    assert command.mode == 'DUAL' and command.speed > 0
    return command


class LaneTrackingTest(unittest.TestCase):
    def test_sustained_single_line_steers_in_both_track_directions(self):
        for order in (-1, 1):
            for color in (1, 2):
                with self.subTest(order=order, color=color):
                    controller = LaneController(0.16)
                    acquire(controller, order=order)
                    for frame in range(1, 81):
                        mask = markings((color,), order, order * 0.17 * frame / 80, 0.20 * order)
                        cmd = controller.update(mask, 1 + frame / 10)
                        self.assertEqual(cmd.mode, 'SINGLE LINE')
                        self.assertGreater(cmd.speed, 0.0)
                        self.assertLessEqual(cmd.speed, 0.085)
                    self.assertLess(order * cmd.turn, 0.0)

    def test_fast_profile_commands_for_straights_and_corners(self):
        controller = LaneController(0.22)
        straight = acquire(controller)
        self.assertAlmostEqual(straight.speed, 0.22, places=3)
        corner = controller.update(markings(bend=1.15), 1.1)
        self.assertEqual(corner.mode, 'DUAL')
        self.assertAlmostEqual(corner.speed, 0.100, places=3)
        self.assertLess(corner.turn, 0.0)

        partial = markings()
        top = partial[:int(0.82 * partial.shape[0])]
        top[top == 2] = 0
        near = controller.update(partial, 1.2)
        self.assertEqual(near.mode, 'NEAR PAIR')
        self.assertAlmostEqual(near.speed, 0.125, places=3)
        single = controller.update(markings((1,)), 1.3)
        self.assertEqual(single.mode, 'SINGLE LINE')
        self.assertAlmostEqual(single.speed, 0.085, places=3)

        # A lower operator-selected cruise speed also limits curves and single edges.
        slow = LaneController(0.045)
        acquire(slow)
        for i, mask in enumerate((markings(bend=1.15), partial, markings((2,)))):
            self.assertLessEqual(slow.update(mask, 1.1 + i/10).speed, 0.045)

    def test_clipped_second_marking_does_not_veto_the_visible_line(self):
        controller = LaneController(0.16)
        acquire(controller)
        mask = markings((1,), bend=0.30)
        mask[122:138, 10:13] = 2
        cmd = controller.update(mask, 1.1)
        self.assertEqual(cmd.mode, 'SINGLE LINE')
        self.assertLess(cmd.turn, 0.0)
        self.assertGreater(cmd.speed, 0.0)

    def test_gap_preserves_turn_radius_slows_then_stops(self):
        controller = LaneController(0.16)
        last = acquire(controller, bend=-0.35)
        self.assertGreater(last.turn, 0.0)
        blank = markings(())
        previous_speed = last.speed
        for t in (1.1, 1.4, 1.7, 1.93):
            cmd = controller.update(blank, t)
            self.assertEqual(cmd.mode, 'LANE GAP')
            self.assertGreater(cmd.speed, 0.0)
            self.assertLessEqual(cmd.speed, min(0.05, previous_speed))
            self.assertAlmostEqual(cmd.turn / cmd.speed, last.turn / last.speed)
            previous_speed = cmd.speed
        for t in (2.0, 2.5):
            cmd = controller.gap_command(t)
            self.assertEqual((cmd.speed, cmd.turn), (0.0, 0.0))
        single = markings((2,), bend=-0.35)
        self.assertEqual(controller.update(single, 2.6).speed, 0.0)
        self.assertGreater(controller.update(single, 2.7).speed, 0.0)

    def test_reacquisition_during_gap_requires_consecutive_observations(self):
        controller = LaneController(0.16)
        acquire(controller)
        blank, single = markings(()), markings((1,))
        self.assertEqual(controller.update(blank, 1.1).mode, 'LANE GAP')
        self.assertEqual(controller.update(single, 1.2).mode, 'LANE GAP')
        self.assertEqual(controller.update(single, 1.3).mode, 'SINGLE LINE')
        for frame in range(1, 14):
            mask = blank if frame % 2 else single
            cmd = controller.update(mask, 1.3 + frame / 10)
        self.assertEqual((cmd.speed, cmd.turn), (0.0, 0.0))

    def test_no_blind_start_or_coasting_from_an_unsafe_observation(self):
        controller = LaneController(0.16)
        for t, colors in enumerate(((), (1,), (1,), ())):
            self.assertEqual(controller.update(markings(colors), t / 10).speed, 0.0)
        acquire(controller, start=0.4)
        self.assertEqual(controller.update(markings(order=-1), 1.5).mode, 'BOUNDARY ORDER')
        self.assertEqual(controller.update(markings(()), 1.6).speed, 0.0)
        for t, offset in ((1.7, 0.07), (1.8, 0.14)):
            controller.update(markings((1,), offset=offset), t)
        align = controller.update(markings((1,), offset=0.20), 1.9)
        self.assertEqual(align.mode, 'ALIGN TO LANE')
        self.assertEqual(align.speed, 0.0)
        self.assertLess(align.turn, 0.0)
        edge = controller.update(markings((1,), offset=0.31), 2.0)
        self.assertEqual((edge.speed, edge.turn), (0.0, 0.0))
        blank = controller.update(markings(()), 2.1)
        self.assertEqual((blank.speed, blank.turn), (0.0, 0.0))

    def test_alignment_is_bounded_and_can_resume_after_centering(self):
        controller = LaneController(0.16)
        acquire(controller)
        for time, offset in ((1.1, -0.07), (1.2, -0.14), (1.3, -0.20)):
            cmd = controller.update(markings((2,), offset=offset), time)
        self.assertEqual(cmd.mode, 'ALIGN TO LANE')
        self.assertGreater(cmd.turn, 0.0)
        self.assertEqual(controller.update(markings((2,), offset=-0.14), 1.4).speed, 0.0)
        self.assertGreater(controller.update(markings((2,), offset=-0.10), 1.5).speed, 0.0)
        single = markings((2,), offset=-0.20)
        self.assertEqual(controller.update(single, 1.7).mode, 'ALIGN TO LANE')
        for t in (3.11, 3.2, 4.0):
            cmd = controller.update(single, t)
            self.assertEqual((cmd.speed, cmd.turn), (0.0, 0.0))

    def test_camera_jitter_requires_fresh_observations_and_long_outage_resets(self):
        controller = LaneController(0.16)
        acquire(controller)
        controller.camera_timeout(1.34, 0.30)
        self.assertEqual(controller.gap_command(1.35).speed, 0.0)
        single = markings((1,))
        self.assertEqual(controller.update(single, 1.40).speed, 0.0)
        self.assertEqual(controller.update(single, 1.50).mode, 'SINGLE LINE')
        controller.camera_timeout(2.50, 0.30)
        self.assertEqual(controller.update(single, 2.6).mode, 'ACQUIRE BOTH LINES')

    def test_configured_limits(self):
        controller = LaneController(0.16, single_limit=0.5, gap_limit=0)
        acquire(controller)
        self.assertEqual(controller.update(markings((1,)), 1.1).mode, 'SINGLE LINE')
        self.assertEqual(controller.update(markings((1,)), 1.5).mode, 'SINGLE LIMIT')
        acquire(controller, start=2.0)
        self.assertEqual(controller.update(markings(()), 3.01).speed, 0.0)


if __name__ == '__main__':
    unittest.main()
