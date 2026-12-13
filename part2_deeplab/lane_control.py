"""Image-space geometry and velocity control for the TurtleBot3 Burger."""
from dataclasses import dataclass
import math

import numpy as np


BURGER_MAX_SPEED = 0.22
HALF_TRACK_METRES = 0.080
DEFAULT_GAP_LIMIT = 1.0
NEAR_ROW = 0.93
ALIGN_LIMIT = 1.4


@dataclass(frozen=True)
class Command:
    mode: str
    speed: float = 0.0
    turn: float = 0.0
    path: tuple = ()


def boundary(labels, class_id):
    """Trace one continuous line upwards from the near-camera image region."""
    height, width = labels.shape
    chains = []
    for row in np.unique(np.linspace(0.58 * height, 0.98 * height, 26).astype(int))[::-1]:
        pixels = np.flatnonzero(labels[row] == class_id)
        for group in np.split(pixels, np.flatnonzero(np.diff(pixels) > 2) + 1):
            if not 2 <= group.size <= 0.21 * width:
                continue
            y, x = row / (height - 1), float(group.mean()) / (width - 1)
            parents = (chain for chain in chains
                       if 0 < chain[-1][0] - y <= 0.055
                       and abs(chain[-1][1] - x) <= 0.025 + 3.2 * (chain[-1][0] - y))
            parent = max(parents, key=len, default=[])
            chains.append(parent + [(y, x)])
    candidates = (chain for chain in chains if len(chain) >= 5 and chain[0][0] >= 0.85)
    chain = max(candidates, key=lambda points: (len(points), points[0][0]), default=[])
    return dict(chain)


class LaneController:
    def __init__(self, speed, single_speed=0.085, single_limit=None, camera_center=0.5,
                 gap_limit=DEFAULT_GAP_LIMIT):
        self.cruise = speed
        self.single_speed = min(speed, single_speed)
        self.single_limit = single_limit
        self.center = camera_center
        self.gap_limit = gap_limit
        self.reset()

    def reset(self):
        self.side = 0
        self.width = None
        self.last_dual = -math.inf
        self.last_center = None
        self.last_tracked = -math.inf
        self.votes = 0
        self.stop()

    def stop(self):
        self.speed = 0.0
        self.curvature = 0.0
        self.gap_speed = 0.0
        self.align_deadline = None
        self.previous_time = None
        self.ready_frames = 0

    def camera_timeout(self, now, timeout):
        # A late frame stops both wheels. Keep the geometry through a brief pause
        # so a fresh, consistent single edge can reacquire at the same location.
        if now - self.last_tracked < 3 * timeout:
            self.stop()
        else:
            self.reset()

    def paired_path(self, yellow, white):
        common_rows = sorted(yellow.keys() & white.keys())
        pairs = [(y, white[y] - yellow[y]) for y in common_rows
                 if 0.12 <= abs(white[y] - yellow[y]) <= 0.96]
        if len(pairs) < 4:
            return None
        side = int(np.sign(np.median([d for _, d in pairs])))
        matching = [(y, d) for y, d in pairs if side * d > 0]
        if len(matching) < max(4, 0.8 * len(common_rows)):
            return None
        low, high = matching[0][0], matching[-1][0]
        if high < 0.88 or high - low < 0.062:
            return None
        if self.side and self.side != side:
            if high - low < 0.12:
                return None  # Check the long edge on its own if the other is a fragment.
            return 'BOUNDARY ORDER', (), None
        widths = np.array([abs(d) * 0.43 / (y - 0.50) for y, d in matching])
        width = float(np.median(widths))
        width_changed = self.width is not None and not 0.55 * self.width <= width <= 1.60 * self.width
        if width_changed or not 0.16 <= width <= 1.12 or np.median(np.abs(widths - width)) > 0.23 * width:
            if self.width is not None and high - low < 0.12:
                return None
            return 'INVALID WIDTH', (), None
        if not self.side:
            self.votes = self.votes + side if self.votes * side >= 0 else side
            if abs(self.votes) < 2:
                return 'ACQUIRING', (), None
            self.side = side
        path = tuple((y, (white[y] + yellow[y]) / 2) for y, _ in matching)
        return 'DUAL' if low <= 0.79 else 'NEAR PAIR', path, width

    def single_path(self, line, side, margin):
        rows, xs = np.asarray(sorted(line.items())).T
        # A hairpin can double back above the steering lookahead. Fit only the
        # part that supplies the near, middle and preview points.
        used = rows >= 0.69
        rows, xs = rows[used], xs[used]
        if len(rows) < 6 or np.ptp(rows) < 0.12:
            return ()
        fit = np.polyval(np.polyfit(rows, xs, 2), rows)
        centers = fit - side * 0.5 * self.width * (rows - 0.50) / 0.43
        near = np.interp(NEAR_ROW, rows, centers)
        residual = np.abs(fit - xs)
        if (np.quantile(residual, 0.90) > 0.045 or np.max(residual[rows >= 0.86]) > 0.055
                or abs(near - self.last_center) > margin):
            return ()
        return tuple(zip(rows, centers))

    def path(self, yellow, white, now):
        if not (yellow or white):
            return 'NO LANE', (), None
        pair = self.paired_path(yellow, white)
        if pair and pair[0] != 'NEAR PAIR':
            return pair
        if self.width is None:
            return pair or ('ACQUIRE BOTH LINES', (), None)
        if self.single_limit is not None and now - self.last_dual >= self.single_limit:
            return pair or ('SINGLE LIMIT', (), None)

        # A clipped or fragmented second marking need not veto a continuous edge.
        lines = [(line, side) for line, side in ((yellow, -self.side), (white, self.side))
                 if len(line) >= 6 and max(line) >= 0.88 and max(line) - min(line) >= 0.12]
        if not lines:
            return pair or ('NO LANE', (), None)
        margin = 0.085 + 0.28 * min(max(now - self.last_tracked, 0.0), 0.30)
        candidates = [self.single_path(line, side, margin) for line, side in lines]
        candidates = [p for p in candidates if p]
        if not candidates:
            return pair or ('UNSTABLE LINE', (), None)
        if len(candidates) == 2:
            centers = [np.interp([0.84, NEAR_ROW], *np.asarray(p).T) for p in candidates]
            if np.max(np.abs(centers[0] - centers[1])) > 0.10:
                return pair or ('AMBIGUOUS LINES', (), None)
        single = max(candidates, key=len)
        if pair is None:
            return 'SINGLE LINE', single, None

        # Extend a close pair with the visible boundary to look into the bend.
        mode, path, width = pair
        first_row, first_center = path[0]
        rows, centers = np.asarray(single).T
        shift = first_center - np.interp(first_row, rows, centers)
        if rows[0] < first_row <= rows[-1] and abs(shift) <= 0.09:
            path = tuple((y, x + shift) for y, x in single if y < first_row) + path
        return mode, path, width

    def gap_command(self, now):
        """Bridge a visual gap on the last tracked arc, measured from its image time."""
        elapsed = max(0.0, now - self.last_tracked)
        if self.gap_speed == 0.0 or elapsed >= self.gap_limit:
            self.stop()
            return Command('NO LANE')
        # Hold a crawl for half the window, then slow to zero without changing radius.
        self.speed = self.gap_speed * min(1.0, 2.0 * (1.0 - elapsed / self.gap_limit))
        return Command('LANE GAP', self.speed, self.speed * self.curvature)

    def alignment_command(self, now, error, path):
        if self.align_deadline is None or now >= self.align_deadline:
            self.stop()
            return Command('EDGE STOP', path=path)
        return Command('ALIGN TO LANE', 0.0, -math.copysign(0.52, error), path)

    def update(self, labels, now):
        dt = 0.05 if self.previous_time is None else float(np.clip(now - self.previous_time, 0.0, 0.12))
        self.previous_time = now
        mode, path, width = self.path(boundary(labels, 1), boundary(labels, 2), now)
        if not path:
            if self.side == 0 and mode != 'ACQUIRING':
                self.votes = 0
            if mode == 'NO LANE':
                self.ready_frames = 0
                return self.gap_command(now)
            self.stop()
            return Command(mode)

        rows, centers = np.asarray(path).T
        near, middle, far = np.interp([NEAR_ROW, 0.84, 0.73], rows, centers)
        error = float(near - self.center)
        current_width = self.width if width is None else width
        offset = abs(error) / (0.5 * current_width)
        if offset >= 0.92:
            self.stop()
            return Command('EDGE STOP', path=path)
        # On a tight bend the near line can move sideways faster than a slow
        # forward arc will correct. Turn into the measured lane before crossing it.
        enter_alignment = offset >= (0.60 if mode == 'SINGLE LINE' else 0.69)
        if enter_alignment or (self.align_deadline is not None and offset > 0.40):
            if self.align_deadline is None and self.speed > 0 and self.ready_frames >= 2:
                self.align_deadline = now + ALIGN_LIMIT
            self.speed = self.curvature = self.gap_speed = 0.0
            self.last_center = float(near)
            return self.alignment_command(now, error, path)
        self.align_deadline = None
        if width is not None:
            self.width = width if self.width is None else 0.8 * self.width + 0.2 * width
            self.last_dual = now
        self.last_center = float(near)
        if self.ready_frames < 2:
            self.ready_frames += 1
            if self.ready_frames < 2:
                if self.gap_speed > 0.0 and offset <= 0.55:
                    return self.gap_command(now)
                self.speed = self.gap_speed = self.curvature = 0.0
                return Command('ACQUIRING', path=path)

        local, preview = float(middle - near), float(far - near)
        bend = 0.72 * local + 0.28 * preview if local * preview > 0 else local
        target_curvature = float(np.clip(-18.0 * error - 24.0 * bend, -9.0, 9.0))
        if offset > 0.55:
            direction = -math.copysign(1, error)
            target_curvature = direction * max(direction * target_curvature, 3.5 * offset)
        self.curvature += min(1.0, dt / 0.065) * (target_curvature - self.curvature)

        severity = min(1.0, max(abs(bend) / 0.11, offset / 0.72, abs(target_curvature) / 5.0))
        curve_speed = min(self.cruise, 0.100)
        # Keep more of the straight-line speed through gentle bends.
        target_speed = self.cruise + (curve_speed - self.cruise) * severity**1.4
        if mode == 'SINGLE LINE':
            target_speed = min(target_speed, self.single_speed)
        elif mode == 'NEAR PAIR':
            target_speed = min(target_speed, 0.125)
        target_speed = min(target_speed, BURGER_MAX_SPEED / (1 + HALF_TRACK_METRES * abs(self.curvature)))
        self.speed = min(target_speed, self.speed + 0.52 * dt)
        self.last_tracked = now
        self.gap_speed = min(self.speed, self.single_speed, 0.05) if offset <= 0.55 else 0.0
        return Command(mode, self.speed, self.speed * self.curvature, path)
