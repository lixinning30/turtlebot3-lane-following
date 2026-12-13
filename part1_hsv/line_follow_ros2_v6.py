#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V8：阴影分割、时序配对、有限单线记忆与失败图像保存。
在机器人本机运行，预览后回车启动，Ctrl+C停止。
默认10秒；--duration 600 最多10分钟，不自动识别圈数，不含避障。
直线最高0.045 m/s，弯道0.024，单线最高0.020。
弯道中黄线出视野时，只要有车道记忆就靠单边白线推算，不再限时；
完全丢线时按记忆续行最多 LOSS_GRACE 秒，超时才停车。
失败资料保存到 ~/lane_failures/。
"""
from pathlib import Path
import json
import argparse
import math
import select
import signal
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CompressedImage, Image

# 这些是待实车验证的起始值；图像误差没有经过米制标定。
SPEED = 0.045           # 直线最高 m/s
V_MIN = 0.024           # 弯道 m/s；原版 0.012
V_LOST = 0.020          # 遮挡时低速前进；不高于进入遮挡前的实际速度
LOSS_GRACE = 1.5        # 丢线（转弯/遮挡）后按记忆续行的最长时间
MEMORY_TTL = 5.0        # 无有效检测时保留车道记忆的秒数；应大于 loss-grace，供弯道单线推算恢复
K_STEER = 0.60          # 降低横向纠偏力度，减轻弯道向内侧切入
K_HEADING = 0.05        # 降低空间前瞻的提前转向力度
LOWPASS = 0.80
DEADBAND = 0.01
MAX_OMEGA = 0.22
MAX_OMEGA_RATE = 0.40   # rad/s^2；减速、反向时优先撤销旧转向
TIMEOUT = 0.5
SCAN_TOP = 0.62
SCAN_BOTTOM = 0.94
SINGLE_SEARCH_MARGIN = .25  # 单线搜索占图像宽度比例；弯道中可见线偏离记忆预测较大
RAMP_TIME = 1.5


def make_masks(image):
    """颜色仍取原图；暗白线还须比周围背景亮，减少亮地板误检。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, w = image.shape[:2]
    value = hsv[:,:,2]
    size = max(15, int(w*.08) | 1)
    local = cv2.GaussianBlur(value.astype(np.float32), (size,size), 0)
    contrast = value.astype(np.float32)-local
    white = (((hsv[:,:,1] <= 90) & (value >= 65) & (contrast >= 12)) |
             ((hsv[:,:,1] <= 65) & (value >= 205) & (contrast >= 5)))
    yellow = cv2.inRange(hsv, (12,85,55), (40,255,255))
    white = white.astype(np.uint8)*255
    white[:int(h*SCAN_TOP)] = 0
    yellow[:int(h*SCAN_TOP)] = 0
    return white, yellow


def consistent_pair(y, xy, xw, memory, h, w):
    if memory is None or memory['shape'] != (h,w):
        return True
    yn = y/h
    if not memory['y_min'] <= yn <= memory['y_max']:
        return True
    old_y = float(np.polyval(memory['yellow'],yn))*w
    old_w = float(np.polyval(memory['white'],yn))*w
    width = float(np.polyval(memory['width'],yn))*w
    return ((xw-xy)*width>0 and
            max(abs(xy-old_y),abs(xw-old_w)) < .12*w and
            abs((xw-xy)-width) < max(.08*w,.25*abs(width)))


def steering(error, heading):
    """空间前瞻不是时间微分。偏差大时限制反向前瞻的抵消幅度。"""
    center_term = -K_STEER * (error if abs(error) > DEADBAND else 0.0)
    look_term = float(np.clip(-K_HEADING * heading, -.03, .03))
    if abs(error) >= .12 and center_term * look_term < 0:
        look_term = float(np.clip(look_term, -.35*abs(center_term),
                                 .35*abs(center_term)))
    return float(np.clip(center_term + look_term, -MAX_OMEGA, MAX_OMEGA))


class DriveController:
    """正常循线与限时遮挡续行；记忆实际输出的 omega/v，避免低速急转。"""

    def __init__(self, start, speed=SPEED, min_speed=V_MIN,
                 loss_speed=V_LOST, loss_grace=LOSS_GRACE):
        self.start = start
        self.speed = speed
        self.min_speed = min_speed
        self.loss_speed = loss_speed
        self.loss_grace = loss_grace
        self.previous_control = start
        self.previous_speed = 0.0
        self.previous_omega = 0.0
        self.memory_curvature = None
        self.memory_speed = 0.0
        self.curve_until = start
        self.mode = "RUNNING"

    def update(self, now, error, heading, valid, recoverable, last_valid,
               tracking_mode="DUAL"):
        ramp = min(1.0, max(0.0, (now - self.start) / RAMP_TIME))
        dt = min(.10, max(.001, now - self.previous_control))
        if not valid:
            if not recoverable:
                raise RuntimeError("检测异常或明显偏离车道")
            if (self.memory_curvature is None or self.loss_grace <= 0 or
                    now - last_valid >= self.loss_grace):
                raise RuntimeError("持续丢线，超过遮挡续行时限或没有可用行驶记忆")
            # 冻结进入遮挡前的曲率和速度上限，不用旧偏差不断追加转向。
            if self.mode != "OCCLUSION":
                self.memory_speed = min(self.loss_speed, self.previous_speed)
            speed = self.memory_speed
            omega = float(np.clip(self.memory_curvature * speed,
                                  -MAX_OMEGA, MAX_OMEGA))
            self.mode = "OCCLUSION"
        else:
            omega_ref = steering(error, heading)
            if abs(heading) > .12 or abs(omega_ref) > .06:
                self.curve_until = now + 1.0
            bend = min(1.0, max(abs(omega_ref)/.15, abs(heading)/.25,
                               abs(error)/.25))
            if now < self.curve_until:
                bend = max(bend, .75)
            speed = (self.speed - (self.speed-self.min_speed)*bend) * ramp
            if tracking_mode != "DUAL":
                speed = min(speed, self.loss_speed * ramp)
            target = float(np.clip(omega_ref * speed/0.035,
                                   -MAX_OMEGA, MAX_OMEGA))
            previous = self.previous_omega
            if self.previous_speed > 1e-6 and speed < self.previous_speed:
                previous *= speed/self.previous_speed
            if previous * target < 0:
                previous = 0.0
            limit = MAX_OMEGA_RATE * dt
            omega = previous + float(np.clip(target-previous, -limit, limit))
            if speed > 1e-6:
                self.memory_curvature = omega/speed
                self.memory_speed = speed
            self.mode = "RUNNING" if tracking_mode == "DUAL" else tracking_mode
        self.previous_speed = speed
        self.previous_omega = omega
        self.previous_control = now
        return speed, omega


def line_candidates(mask, y):
    """同一采样行上的颜色连通段中心；孤立噪点和大面积地板不算线。"""
    w = mask.shape[1]
    active = np.flatnonzero(np.count_nonzero(mask[y-1:y+2], axis=0) >= 2)
    groups = np.split(active, np.where(np.diff(active) > 1)[0] + 1)
    return [float(g.mean()) for g in groups
            if max(2, round(w*.005)) <= len(g) <= w*.16]


def scan_pairs(white, yellow, memory=None):
    """连续行双线链；左右顺序由图像决定，不做固定单线偏移。"""
    h, w = white.shape
    step = max(3, round(h * .017))
    chains = []
    for y in range(int(h*SCAN_BOTTOM), int(h*SCAN_TOP), -step):
        row = []
        for xy in line_candidates(yellow, y):
            for xw in line_candidates(white, y):
                width = abs(xw-xy)
                if (.16*w < width < .97*w and
                        consistent_pair(y,xy,xw,memory,h,w)):
                    row.append((y, xy, xw))
        updated = []
        for point in row:
            yy, xy, xw = point
            parents = []
            for chain in chains:
                py, a, b = chain[-1]
                if 0 < py-yy <= step*2 and (b-a)*(xw-xy)>0:
                    limit = w*.08*(py-yy)/step
                    if max(abs(a-xy), abs(b-xw)) < limit:
                        parents.append(chain)
            best = max(parents, key=len) if parents else []
            updated.append(best+[point])
        chains.extend(updated)
    # Require multiple rows spanning visible road, not one accidental pair.
    eligible = [c for c in chains if len(c)>=4 and
                c[0][0]-c[-1][0]>=.07*h and c[0][0]>=.80*h]
    if not eligible:
        return []
    # Prefer long chains enclosing the image center near the robot.
    return max(eligible, key=lambda c: len(c)-
               2*abs((c[0][1]+c[0][2])/2-w/2)/w)


def lane_memory(pairs, shape, previous=None):
    """按归一化图像行学习带符号宽度，保留颜色的实际左右顺序。

    单线时 previous 非空，只更新边界搜索位置，不用推测值学习车道宽度。
    """
    h, w = shape
    ys = np.array([p[0] for p in pairs], dtype=float)/h
    xy = np.array([p[1] for p in pairs])/w
    xw = np.array([p[2] for p in pairs])/w
    width = (np.polyfit(ys, xw-xy, 1) if previous is None
             else previous["width"].copy())
    return dict(shape=shape, width=width,
                yellow=np.polyfit(ys, xy, 2), white=np.polyfit(ys, xw, 2),
                y_min=float(ys.min()), y_max=float(ys.max()))


def scan_single(white, yellow, memory):
    """从连续可见的边界及已学宽度推算中心；一点黄色不足以当作一条线。"""
    if memory is None or memory["shape"] != white.shape:
        return [], "NONE"
    h, w = white.shape
    step = max(3, round(h * .017))
    choices = []
    for color, mask in (("white", white), ("yellow", yellow)):
        chains = []
        for y in range(int(h*SCAN_BOTTOM), int(h*SCAN_TOP), -step):
            if not memory["y_min"]-1e-6 <= y/h <= memory["y_max"]+1e-6:
                continue
            pred = float(np.polyval(memory[color], y/h))*w
            updated = []
            for x in line_candidates(mask, y):
                if abs(x-pred) > SINGLE_SEARCH_MARGIN*w:
                    continue
                parents = [chain for chain in chains
                           if 0 < chain[-1][0]-y <= 2*step and
                           abs(chain[-1][1]-x) <
                           .08*w*(chain[-1][0]-y)/step]
                best = max(parents, key=len) if parents else []
                updated.append(best+[(y, x)])
            chains.extend(updated)
        eligible = [c for c in chains if len(c) >= 4 and
                    c[0][0]-c[-1][0] >= .07*h and c[0][0] >= .80*h]
        if not eligible:
            continue
        def score(chain):
            distance = np.mean([abs(x/w-np.polyval(memory[color], y/h))
                                for y, x in chain])
            return len(chain)-4*distance
        chain = max(eligible, key=score)
        ys = np.array([p[0] for p in chain], dtype=float)/h
        xs = np.array([p[1] for p in chain])/w
        fit = np.polyfit(ys, xs, 2)
        if np.max(np.abs(xs-np.polyval(fit, ys))) > .025:
            continue
        reconstructed = []
        for y, x in chain:
            width = float(np.polyval(memory["width"], y/h))*w
            if not .10*w < abs(width) < .99*w:
                break
            # width = x_white - x_yellow，可正可负。
            # 中心到可见边界是半车道宽，不能偏移整个车道宽。
            xy, xw = (x-width, x) if color == "white" else (x, x+width)
            reconstructed.append((y, xy, xw))
        else:
            choices.append((score(chain), reconstructed, color.upper()+"_ONLY"))
    if not choices:
        return [], "NONE"
    _, pairs, mode = max(choices, key=lambda item: item[0])
    return pairs, mode


stop_requested = False


def stop_signal(signum, frame):
    global stop_requested
    stop_requested = True


class Follower(Node):
    def __init__(self):
        super().__init__('local_lane_follower')
        self.bridge = CvBridge()

        self.received = 0.0
        self.sequence = 0
        self.valid = False
        self.recoverable = False
        self.last_valid = 0.0
        self.last_dual = 0.0
        self.raw_image = None
        self.white_mask = None
        self.yellow_mask = None
        self.lane_memory = None
        self.tracking_mode = "NONE"
        self.error = 0.0
        self.last_error = 0.0
        self.heading = 0.0
        self.edge_ratio = 0.0
        self.was_valid = False
        self.status = "PREVIEW"
        self.reason = "WAITING"
        self.image = None
        self.header = None
        self.last_preview = 0.0

        self.motor = self.create_publisher(Twist, '/cmd_vel', 10)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.preview = self.create_publisher(
            CompressedImage, '/lane/debug/compressed', qos)
        self.sub = self.create_subscription(
            Image, '/camera/image_raw', self.receive, qos)

    # ---------------- 图像处理 ----------------
    def receive(self, msg):
        self.valid = False
        self.recoverable = False
        self.tracking_mode = "NONE"
        self.reason = "IMAGE ERROR"
        try:
            image = self.bridge.imgmsg_to_cv2(msg, 'bgr8').copy()
            h, w = image.shape[:2]

            self.raw_image = image.copy()
            white, yellow = make_masks(image)
            self.white_mask, self.yellow_mask = white, yellow
            roi_y = int(h*SCAN_TOP)
            now_image = time.monotonic()
            if now_image-self.last_valid > MEMORY_TTL:
                self.lane_memory = None
            if self.lane_memory is not None and self.lane_memory["shape"] != (h, w):
                self.lane_memory = None
                self.was_valid = False
            pairs = scan_pairs(white, yellow, self.lane_memory)
            mode = "DUAL"
            # 弯道中黄线常先出视野：只要有车道记忆就允许单边白线推算，
            # 不再受 last_dual 时限约束；记忆失效时 scan_single 自行返回空。
            if not pairs:
                pairs, mode = scan_single(white, yellow, self.lane_memory)
            if pairs:
                ys = np.array([p[0] for p in pairs], dtype=float)/h
                centers = np.array([(p[1]+p[2])/2 for p in pairs])
                # 只在真实检测区间内拟合与求值，不向看不见的弯道外推。
                coeff = np.polyfit(ys, centers, min(2, len(pairs)-1))
                near_y = min(.90, float(ys.max()))
                far_y = min(near_y, max(.80, float(ys.min())))
                near = float(np.polyval(coeff, near_y))
                far = float(np.polyval(coeff, far_y))
                raw = (near-w/2)/(w/2)
                heading = (far-near)/(w/2)*.10/max(.05, near_y-far_y)
                alpha = LOWPASS if self.was_valid else 1.0
                self.error = (1-alpha)*self.last_error + alpha*raw
                self.heading = (1-alpha)*self.heading + alpha*heading
                self.last_error = self.error
                # 图像中心与最近检测车道中心的距离 / 半车道宽。
                # 这是像素保护阈值，不是经过标定的轮胎离边界距离。
                nearest = pairs[:3]
                edge_ratios = [abs((a+b)/2-w/2)/max(1.,abs(b-a)/2)
                               for _,a,b in nearest]
                self.edge_ratio = float(np.median(edge_ratios))
                self.valid = abs(raw) < .55 and self.edge_ratio < .80
                # 弯道中车道中心会明显偏离画面中心，允许按记忆续行；
                # 只有车道中心接近画面边缘（raw≈±1）才视为不可续行。
                self.recoverable = abs(raw) < .90
                self.reason = "%s e=%+.2f turn=%+.2f rows=%d" % (
                    mode, self.error, self.heading, len(pairs))
                if not self.valid:
                    self.reason = "OFF CENTER raw=%+.2f edge=%.2f mode=%s" % (raw,self.edge_ratio,mode)
                else:
                    self.tracking_mode = mode
                    if mode == "DUAL":
                        self.last_dual = now_image
                    self.lane_memory = lane_memory(
                        pairs, (h, w), None if mode == "DUAL" else self.lane_memory)
                for y, xy, xw in pairs:
                    # 推算的边界用紫色显示，避免与真实检测混淆。
                    cv2.circle(image, (int(xy), y), 2,
                               (255,0,255) if mode == "WHITE_ONLY" else (0,255,255), -1)
                    cv2.circle(image, (int(xw), y), 2,
                               (255,0,255) if mode == "YELLOW_ONLY" else (0,255,0), -1)
                    cv2.circle(image, (int((xy+xw)/2), y), 2, (0,0,255), -1)
                cv2.line(image, (w//2, roi_y), (w//2,h-1), (255,255,0),1)
            else:
                self.reason = "NO CONSISTENT BOUNDARIES"
                self.recoverable = True

            # 画中画显示掩码
            small_h, small_w = h // 4, w // 4
            if w >= 2 * small_w + 8:
                yellow_small = cv2.cvtColor(
                    cv2.resize(yellow, (small_w, small_h)), cv2.COLOR_GRAY2BGR)
                white_small = cv2.cvtColor(
                    cv2.resize(white, (small_w, small_h)), cv2.COLOR_GRAY2BGR)
                image[0:small_h, 0:small_w] = yellow_small
                cv2.rectangle(image, (0, 0), (small_w, small_h), (0, 255, 0), 1)
                cv2.putText(image, "Yellow", (2, 15), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (0, 255, 0), 1)
                image[0:small_h, w - small_w:w] = white_small
                cv2.rectangle(image, (w - small_w, 0), (w, small_h),
                              (0, 255, 0), 1)
                cv2.putText(image, "White", (w - small_w + 2, 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

            self.image = image
            self.header = msg.header
        except Exception as exc:
            self.valid = False
            self.recoverable = False
            self.tracking_mode = "NONE"
            self.reason = "IMAGE ERROR"
            self.get_logger().error(str(exc))

        self.received = time.monotonic()
        if self.valid:
            self.last_valid = self.received
        self.was_valid = self.valid
        self.sequence += 1

    # ---------------- 输出 ----------------
    def show(self, force=False):
        now = time.monotonic()
        if self.image is None:
            return
        if not force and now - self.last_preview < 0.3:
            return
        image = self.image.copy()
        reason = self.reason
        if self.status != "STOPPED" and now - self.received > TIMEOUT:
            reason = "IMAGE TIMEOUT"
        cv2.putText(image, self.status, (8, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 2)
        cv2.putText(image, reason, (8, 85), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 255), 1)
        ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            msg = CompressedImage()
            msg.header = self.header
            msg.format = 'jpeg'
            msg.data = data.tobytes()
            self.preview.publish(msg)
        self.last_preview = now

    def stop(self):
        self.motor.publish(Twist())

    def camera_publishers(self):
        try:
            return self.sub.get_publisher_count()
        except Exception:
            return -1


def wait_enter_or_auto():
    """必须由真实终端确认；没有终端则拒绝启动。"""
    with open('/dev/tty', 'r') as keyboard:
        while not stop_requested:
            rclpy.spin_once(node, timeout_sec=.03)
            node.stop()
            node.show()
            if select.select([keyboard], [], [], 0)[0]:
                if keyboard.readline() == '':
                    raise RuntimeError("终端断开")
                return
    raise RuntimeError("手动停止")


def main():
    global node
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=10.0)
    parser.add_argument('--speed', type=float, default=SPEED)
    parser.add_argument('--min-speed', type=float, default=V_MIN)
    parser.add_argument('--loss-speed', type=float, default=V_LOST)
    parser.add_argument('--loss-grace', type=float, default=LOSS_GRACE)
    args = parser.parse_args()
    if not all(math.isfinite(v) for v in vars(args).values()):
        parser.error('参数必须是有限数值')
    if not 0 < args.duration <= 600:
        parser.error('duration 必须在 0 到 600 秒之间')
    if not 0 < args.loss_speed <= args.min_speed <= args.speed <= .10:
        parser.error('速度须满足 0 < loss-speed <= min-speed <= speed <= 0.10 m/s')
    if not 0 <= args.loss_grace <= 5:
        parser.error('loss-grace 必须在 0 到 5 秒之间；0 表示丢线立即停车')
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop_signal)

    node = Follower()
    reason = "测试结束"

    try:
        print("版本：SHADOW_TRACK_V8；先看双线预览，回车启动。", flush=True)
        print("直线 %.3f | 弯道最低 %.3f | 遮挡 %.3f m/s，最长 %.1fs"
              % (args.speed, args.min_speed, args.loss_speed, args.loss_grace), flush=True)
        print("按回车起步；Ctrl+C 停车。", flush=True)

        wait_enter_or_auto()

        node.status = "CHECKING"
        count = 0
        previous = node.sequence
        deadline = time.monotonic() + 10
        ready = False
        while time.monotonic() < deadline and not stop_requested:
            rclpy.spin_once(node, timeout_sec=.03)
            node.stop()
            node.show()
            fresh = time.monotonic() - node.received < TIMEOUT
            if not fresh:
                count = 0
            if previous != node.sequence:
                count = count + 1 if (node.valid and fresh and
                                      node.tracking_mode == "DUAL") else 0
                previous = node.sequence
            if count >= 3 and node.motor.get_subscription_count() > 0:
                ready = True
                break

        if stop_requested:
            raise RuntimeError("手动停止")
        if not ready:
            if node.motor.get_subscription_count() == 0:
                raise RuntimeError(
                    "没有运动订阅者：机器人底层节点（/cmd_vel 的订阅者）没起来")
            if count == 0:
                raise RuntimeError(
                    "需要连续双线识别以学习车道宽度，最后状态：" + node.reason)
            raise RuntimeError("未就绪：" + node.reason)

        node.status = "RUNNING"
        start_time = time.monotonic()
        last_log = 0.0
        controller = DriveController(start_time, args.speed, args.min_speed,
                                     args.loss_speed, args.loss_grace)
        print("开始循迹，最多 %.0f 秒，Ctrl+C 停止。" % args.duration, flush=True)

        while not stop_requested:
            rclpy.spin_once(node, timeout_sec=.02)
            now = time.monotonic()
            if stop_requested:
                break
            if now - start_time >= args.duration:
                reason = "到达测试时长"
                break
            if now - node.received > TIMEOUT:
                raise RuntimeError("图像超时（相机停了？）")
            if node.motor.get_subscription_count() == 0:
                raise RuntimeError("运动指令订阅者断开")

            command = Twist()
            e = node.error
            try:
                command.linear.x, command.angular.z = controller.update(
                    now, e, node.heading, node.valid, node.recoverable,
                    node.last_valid, node.tracking_mode)
            except RuntimeError as exc:
                node.stop()
                raise RuntimeError(str(exc) + "：" + node.reason) from exc
            node.status = controller.mode
            node.motor.publish(command)
            node.show()

            if now - last_log >= 1:
                print("已运行 %.1fs | %s | 偏差 %+.3f | 前瞻 %+.3f | 边缘比 %.2f | v %.3f | 转向 %+.3f"
                      % (now - start_time, node.status, e, node.heading, node.edge_ratio, command.linear.x,
                         command.angular.z), flush=True)
                last_log = now

        if stop_requested:
            reason = "手动停止"

    except Exception as exc:
        reason = str(exc)
    finally:
        print("停车原因：" + reason, flush=True)
        node.status = "STOPPED"
        node.reason = reason
        try:
            end_stop = time.monotonic() + 2
            while time.monotonic() < end_stop:
                node.stop()
                node.show()
                time.sleep(.05)
            print("已连续发送零速度2秒。", flush=True)
            if node.raw_image is not None:
                try:
                    folder = Path.home()/"lane_failures"/time.strftime("%Y%m%d_%H%M%S")
                    folder.mkdir(parents=True, exist_ok=True)
                    for name, data in (("raw.png",node.raw_image),
                                       ("white.png",node.white_mask),
                                       ("yellow.png",node.yellow_mask),
                                       ("debug.png",node.image)):
                        if data is not None and not cv2.imwrite(str(folder/name),data):
                            raise IOError("图片保存失败: "+name)
                    (folder/"reason.json").write_text(json.dumps(dict(
                        reason=reason,mode=node.tracking_mode,error=node.error,
                        heading=node.heading,edge_ratio=node.edge_ratio),
                        ensure_ascii=False,indent=2))
                    print("诊断图片已保存："+str(folder),flush=True)
                except Exception as exc:
                    print("诊断保存失败："+str(exc),flush=True)
        except Exception as exc:
            print("零速度发送失败，请立即用实体开关停车：", exc, flush=True)
        finally:
            try:
                node.destroy_node()
            except Exception:
                pass
            if rclpy.ok():
                rclpy.shutdown()
        print("程序结束。", flush=True)


if __name__ == '__main__':
    main()
