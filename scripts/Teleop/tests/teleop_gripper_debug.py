"""
夹爪调试版摇操（基于 scripts/Teleop/teleop.py 复制修改，只用于排查夹爪卡顿/不跟随）。

与 teleop.py 的区别：
  - 每帧把夹爪相关数据写进 CSV（scripts/Teleop/tests/logs/），结束时再写一份文字汇总，
    终端实时显示一行：U-Arm J6 读数、目标/下发/实测夹爪、夹爪状态位、各步耗时
  - 命令 t：摇操（和 teleop.py 相同，多了记录）
  - 命令 g：夹爪脚本测试，不用 U-Arm，按固定曲线(斜坡/保持/阶跃/正弦)下发夹爪，
            用来判断"夹爪本身能不能跟住命令"，和 U-Arm、关节无关
  - 命令 e <值>：改夹爪力 effort（N·m），方便同一次运行里对比
  - 命令 r <hz>：夹爪命令重发频率。0 = 每帧(20Hz)发一次，和 teleop.py 相同；
                 如 200 = 后台线程把"最新夹爪目标"以 200Hz 重复发出，主循环仍 20Hz 更新目标
  - 命令 s <hz>：夹爪流式发送（>0 时优先于 r）。后台线程以该频率让"发出的值"按夹爪限速逼近目标，
                 每帧值都不同、没变化就不发——模仿 reference/gamepad_joint_control.py 的夹爪发法
  - 命令 h：回零；空行：安全关闭
  - 启动参数 --gripper-only：摇操时只下发夹爪，不下发关节（排查关节命令是否影响夹爪）
  - 启动参数 --resend-hz / --stream-hz：同命令 r / s 的初始值

跑 g 前请确认夹爪内没有物体、周围无障碍。
"""

import argparse
import csv
import math
import re
import select
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import serial
from piper_control import piper_connect, piper_control, piper_init, piper_interface

# ── 常量（相当于简化后的"标定文件"）────────────────────────────
INIT_JOINT_POSITION = [-1.5708, 0.0, 0.0, 0.0, 0.0, 0.0]
SAFE_DISABLE_POSITION = [-1.5708, 0.0, 0.0, 0.02, 0.5, 0.0]
JOINT_SAFE_SPEED = 10  # 回零/回安全位的限速 %
FOLLOW_SPEED = 30  # 摇操时的位控速度 %
GRIPPER_EFFORT = 1.0  # 摇操时的夹爪力 N·m
MOVE_TIMEOUT = 12.0
MOVE_THRESHOLD = 0.01

UARM_PORT = "/dev/ttyUSB0"
UARM_BAUDRATE = 115200
NUM_JOINTS = 6
NUM_SERVOS = 7  # 6 关节 + 夹爪
UARM_RANGE_DEG = 270.0  # 众灵舵机行程 0-270 度，超出范围的读数视为无效
REPLY_TIMEOUT_S = 0.015  # 等单个舵机回复的最长时间
SIGN = np.array([1, 1, 1, 1, -1, -1])  # J0-J3 同向，J4-J5 反向
GRIPPER_OPEN_RANGE_DEG = 20.0  # 以接合时 J6 读数为基准，增加 0..20 度对应夹爪开启

FPS = 20  # U-Arm 逐个舵机问答，上限约 22Hz
EMA_ALPHA = 0.4  # (0,1]，越小越平滑但越滞后；None 或 1.0 相当于不平滑
MAX_JOINT_SPEED = 1.5  # rad/s，每帧最大变化量 = 速度 / FPS
MAX_GRIPPER_SPEED = 0.15  # m/s
OFFSET_SAMPLES = 30  # 确定偏移时读多少帧取平均
OFFSET_MAX_STD_DEG = 0.5  # 这些帧里各舵机允许的最大标准差，超过说明 U-Arm 没静止


# ── Piper ──────────────────────────────────────────────────
def probe_enabled(check_fn, label, sample_count=5):
    """多次采样判断使能状态，防止单次误判。"""
    time.sleep(0.3)
    samples = [check_fn() for _ in range(sample_count) if not time.sleep(0.05)]
    enabled = any(samples)
    print(f"  {label} samples={samples} -> {'enabled' if enabled else 'disabled'}")
    return enabled


def connect_piper():
    ports = piper_connect.find_ports()
    print(f"found ports: {ports}")
    piper_connect.activate(ports)
    active = piper_connect.active_ports()
    if not active:
        raise RuntimeError("No active CAN ports found.")
    print(f"active ports: {active}")

    robot = piper_interface.PiperInterface(can_port=active[0])

    if not probe_enabled(robot.is_arm_enabled, "arm"):
        print("resetting arm...")
        piper_init.reset_arm(
            robot,
            arm_controller=piper_interface.ArmController.POSITION_VELOCITY,
            move_mode=piper_interface.MoveMode.JOINT,
        )
    if not probe_enabled(robot.is_gripper_enabled, "gripper"):
        print("resetting gripper...")
        piper_init.reset_gripper(robot)
    return robot


def builtin_move(robot, target):
    """阻塞式限速移动到目标关节角。"""
    with piper_control.BuiltinJointPositionController(
        robot, rest_position=None
    ) as ctrl:
        robot.set_arm_mode(speed=JOINT_SAFE_SPEED)
        print(f"  moving to {target}")
        ok = ctrl.move_to_position(
            target, threshold=MOVE_THRESHOLD, timeout=MOVE_TIMEOUT
        )
        print(f"  reached: {ok}")


def safe_shutdown(robot):
    """回安全位后失能夹爪和臂。"""
    print("moving to safe position...")
    builtin_move(robot, SAFE_DISABLE_POSITION)
    time.sleep(1)
    robot.disable_gripper()
    robot.disable_arm()
    print("arm and gripper disabled.")


def begin_follow(robot):
    """切到位控跟随模式，之后每帧 command_joint_positions 才会生效。"""
    robot.set_arm_mode(
        speed=FOLLOW_SPEED,
        arm_controller=piper_interface.ArmController.POSITION_VELOCITY,
        move_mode=piper_interface.MoveMode.JOINT,
    )


def send_action(robot, action):
    """action 是 7 个数：6 关节(rad) + 夹爪(m)。"""
    robot.command_joint_positions(list(action[:NUM_JOINTS]))
    robot.command_gripper(position=float(action[NUM_JOINTS]), effort=GRIPPER_EFFORT)


# ── U-Arm ──────────────────────────────────────────────────
class UArm:
    """U-Arm 舵机串口读取（参考 scripts/Uarm_teleop/Zhonglin_servo/servo_zero.py）。

    角度(deg) = (pwm - 500) / 2000 * 270。
    注意：这条舵机总线一次只能处理一条命令，必须逐个舵机"问一个、等回复"。
    """

    def __init__(self, port, baudrate):
        self.ser = serial.Serial(port, baudrate, timeout=0.01)

    def _query(self, servo):
        """问一个舵机的角度，收到它的回复就立刻返回，最长等 REPLY_TIMEOUT_S。"""
        self.ser.reset_input_buffer()
        self.ser.write(f"#{servo:03d}PRAD!".encode("ascii"))
        buf = ""
        deadline = time.perf_counter() + REPLY_TIMEOUT_S
        while time.perf_counter() < deadline:
            buf += self.ser.read_all().decode("ascii", errors="ignore")
            match = re.search(rf"#{servo:03d}P(\d{{4}})", buf)
            if match:
                return (int(match.group(1)) - 500) / 2000 * 270
            time.sleep(0.0005)
        return math.nan

    def read_angles(self):
        return np.array([self._query(i) for i in range(NUM_SERVOS)])

    def close(self):
        self.ser.close()


# ── 数据流 ─────────────────────────────────────────────────
class OffsetError(Exception):
    """确定偏移失败（读不到、超范围、U-Arm 没静止）。"""


def determine_offset(uarm, robot):
    """U-Arm 静止时多帧取平均，得到 (offset(6,), grip_ref)。

    关节角与夹爪偏移公式：
    offset = Piper 当前关节角 - SIGN * radians(U-Arm 平均读数)
    grip_ref = 平均读数里 J6 的值，夹爪映射以它为基准。
    """
    a = np.array([uarm.read_angles() for _ in range(OFFSET_SAMPLES)])  # 形状 (30, 7)

    if np.isnan(a).any():
        raise OffsetError("读取失败（有 nan），检查串口或接线")
    if (a < 0).any() or (a > UARM_RANGE_DEG).any():
        raise OffsetError("读数超出 0-270 度")
    std = a.std(axis=0)
    if std.max() > OFFSET_MAX_STD_DEG:
        raise OffsetError(
            f"U-Arm 不够静止，各舵机标准差(deg)={np.round(std, 3).tolist()}"
        )

    mean = a.mean(axis=0)
    piper_q = np.array(robot.get_joint_positions())
    offset = piper_q - SIGN * np.radians(mean[:NUM_JOINTS])
    grip_ref = float(mean[6])
    return offset, grip_ref


def ema(prev, new, alpha):
    """指数移动平均：alpha * new + (1 - alpha) * prev。"""
    if prev is None or alpha is None:
        return new
    return alpha * new + (1 - alpha) * prev


def map_action(raw, prev_action, smooth_q, offset, grip_ref, robot):
    """把一帧 U-Arm 读数变成要发给 Piper 的 action，返回 (action(7,), new_smooth_q)。

    关节：校验(nan/范围) -> SIGN*radians -> EMA(smooth_q) -> 加偏移
          -> 限位(robot.joint_limits) -> 限速(MAX_JOINT_SPEED / FPS)
    夹爪：delta = raw[6] - grip_ref；0 <= delta <= GRIPPER_OPEN_RANGE_DEG 时
          映射到 0..robot.gripper_angle_max 并限速；否则保持 prev_action 的夹爪值。不做 EMA。
    读数无效时整体保持 prev_action。
    """
    # 1. 校验：读失败(nan)或超出 0-270 度，整体保持上一帧
    if np.isnan(raw).any() or (raw < 0).any() or (raw > UARM_RANGE_DEG).any():
        return prev_action.copy(), smooth_q

    # 2. 关节：方向 -> EMA 平滑 -> 加偏移 -> 限位 -> 限速
    q = SIGN * np.radians(raw[:NUM_JOINTS])
    smooth_q = ema(smooth_q, q, EMA_ALPHA)
    limits = robot.joint_limits
    target = np.clip(smooth_q + offset, limits["min"], limits["max"])

    max_step = MAX_JOINT_SPEED / FPS
    prev_q = prev_action[:NUM_JOINTS]
    new_q = prev_q + np.clip(target - prev_q, -max_step, max_step)

    # 3. 夹爪：不做 EMA，增加量在 0..20 度内才映射，否则保持
    delta = raw[6] - grip_ref
    if 0.0 <= delta <= GRIPPER_OPEN_RANGE_DEG:
        g_target = delta / GRIPPER_OPEN_RANGE_DEG * robot.gripper_angle_max
        g_step = MAX_GRIPPER_SPEED / FPS
        new_g = prev_action[6] + np.clip(g_target - prev_action[6], -g_step, g_step)
    else:
        new_g = prev_action[6]

    return np.append(new_q, new_g), smooth_q


def enter_pressed():
    """非阻塞检查 stdin 是否有回车。"""
    if select.select([sys.stdin], [], [], 0)[0]:
        sys.stdin.readline()
        return True
    return False


# ── 调试：记录与汇总 ────────────────────────────────────────
LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_COLUMNS = [
    "t_s", "phase",
    "raw_j6_deg", "grip_ref_deg", "delta_deg", "in_range",  # U-Arm 侧
    "g_target_m", "g_cmd_m", "g_meas_m", "g_effort_nm",  # 夹爪：目标 / 下发 / 实测 / 实测力
    "fb_stamp", "fb_hz",  # 夹爪反馈的时间戳与刷新率（时间戳不变 = 反馈没更新）
    "enabled", "drv_err", "overcurrent", "overheat", "lowvolt",  # 夹爪状态位
    "uarm_read_ms", "send_joint_ms", "send_grip_ms", "loop_dt_ms",  # 各步耗时
]


def gripper_snapshot(robot):
    """读一次夹爪反馈（SDK 缓存里最新的一帧）和状态位。"""
    msgs = robot.piper.GetArmGripperMsgs()
    st = msgs.gripper_state
    foc = st.foc_status
    return {
        "g_meas_m": st.grippers_angle / 1e6,
        "g_effort_nm": st.grippers_effort / 1e3,
        "fb_stamp": msgs.time_stamp,
        "fb_hz": msgs.Hz,
        "enabled": int(foc.driver_enable_status),
        "drv_err": int(foc.driver_error_status),
        "overcurrent": int(foc.driver_overcurrent),
        "overheat": int(foc.driver_overheating or foc.motor_overheating),
        "lowvolt": int(foc.voltage_too_low),
    }


class RunLog:
    """把每帧一行的记录攒在内存里，结束时一次性写 CSV 和文字汇总。"""

    def __init__(self, kind, effort, tag):
        LOG_DIR.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        eff = f"{effort:g}".replace(".", "p")  # 带小数点会被 with_suffix 当成扩展名截断
        self.stem = LOG_DIR / f"gripper_{kind}_{stamp}_eff{eff}_{tag}"
        self.rows = []

    def add(self, **fields):
        row = {c: math.nan for c in LOG_COLUMNS}
        row["phase"] = ""
        row.update(fields)
        self.rows.append(row)

    def save(self, settings):
        csv_path = self.stem.with_suffix(".csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            writer.writeheader()
            writer.writerows(self.rows)
        text = summarize(self.rows, settings)
        txt_path = self.stem.with_suffix(".txt")
        txt_path.write_text(text + "\n", encoding="utf-8")
        print()
        print(text)
        print(f"\n  csv    : {csv_path}")
        print(f"  summary: {txt_path}")


def summarize(rows, settings):
    n = len(rows)
    head = ["设置: " + ", ".join(f"{k}={v}" for k, v in settings.items())]
    if n < 3:
        return "\n".join(head + [f"帧数太少（{n}）"])

    def col(name):
        return np.array([r[name] for r in rows], dtype=float)

    t, cmd, meas = col("t_s"), col("g_cmd_m"), col("g_meas_m")
    stamp = col("fb_stamp")
    lines = head
    lines.append(f"帧数 {n}，时长 {t[-1]:.1f}s")

    # 耗时
    for label, name in [("U-Arm 读取", "uarm_read_ms"), ("关节下发", "send_joint_ms"),
                        ("夹爪下发", "send_grip_ms"), ("整圈间隔", "loop_dt_ms")]:
        v = col(name)
        if not np.isnan(v).all():
            lines.append(f"{label}(ms)  mean {np.nanmean(v):.2f}  max {np.nanmax(v):.2f}")

    # U-Arm 侧
    in_range = col("in_range")
    if not np.isnan(in_range).all():
        hold = int((in_range == 0).sum())
        lines.append(f"J6 增加量在 0..{GRIPPER_OPEN_RANGE_DEG:g}° 内的帧 {int((in_range == 1).sum())}，"
                     f"范围外(夹爪保持)的帧 {hold}（{hold / n:.0%}）")

    # 命令 vs 实测
    d_cmd = np.abs(np.diff(cmd)) > 1e-5
    d_meas = np.abs(np.diff(meas)) > 1e-5
    lines.append(f"下发值有变化的帧 {int(d_cmd.sum())}，实测值有变化的帧 {int(d_meas.sum())}")
    lines.append(f"下发 min/max {cmd.min():.4f}/{cmd.max():.4f} m，实测 min/max {meas.min():.4f}/{meas.max():.4f} m")
    err = cmd - meas
    lines.append(f"|下发-实测|(mm)  mean {np.abs(err).mean() * 1e3:.1f}  max {np.abs(err).max() * 1e3:.1f}")

    if np.ptp(cmd) > 1e-3:  # 下发值有明显变化才估滞后
        dt_ms = float(np.mean(np.diff(t)) * 1e3)
        errs = [np.abs(cmd[: n - k] - meas[k:]).mean() for k in range(0, min(11, n - 1))]
        best = int(np.argmin(errs))
        lines.append(f"实测滞后下发约 {best} 帧（≈{best * dt_ms:.0f} ms），对齐后平均误差 {errs[best] * 1e3:.1f} mm")

    # 卡住：下发和实测差得多，但实测 5 帧内几乎没动
    stuck = 0
    for k in range(5, n):
        if abs(err[k]) > 0.003 and abs(meas[k] - meas[k - 5]) < 0.0002:
            stuck += 1
    lines.append(f"卡住的帧（差>3mm 且实测 5 帧几乎没动）: {stuck}")

    # 稳态误差：下发值连续 10 帧不变时，实测和它差多少
    steady = [k for k in range(10, n) if np.all(np.abs(np.diff(cmd[k - 10: k + 1])) < 1e-5)]
    if steady:
        se = err[steady]
        lines.append(f"下发值静止时(共 {len(steady)} 帧)的稳态误差(mm)  mean {-se.mean() * 1e3:+.1f}  max {np.abs(se).max() * 1e3:.1f}"
                     "（正数=实测比下发大）")

    # 反馈是否在更新、状态位
    lines.append(f"夹爪反馈时间戳没更新的帧比例 {np.mean(np.diff(stamp) == 0):.0%}，反馈刷新率 {np.nanmean(col('fb_hz')):.0f} Hz")
    lines.append(f"实测夹爪力(N·m)  mean {np.nanmean(col('g_effort_nm')):.2f}  max {np.nanmax(col('g_effort_nm')):.2f}")
    flags = {k: int(np.nansum(col(k))) for k in ["drv_err", "overcurrent", "overheat", "lowvolt"]}
    lines.append(f"夹爪未使能的帧 {int((col('enabled') == 0).sum())}；状态位触发帧数 {flags}")
    return "\n".join(lines)


def live(line):
    """在同一行原地刷新。"""
    print("\r" + line + "\033[K", end="", flush=True)


class Pacer:
    """固定节拍：按绝对时间表 sleep，落后就重新对表。"""

    def __init__(self, fps):
        self.dt = 1.0 / fps
        self.next_tick = time.perf_counter()
        self.overruns = 0

    def wait(self):
        self.next_tick += self.dt
        remaining = self.next_tick - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        else:
            self.overruns += 1
            self.next_tick = time.perf_counter()


class GripperSender:
    """夹爪命令发送器，三种模式：

    直接模式（resend_hz=0, stream_hz=0）：set() 时立刻发一次，每个主循环帧一次，和 teleop.py 相同。
    重发模式（resend_hz>0）：后台线程以该频率把"最新目标"原样重复发出。
    流式模式（stream_hz>0，优先于重发）：后台线程以该频率让"发出的值"按 MAX_GRIPPER_SPEED 限速逼近
      最新目标，每帧发出的值都不同、值没变化就不发。这是模仿 reference/gamepad_joint_control.py 的
      夹爪发法（每个 tick 只加零点几到几毫米、没动作就不发），那个脚本在真机上夹爪是平滑的。

    多个线程都会往 CAN 上发命令，所以用 self.lock 保护；主循环发关节命令时也要拿这把锁。
    """

    def __init__(self, robot, resend_hz, stream_hz):
        self.robot = robot
        self.resend_hz = resend_hz
        self.stream_hz = stream_hz
        self.hz = stream_hz if stream_hz > 0 else resend_hz
        self.lock = threading.Lock()
        self._target = None  # (position, effort)
        self._stop = threading.Event()
        self.last_sent = None  # 最近一次真正发到总线上的夹爪位置
        self._cur = robot.get_gripper_state()[0] if stream_hz > 0 else None
        self.sent = 0
        self.first = self.last = None
        self.max_gap = 0.0
        self.send_ms_sum = self.send_ms_max = 0.0
        self._thread = None
        if self.hz > 0:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _send(self, position, effort):
        t0 = time.perf_counter()
        with self.lock:
            self.robot.command_gripper(position=position, effort=effort)
        t1 = time.perf_counter()
        self.last_sent = position
        if self.last is not None:
            self.max_gap = max(self.max_gap, t1 - self.last)
        else:
            self.first = t1
        self.last = t1
        self.sent += 1
        ms = (t1 - t0) * 1e3
        self.send_ms_sum += ms
        self.send_ms_max = max(self.send_ms_max, ms)

    def set(self, position, effort):
        self._target = (position, effort)
        if self.hz <= 0:
            self._send(position, effort)

    def _run(self):
        period = 1.0 / self.hz
        next_tick = time.perf_counter()
        while not self._stop.is_set():
            target = self._target
            if target is not None:
                if self.stream_hz > 0:
                    position, effort = target
                    step = MAX_GRIPPER_SPEED * period
                    new = self._cur + min(max(position - self._cur, -step), step)
                    if abs(new - self._cur) > 1e-9:  # 没有变化就不发
                        self._cur = new
                        self._send(new, effort)
                else:
                    self._send(*target)
            next_tick += period
            remaining = next_tick - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            else:
                next_tick = time.perf_counter()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def stats(self):
        """实际发出的夹爪命令统计，写进汇总里，用来确认发送方式真的生效。"""
        if self.sent < 2 or self.last == self.first:
            return {"grip_cmds_sent": self.sent}
        return {
            "grip_cmds_sent": self.sent,
            "grip_cmd_actual_hz": round((self.sent - 1) / (self.last - self.first), 1),
            "grip_cmd_max_gap_ms": round(self.max_gap * 1e3, 1),
            "grip_cmd_send_ms_mean": round(self.send_ms_sum / self.sent, 3),
            "grip_cmd_send_ms_max": round(self.send_ms_max, 3),
        }


# ── 摇操（带记录）──────────────────────────────────────────
def teleop_loop(robot, uarm, effort, gripper_only, resend_hz, stream_hz):
    try:
        offset, grip_ref = determine_offset(uarm, robot)
    except OffsetError as e:
        print(f"偏移检查失败: {e}")
        return
    print(f"offset(rad) = {np.round(offset, 4).tolist()}  grip_ref = {grip_ref:.2f} deg")

    gripper, _effort = robot.get_gripper_state()
    prev_action = np.array(list(robot.get_joint_positions()) + [gripper])
    smooth_q = None
    begin_follow(robot)

    settings = {"mode": "teleop", "effort": effort, "gripper_speed": MAX_GRIPPER_SPEED,
                "gripper_only": gripper_only, "resend_hz": resend_hz, "stream_hz": stream_hz, "fps": FPS, "ema_alpha": EMA_ALPHA}
    log = RunLog("teleop", effort, f"rs{resend_hz:g}_st{stream_hz:g}")
    sender = GripperSender(robot, resend_hz, stream_hz)
    print("摇操中，按 Enter 停止（Ctrl+C 退出程序）")
    pacer = Pacer(FPS)
    t_start = prev_loop = time.perf_counter()
    last_print = 0.0
    try:
        while True:
            t0 = time.perf_counter()
            raw = uarm.read_angles()
            t1 = time.perf_counter()
            action, smooth_q = map_action(raw, prev_action, smooth_q, offset, grip_ref, robot)
            prev_action = action

            delta = raw[6] - grip_ref
            in_range = int(0.0 <= delta <= GRIPPER_OPEN_RANGE_DEG)  # nan 时为 0
            g_target = float(np.clip(delta / GRIPPER_OPEN_RANGE_DEG, 0.0, 1.0) * robot.gripper_angle_max)

            t2 = time.perf_counter()
            if not gripper_only:
                with sender.lock:
                    robot.command_joint_positions(list(action[:NUM_JOINTS]))
            t3 = time.perf_counter()
            sender.set(float(action[NUM_JOINTS]), effort)
            t4 = time.perf_counter()

            snap = gripper_snapshot(robot)
            now = time.perf_counter()
            sent_now = sender.last_sent if sender.last_sent is not None else float(action[6])
            log.add(t_s=now - t_start, phase="teleop",
                    raw_j6_deg=raw[6], grip_ref_deg=grip_ref, delta_deg=delta, in_range=in_range,
                    g_target_m=g_target, g_cmd_m=sent_now,
                    uarm_read_ms=(t1 - t0) * 1e3, send_joint_ms=(t3 - t2) * 1e3,
                    send_grip_ms=(t4 - t3) * 1e3, loop_dt_ms=(now - prev_loop) * 1e3, **snap)
            prev_loop = now

            if enter_pressed():
                break
            if now - last_print > 0.25:
                last_print = now
                live(f"t {now - t_start:5.1f}s | J6 {raw[6]:6.1f} d{delta:+5.1f}"
                     f"{' ok ' if in_range else ' HOLD'} | tgt {g_target:.4f} cmd {sent_now:.4f} "
                     f"meas {snap['g_meas_m']:.4f} err {sent_now - snap['g_meas_m']:+.4f} | "
                     f"eff {snap['g_effort_nm']:.2f} en{snap['enabled']} e{snap['drv_err']}"
                     f"{snap['overcurrent']}{snap['overheat']}{snap['lowvolt']} | "
                     f"snd {(t4 - t3) * 1e3:.1f}ms ovr {pacer.overruns}")
            pacer.wait()
    finally:
        sender.stop()
        settings["overruns"] = pacer.overruns
        settings.update(sender.stats())
        log.save(settings)


# ── 夹爪脚本测试（不用 U-Arm）──────────────────────────────
def gripper_test(robot, effort, resend_hz, stream_hz):
    gmax = robot.gripper_angle_max
    phases = [  # (名称, 时长 s, 目标 = f(p)，p 为阶段内进度 0..1)
        ("ramp_open", 1.5, lambda p: gmax * p),
        ("hold_open", 1.0, lambda p: gmax),
        ("ramp_close", 1.5, lambda p: gmax * (1 - p)),
        ("hold_closed", 1.0, lambda p: 0.0),
        ("step_open", 1.0, lambda p: gmax),
        ("step_close", 1.0, lambda p: 0.0),
        ("half_wave", 3.0, lambda p: gmax / 2 * (1 - math.cos(2 * math.pi * p))),
    ]
    settings = {"mode": "gripper_test", "effort": effort, "resend_hz": resend_hz, "stream_hz": stream_hz, "fps": FPS, "gripper_max": gmax}
    log = RunLog("test", effort, f"rs{resend_hz:g}_st{stream_hz:g}")
    sender = GripperSender(robot, resend_hz, stream_hz)
    print("夹爪脚本测试开始（按 Enter 中止）")
    pacer = Pacer(FPS)
    t_start = prev_loop = time.perf_counter()
    last_print = 0.0
    try:
        for name, duration, target_fn in phases:
            frames = int(duration * FPS)
            for k in range(frames):
                cmd = float(target_fn(k / frames))
                t3 = time.perf_counter()
                sender.set(cmd, effort)
                t4 = time.perf_counter()
                snap = gripper_snapshot(robot)
                now = time.perf_counter()
                sent_now = sender.last_sent if sender.last_sent is not None else cmd
                log.add(t_s=now - t_start, phase=name, g_cmd_m=sent_now,
                        send_grip_ms=(t4 - t3) * 1e3, loop_dt_ms=(now - prev_loop) * 1e3, **snap)
                prev_loop = now
                if enter_pressed():
                    print("\n已中止")
                    return
                if now - last_print > 0.25:
                    last_print = now
                    live(f"{name:<11} | tgt {cmd:.4f} cmd {sent_now:.4f} meas {snap['g_meas_m']:.4f} "
                         f"err {sent_now - snap['g_meas_m']:+.4f} | eff {snap['g_effort_nm']:.2f} "
                         f"en{snap['enabled']} e{snap['drv_err']}{snap['overcurrent']}"
                         f"{snap['overheat']}{snap['lowvolt']} | snd {(t4 - t3) * 1e3:.1f}ms")
                pacer.wait()
        sender.set(0.0, effort)  # 收尾：合上
        time.sleep(0.5)  # 重发模式下给后台线程留点时间把这个目标发出去
    finally:
        sender.stop()
        settings["overruns"] = pacer.overruns
        settings.update(sender.stats())
        log.save(settings)


# ── 主流程 ─────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="夹爪调试版摇操")
    p.add_argument("--effort", type=float, default=GRIPPER_EFFORT, help="夹爪力 N·m，默认 %(default)s")
    p.add_argument("--gripper-speed", type=float, default=MAX_GRIPPER_SPEED,
                   help="夹爪限速 m/s，默认 %(default)s")
    p.add_argument("--gripper-only", action="store_true", help="摇操时只下发夹爪，不下发关节")
    p.add_argument("--stream-hz", type=float, default=0.0,
                   help="夹爪流式发送频率 Hz（模仿手柄脚本：发出值限速逼近目标、没变化不发）；>0 时优先于 --resend-hz")
    p.add_argument("--resend-hz", type=float, default=0.0,
                   help="夹爪命令重发频率 Hz；0=每帧发一次(默认)，如 200=后台线程高频重发最新目标")
    return p.parse_args()


def main():
    global MAX_GRIPPER_SPEED  # 调试版允许用命令行改夹爪限速，map_action 读的是这个全局变量
    args = parse_args()
    MAX_GRIPPER_SPEED = args.gripper_speed
    effort = args.effort
    resend_hz = max(args.resend_hz, 0.0)
    stream_hz = max(args.stream_hz, 0.0)

    print("=" * 60)
    print("夹爪调试：连接 Piper 与 U-Arm...")
    print("=" * 60)

    robot = connect_piper()
    effort = min(max(effort, 0.0), robot.gripper_effort_max)
    uarm = None
    try:
        uarm = UArm(UARM_PORT, UARM_BAUDRATE)

        print("\nmoving to zero position...")
        builtin_move(robot, INIT_JOINT_POSITION)

        print()
        print("=" * 60)
        print("t: 摇操(带记录)   g: 夹爪脚本测试(不用 U-Arm)")
        print("e <值>: 改夹爪力   r <hz>: 改夹爪重发频率(0=每帧一次)   s <hz>: 夹爪流式发送(0=关)")
        print("h: 回零位         空行: 安全关闭")
        print("=" * 60)

        while True:
            print(f"[effort={effort:g} N·m (max {robot.gripper_effort_max:g}), "
                  f"gripper_speed={MAX_GRIPPER_SPEED:g} m/s, gripper_only={args.gripper_only}, "
                  f"resend_hz={resend_hz:g}, stream_hz={stream_hz:g}]")
            command = input("command [t/g/e <值>/r <hz>/s <hz>/h/Enter]: ").strip().lower()
            if not command:
                break
            if command == "h":
                builtin_move(robot, INIT_JOINT_POSITION)
            elif command == "t":
                input("请把 U-Arm 放回座上并保持静止，按 Enter 开始 ")
                teleop_loop(robot, uarm, effort, args.gripper_only, resend_hz, stream_hz)
            elif command == "g":
                gripper_test(robot, effort, resend_hz, stream_hz)
            elif command.startswith("e "):
                try:
                    effort = min(max(float(command[2:]), 0.0), robot.gripper_effort_max)
                except ValueError:
                    print("用法: e 1.0")
            elif command.startswith("r "):
                try:
                    resend_hz = min(max(float(command[2:]), 0.0), 500.0)
                except ValueError:
                    print("用法: r 200   （0 = 每帧发一次）")
            elif command.startswith("s "):
                try:
                    stream_hz = min(max(float(command[2:]), 0.0), 500.0)
                except ValueError:
                    print("用法: s 200   （0 = 关闭流式）")
            else:
                print("unknown command.")
    except KeyboardInterrupt:
        print("\nCtrl+C received")
    finally:
        if uarm is not None:
            uarm.close()
        time.sleep(1)
        safe_shutdown(robot)
        print("done.")


if __name__ == "__main__":
    main()
