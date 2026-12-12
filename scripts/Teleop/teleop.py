"""
U-Arm 摇操 Piper（真机）

流程：连接并使能 -> 回零位 -> 命令循环
  命令循环里：  t + Enter  确定偏移并开始摇操（摇操中再按 Enter 停止，回到命令提示）
                h + Enter  回零位
                直接 Enter  安全关闭并退出

摇操时每一帧
  U-Arm 读绝对角度 -> 校验(范围) + 方向 sign -> EMA 平滑(只关节, 夹爪不平滑)
  -> 加偏移 + 裁剪(限位/限速) -> send_action 给 Piper

"""

import math
import re
import select
import sys
import threading
import time

import numpy as np
import serial
from piper_control import piper_connect, piper_control, piper_init, piper_interface

# ── 常量（相当于简化后的"标定文件"）────────────────────────────
INIT_JOINT_POSITION = [-1.5708, 0.0, 0.0, 0.0, 0.0, 0.0]
SAFE_DISABLE_POSITION = [-1.5708, 0.0, 0.0, 0.02, 0.5, 0.0]
JOINT_SAFE_SPEED = 10  # 回零/回安全位的限速 %
FOLLOW_SPEED = 80  # 摇操时的位控速度 %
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
# 各关节相对接合姿态的变化量缩放：U-Arm 动 1 度，Piper 动 JOINT_SCALE 度。
# J1、J2、J4 是 pitch 关节，当发现 U-Arm 在这几个关节的活动范围不够覆盖 Piper 需要的位形时，可以调整这里缩放
JOINT_SCALE = np.array([1.0, 1.0, 0.5, 1.0, 1.0, 1.0])
GRIPPER_OPEN_RANGE_DEG = 20.0  # 以接合时 J6 读数为基准，增加 0..20 度对应夹爪开启

FPS = 20  # U-Arm 逐个舵机问答，上限约 22Hz
EMA_ALPHA = 0.4  # (0,1]，越小越平滑但越滞后；None 或 1.0 相当于不平滑
MAX_JOINT_SPEED = 1.5  # rad/s，每帧最大变化量 = 速度 / FPS
MAX_GRIPPER_SPEED = 0.15  # m/s
GRIPPER_STREAM_HZ = 200  # 夹爪后台线程的发送频率（约 200Hz 连续发小步长，夹爪才会平滑跟随）
GRIPPER_TOL_LOW_DEG = 5.0  # J6 增加量略小于 0 时（>= -5 度）当作 0，合拢
GRIPPER_TOL_HIGH_DEG = 12.0  # J6 增加量略大于 20 度时（<= 32 度）当作满开；再超出才保持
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


class GripperSender:
    """夹爪流式发送器（后台线程）。

    为什么需要它：每帧(20Hz)直接发一个大步长的夹爪目标，实测夹爪只会偶尔猛冲一下，其余时间
    不理会命令；手柄脚本里夹爪平滑，是因为约 200Hz 连续发"每条只差一点点"的位置。
    这里让后台线程做同样的事：主循环只更新"目标"(set)，线程以 GRIPPER_STREAM_HZ 的频率让
    "发出的值"按 MAX_GRIPPER_SPEED 限速逼近目标，值没变化就不发。

    线程和主循环都会往 CAN 上发命令，所以共用一把锁 self.lock。
    """

    def __init__(self, robot):
        self.robot = robot
        self.lock = threading.Lock()
        self._target = None
        self._cur = robot.get_gripper_state()[0]  # 发出值的起点 = 夹爪当前实测位置
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set(self, position):
        self._target = position

    def _run(self):
        period = 1.0 / GRIPPER_STREAM_HZ
        step = MAX_GRIPPER_SPEED * period  # 每个 tick 最多走多远
        next_tick = time.perf_counter()
        try:
            while not self._stop.is_set():
                target = self._target
                if target is not None:
                    new = self._cur + min(max(target - self._cur, -step), step)
                    if abs(new - self._cur) > 1e-9:  # 没变化就不发
                        self._cur = new
                        with self.lock:
                            self.robot.command_gripper(position=new, effort=GRIPPER_EFFORT)
                next_tick += period
                remaining = next_tick - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                else:
                    next_tick = time.perf_counter()
        except Exception as e:  # noqa: BLE001  线程里的异常不会自己冒出来，要主动打印
            print(f"\n[GripperSender] 夹爪发送线程出错并退出: {e}")

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)


def send_action(robot, sender, action):
    """action 是 7 个数：6 关节(rad) + 夹爪目标(m)。关节直接发；夹爪交给 sender 的后台线程。"""
    with sender.lock:
        robot.command_joint_positions(list(action[:NUM_JOINTS]))
    sender.set(float(action[NUM_JOINTS]))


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
    offset = Piper 当前关节角 - JOINT_SCALE * SIGN * radians(U-Arm 平均读数)
    （缩放围绕接合姿态：map_action 里 q 同样乘 JOINT_SCALE，接合瞬间 q + offset 正好等于 Piper 当前姿态）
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
    offset = piper_q - JOINT_SCALE * SIGN * np.radians(mean[:NUM_JOINTS])
    grip_ref = float(mean[6])
    return offset, grip_ref


def ema(prev, new, alpha):
    """指数移动平均：alpha * new + (1 - alpha) * prev。"""
    if prev is None or alpha is None:
        return new
    return alpha * new + (1 - alpha) * prev


def map_action(raw, prev_action, smooth_q, offset, grip_ref, robot):
    """把一帧 U-Arm 读数变成要发给 Piper 的 action，返回 (action(7,), new_smooth_q)。

    关节：校验(nan/范围) -> JOINT_SCALE*SIGN*radians -> EMA(smooth_q) -> 加偏移
          -> 限位(robot.joint_limits) -> 限速(MAX_JOINT_SPEED / FPS)
    夹爪：delta = raw[6] - grip_ref。action[6] 是夹爪"目标"，不在这里限速（限速在 GripperSender）。
          delta 在 [-GRIPPER_TOL_LOW_DEG, GRIPPER_OPEN_RANGE_DEG + GRIPPER_TOL_HIGH_DEG] 内：
          按 0..GRIPPER_OPEN_RANGE_DEG 映射到 0..robot.gripper_angle_max，略微越界夹到端点；
          超出容差才保持 prev_action 的夹爪目标（挡异常值）。不做 EMA。
    读数无效时整体保持 prev_action。
    """
    # 1. 校验：读失败(nan)或超出 0-270 度，整体保持上一帧
    if np.isnan(raw).any() or (raw < 0).any() or (raw > UARM_RANGE_DEG).any():
        return prev_action.copy(), smooth_q

    # 2. 关节：缩放 + 方向 -> EMA 平滑 -> 加偏移 -> 限位 -> 限速
    q = JOINT_SCALE * SIGN * np.radians(raw[:NUM_JOINTS])
    smooth_q = ema(smooth_q, q, EMA_ALPHA)
    limits = robot.joint_limits
    target = np.clip(smooth_q + offset, limits["min"], limits["max"])

    max_step = MAX_JOINT_SPEED / FPS
    prev_q = prev_action[:NUM_JOINTS]
    new_q = prev_q + np.clip(target - prev_q, -max_step, max_step)

    # 3. 夹爪：不做 EMA，也不限速。容差内映射并夹到 [0, 满开]，超出容差才保持
    delta = raw[6] - grip_ref
    if -GRIPPER_TOL_LOW_DEG <= delta <= GRIPPER_OPEN_RANGE_DEG + GRIPPER_TOL_HIGH_DEG:
        ratio = min(max(delta / GRIPPER_OPEN_RANGE_DEG, 0.0), 1.0)
        new_g = ratio * robot.gripper_angle_max
    else:
        new_g = prev_action[6]

    return np.append(new_q, new_g), smooth_q


def enter_pressed():
    """非阻塞检查 stdin 是否有回车。"""
    if select.select([sys.stdin], [], [], 0)[0]:
        sys.stdin.readline()
        return True
    return False


def teleop_loop(robot, uarm):
    """确定偏移 -> 接合 -> 固定频率循环，按 Enter 停止。"""
    # 1. 确定偏移，失败就回到命令提示
    try:
        offset, grip_ref = determine_offset(uarm, robot)
    except OffsetError as e:
        print(f"偏移检查失败: {e}")
        return
    print(f"offset(rad) = {np.round(offset, 4).tolist()}")

    # 2. 接合：第一帧 action = Piper 当前姿态，不会跳变
    gripper, _effort = robot.get_gripper_state()
    prev_action = np.array(list(robot.get_joint_positions()) + [gripper])
    smooth_q = None
    begin_follow(robot)
    sender = GripperSender(robot)  # 夹爪由后台线程流式发送

    # 3. 固定频率循环
    print("摇操中，按 Enter 停止（Ctrl+C 退出程序）")
    dt = 1.0 / FPS
    next_tick = time.perf_counter()
    last_print = 0.0
    frames = invalid = overruns = 0
    try:
        while True:
            raw = uarm.read_angles()
            action, smooth_q = map_action(
                raw, prev_action, smooth_q, offset, grip_ref, robot
            )
            send_action(robot, sender, action)
            prev_action = action

            frames += 1
            invalid += int(np.isnan(raw).any())  # 只统计读失败的帧

            if enter_pressed():
                break

            now = time.perf_counter()
            if now - last_print > 0.5:
                last_print = now
                g_meas = robot.get_gripper_state()[0]
                print(
                    f"\r  frames {frames}  invalid {invalid}  overrun {overruns}  "
                    f"gripper target {action[6]:.4f} / meas {g_meas:.4f} m",
                    end="",
                    flush=True,
                )

            next_tick += dt
            remaining = next_tick - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            else:
                overruns += 1
                next_tick = time.perf_counter()  # 落后了就重新对表，不要连续补帧
    finally:
        sender.stop()  # 不管怎么退出循环，都要停掉夹爪线程
    print()
    print(f"摇操结束，共 {frames} 帧")


# ── 主流程 ─────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("连接 Piper 与 U-Arm...")
    print("=" * 60)

    robot = connect_piper()
    uarm = None  # 先占位：UArm(...) 打开失败时 finally 里也能安全判断
    try:
        uarm = UArm(UARM_PORT, UARM_BAUDRATE)

        print("\nmoving to zero position...")
        builtin_move(robot, INIT_JOINT_POSITION)

        print()
        print("=" * 60)
        print("enter 't' then Enter: 开始摇操（摇操中按 Enter 停止）")
        print("enter 'h' then Enter: 回零位")
        print("empty line: 安全关闭")
        print("=" * 60)

        while True:
            command = input("command [t/h/Enter]: ").strip().lower()
            if not command:
                break
            if command == "h":
                builtin_move(robot, INIT_JOINT_POSITION)
            elif command == "t":
                input("请把 U-Arm 放回座上并保持静止，按 Enter 开始 ")
                teleop_loop(robot, uarm)
            else:
                print("unknown command; use 't', 'h', or Enter to shutdown.")
    except KeyboardInterrupt:
        print("\nCtrl+C received")
    finally:
        # 不管哪一步出错或被中断，都关串口、回安全位、失能
        if uarm is not None:
            uarm.close()
        time.sleep(1)
        safe_shutdown(robot)
        print("done.")


if __name__ == "__main__":
    main()
