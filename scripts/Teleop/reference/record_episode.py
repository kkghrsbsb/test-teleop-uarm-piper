"""
模拟 LeRobot 录制 episode（为 LeRobot 数据采集做准备），流程对应 docs/images：

  episode 生命周期：  Piper 回零(限速, U-Arm 在座上) -> 确定偏移(多帧平均+检查)
                      -> 接合并录制(Piper 跟随 U-Arm) -> episode 结束，回到复位阶段
  每帧数据流：        U-Arm 读绝对角度 -> 校验(范围检查)+方向 sign -> 加本轮偏移+裁剪(限位/限速)
                      -> send_action 给 Piper -> 记录 action（与发出去的是同一份角度）
  夹爪：以确定偏移时 U-Arm 的 J6 读数为基准，增加 0..open_range_deg 对应夹爪开启 0..最大行程，
        增加量变负或超出范围则保持上一帧夹爪值。

不依赖 lerobot，按它的字段命名把每个 episode 存成 npz + json：
  observation.state  (N,7)  Piper 实测 6 关节(rad) + 夹爪(m)
  action             (N,7)  发给 Piper 的 6 关节(rad) + 夹爪(m)
  timestamp / frame_index / episode_index，另有 uarm.raw_deg / uarm.valid 便于调标定

运行方式（--uarm / --piper 分别选 real 或 sim，默认都是 real）：
  离线自测，不接任何硬件：   python record_episode.py --uarm sim --piper sim --non-interactive
  dry-run，只读真 U-Arm，Piper 用仿真替身（不会动机械臂）：   python record_episode.py --piper sim
  Piper 为 sim 时默认弹出 MuJoCo 窗口显示 agilex_piper 模型，不需要窗口加 --no-viewer。
  真机：                    python record_episode.py            （需要先填好 calibration.json）
"""

import argparse
import json
import math
import re
import select
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NUM_JOINTS = 6
NUM_SERVOS = 7  # 6 关节 + 夹爪
STATE_NAMES = [f"joint_{i + 1}" for i in range(NUM_JOINTS)] + ["gripper"]
MOVE_THRESHOLD = 0.01
MOVE_TIMEOUT = 12.0
REPLY_TIMEOUT_S = 0.015  # 等单个舵机回复的最长时间
UARM_SERVO_RANGE_DEG = 270.0  # 众灵舵机行程 0-270 deg（PWM 500-2500）


# ══ 标定 ═══════════════════════════════════════════════════════════
class Calibration:
    def __init__(self, path):
        self.path = Path(path)
        self.raw = json.loads(self.path.read_text(encoding="utf-8"))
        r = self.raw
        self.calibrated = bool(r.get("calibrated", False))
        self.port = r["uarm"]["port"]
        self.baudrate = int(r["uarm"]["baudrate"])
        self.uarm_min = self._vec(r["uarm"]["range_deg"]["min"], NUM_SERVOS, "uarm.range_deg.min")
        self.uarm_max = self._vec(r["uarm"]["range_deg"]["max"], NUM_SERVOS, "uarm.range_deg.max")
        self.sign = self._vec(r["mapping"]["sign"], NUM_JOINTS, "mapping.sign")
        if not np.all(np.abs(self.sign) == 1):
            raise ValueError("mapping.sign 只能是 +1 或 -1")
        self.grip_range_deg = float(r["mapping"]["gripper"]["open_range_deg"])
        if self.grip_range_deg <= 0:
            raise ValueError("mapping.gripper.open_range_deg 必须大于 0")
        p = r["piper"]
        self.zero = self._vec(p["zero_position"], NUM_JOINTS, "piper.zero_position")
        self.safe = self._vec(p["safe_position"], NUM_JOINTS, "piper.safe_position")
        self.reset_speed = int(p["reset_speed_percent"])
        self.follow_speed = int(p["follow_speed_percent"])
        self.margin = float(p["limit_margin_rad"])
        self.max_joint_speed = self._vec(p["max_joint_speed_rad_s"], NUM_JOINTS, "piper.max_joint_speed_rad_s")
        self.max_gripper_speed = float(p["max_gripper_speed_m_s"])
        o = r["offset"]
        self.offset_samples = int(o["num_samples"])
        self.offset_max_std_deg = float(o["max_std_deg"])
        seat = o.get("seat_deg")
        self.seat_deg = None if seat is None else self._vec(seat, NUM_JOINTS, "offset.seat_deg")
        self.seat_tolerance_deg = float(o["seat_tolerance_deg"])
        self.max_invalid = int(r["safety"]["max_consecutive_invalid_frames"])

    @staticmethod
    def _vec(values, n, name):
        arr = np.asarray(values, dtype=float)
        if arr.shape != (n,):
            raise ValueError(f"{name} 需要 {n} 个数，实际 {arr.shape}")
        return arr


# ══ U-Arm（主臂）═══════════════════════════════════════════════════
class UArm:
    """U-Arm 舵机串口读取。协议沿用 scripts/Uarm_teleop/Zhonglin_servo/servo_zero.py。"""

    def __init__(self, port, baudrate):
        import serial  # 延迟导入：sim 模式不需要 pyserial

        self.ser = serial.Serial(port, baudrate, timeout=0.01)
        for i in range(NUM_SERVOS):  # 释放力矩，主臂才能被手动拖动
            self._xfer(f"#{i:03d}PULK!")

    def _xfer(self, cmd, wait=0.01):
        self.ser.write(cmd.encode("ascii"))
        time.sleep(wait)
        return self.ser.read_all().decode("ascii", errors="ignore")

    @staticmethod
    def _parse(text, servo, pwm_min=500, pwm_max=2500, angle_range=270):
        match = re.search(f"#{servo:03d}P(\\d{{4}})", text)
        if not match:
            return math.nan
        return (int(match.group(1)) - pwm_min) / (pwm_max - pwm_min) * angle_range

    def _query(self, servo):
        """向单个舵机发读角度命令，收到它的回复就立刻返回（最长等 REPLY_TIMEOUT_S），失败返回 nan。

        实测这条舵机总线一次只能处理一条命令：连发 7 条再统一收，大部分回复会丢，所以必须逐个问答。
        """
        self.ser.reset_input_buffer()
        self.ser.write(f"#{servo:03d}PRAD!".encode("ascii"))
        buf = ""
        deadline = time.perf_counter() + REPLY_TIMEOUT_S
        while time.perf_counter() < deadline:
            buf += self.ser.read_all().decode("ascii", errors="ignore")
            angle = self._parse(buf, servo)
            if not math.isnan(angle):
                return angle
            time.sleep(0.0005)
        return math.nan

    def read_angles(self):
        """返回 7 个舵机的绝对角度(deg)，读取失败的位置为 nan。"""
        return np.array([self._query(i) for i in range(NUM_SERVOS)])

    def on_reset(self):
        pass  # 真机由人把 U-Arm 放回座上

    def on_engage(self):
        pass

    def close(self):
        self.ser.close()


class SimUArm:
    """U-Arm 仿真替身：接合前静止在座上，接合后各关节做平滑正弦运动，夹爪周期开合。"""

    def __init__(self, cal, seed=0):
        self.cal = cal
        self.rng = np.random.default_rng(seed)
        self.seat = (cal.uarm_min + cal.uarm_max) / 2
        self.seat[6] = 30.0  # 夹爪舵机在座上的读数是任意值，映射以确定偏移时的读数为基准
        self.amp = np.array([15.0, 12.0, 10.0, 15.0, 12.0, 15.0])
        self.freq = np.array([0.20, 0.15, 0.25, 0.30, 0.20, 0.35])
        self.t0 = None

    def on_reset(self):
        self.t0 = None  # 模拟人把 U-Arm 放回座上

    def on_engage(self):
        self.t0 = time.perf_counter()

    def read_angles(self):
        a = self.seat.copy()
        if self.t0 is not None:
            t = time.perf_counter() - self.t0
            env = min(1.0, t / 1.0)  # 1 秒内平滑起步，避免接合瞬间跳变
            a[:NUM_JOINTS] += env * self.amp * np.sin(2 * math.pi * self.freq * t)
            half = self.cal.grip_range_deg / 2  # 夹爪在基准读数上增加 0..open_range_deg
            a[6] += env * half * (1 - math.cos(2 * math.pi * 0.25 * t))
        a = a + self.rng.normal(0.0, 0.04, NUM_SERVOS)  # 约 1 个 PWM 台阶的量化噪声
        return np.clip(a, 0.0, UARM_SERVO_RANGE_DEG)  # 真实舵机读数不会超出其 0-270 deg 行程

    def close(self):
        pass


# ══ Piper（从臂）═══════════════════════════════════════════════════
class RealPiper:
    """真机 Piper，连接与使能流程沿用 scripts/Follower_Arm/Piper/connect_init.py。"""

    def __init__(self, cal):
        from piper_control import piper_connect, piper_control, piper_init, piper_interface

        self._control = piper_control
        self._init = piper_init
        self._pi = piper_interface
        self.cal = cal

        ports = piper_connect.find_ports()
        print(f"found ports: {ports}")
        piper_connect.activate(ports)
        active = piper_connect.active_ports()
        if not active:
            raise RuntimeError("No active CAN ports found.")
        print(f"active ports: {active}")
        self.robot = piper_interface.PiperInterface(can_port=active[0])

        if not self._probe(self.robot.is_arm_enabled, "arm"):
            print("resetting arm...")
            piper_init.reset_arm(
                self.robot,
                arm_controller=piper_interface.ArmController.POSITION_VELOCITY,
                move_mode=piper_interface.MoveMode.JOINT,
            )
        if not self._probe(self.robot.is_gripper_enabled, "gripper"):
            print("resetting gripper...")
            piper_init.reset_gripper(self.robot)

        limits = self.robot.joint_limits
        self.lo = np.array(limits["min"])
        self.hi = np.array(limits["max"])
        self.gripper_max = float(self.robot.gripper_angle_max)

    @staticmethod
    def _probe(check_fn, label, sample_count=5):
        time.sleep(0.3)
        samples = [check_fn() for _ in range(sample_count) if not time.sleep(0.05)]
        print(f"  {label} samples={samples}")
        return any(samples)

    def get_state(self):
        gripper, _effort = self.robot.get_gripper_state()
        return np.array(list(self.robot.get_joint_positions()) + [gripper])

    def move_to(self, target, speed):
        """限速阻塞式移动到目标关节角。"""
        with self._control.BuiltinJointPositionController(self.robot, rest_position=None) as ctrl:
            self.robot.set_arm_mode(speed=speed)
            ok = ctrl.move_to_position(list(target), threshold=MOVE_THRESHOLD, timeout=MOVE_TIMEOUT)
        print(f"  moved to {np.round(target, 4).tolist()} (speed {speed}%), reached: {ok}")
        return ok

    def begin_follow(self, speed):
        self.robot.set_arm_mode(
            speed=speed,
            arm_controller=self._pi.ArmController.POSITION_VELOCITY,
            move_mode=self._pi.MoveMode.JOINT,
        )

    def send_action(self, action):
        self.robot.command_joint_positions(list(action[:NUM_JOINTS]))
        self.robot.command_gripper(position=float(action[NUM_JOINTS]))

    def shutdown(self):
        print("moving to safe position...")
        self.move_to(self.cal.safe, self.cal.reset_speed)
        time.sleep(1)
        self.robot.disable_gripper()
        self.robot.disable_arm()
        print("arm and gripper disabled.")

    def close(self):
        pass


class SimPiper:
    """Piper 仿真替身：回零按限速插值，跟随时一阶滞后跟踪 action。

    传入 model_path（MuJoCo 的 scene.xml）时会弹出 MuJoCo 窗口显示手臂。agilex_piper 模型没有
    执行器，不能做动力学仿真，所以这里是运动学可视化：关节角由上面的跟踪模型算出，
    再写进 qpos 并 mj_forward 刷新窗口。
    """

    TAU = 0.08  # 跟踪时间常数 s

    def __init__(self, cal, model_path=None):
        from piper_control import piper_interface

        self.cal = cal
        # 限位与夹爪行程直接取自 piper_control（基础款 PIPER + 默认 V2 夹爪），和 RealPiper 保持一致
        limits = piper_interface.get_joint_limits()
        self.lo, self.hi = np.array(limits["min"]), np.array(limits["max"])
        self.gripper_max = float(piper_interface.get_gripper_angle_max())
        # 故意从偏离零位的姿态启动，让回零阶段真的有一段运动
        self.q = cal.zero + np.array([0.15, 0.0, 0.0, 0.1, -0.1, 0.1])
        self.g = 0.0
        self._last = None
        self.viewer = None
        self._viewer_opened = False
        if model_path is not None:
            self._open_viewer(Path(model_path))

    def _open_viewer(self, model_path):
        try:
            import mujoco
            import mujoco.viewer

            if not model_path.exists():
                raise FileNotFoundError(f"找不到 MuJoCo 模型 {model_path}")
            self._mj = mujoco
            self.model = mujoco.MjModel.from_xml_path(str(model_path))
            self.data = mujoco.MjData(self.model)
            # joint1-6 是手臂，joint7/joint8 是两个夹爪滑块（各为整体行程的一半，方向相反）
            self._arm_adr = [self.model.joint(f"joint{i}").qposadr[0] for i in range(1, 7)]
            self._finger_adr = [self.model.joint(f"joint{i}").qposadr[0] for i in (7, 8)]
            # 模型夹爪单指行程（agilex_piper 为 0.035，整体 70mm）；显示时饱和在这里，不影响录制的数据
            self._finger_max = float(self.model.joint("joint7").range[1])
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer_opened = True
        except Exception as e:  # noqa: BLE001  没有显示器/模型异常时退化为无窗口，不影响录制流程
            print(f"  [sim] 无法打开 MuJoCo 窗口，改为无窗口运行: {e}")
            self.viewer = None
            return
        print(f"  [sim] MuJoCo 窗口已打开: {model_path}")
        self._render()

    def _render(self):
        if self.viewer is None:
            return
        if not self.viewer.is_running():
            print("\n  [sim] MuJoCo 窗口已关闭，继续无窗口运行")
            self.viewer = None
            return
        half = float(np.clip(self.g / 2.0, 0.0, self._finger_max))
        with self.viewer.lock():
            self.data.qpos[self._arm_adr] = self.q
            self.data.qpos[self._finger_adr[0]] = half
            self.data.qpos[self._finger_adr[1]] = -half
            self._mj.mj_forward(self.model, self.data)
        self.viewer.sync()

    def get_state(self):
        return np.append(self.q, self.g)

    def move_to(self, target, speed):
        rate = 2.0 * speed / 100.0  # rad/s
        step_dt = 0.02
        target = np.asarray(target, dtype=float)
        while np.abs(self.q - target).max() > MOVE_THRESHOLD:
            delta = target - self.q
            self.q = self.q + np.clip(delta, -rate * step_dt, rate * step_dt)
            self._render()
            time.sleep(step_dt)
        print(f"  [sim] moved to {np.round(target, 4).tolist()} (speed {speed}%)")
        return True

    def begin_follow(self, speed):
        self._last = time.perf_counter()

    def send_action(self, action):
        now = time.perf_counter()
        alpha = 1 - math.exp(-(now - self._last) / self.TAU)
        self._last = now
        self.q = self.q + alpha * (np.asarray(action[:NUM_JOINTS]) - self.q)
        self.g = self.g + alpha * (action[NUM_JOINTS] - self.g)
        self._render()

    def shutdown(self):
        print("[sim] moving to safe position...")
        self.move_to(self.cal.safe, self.cal.reset_speed)

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        if self._viewer_opened:
            # close() 只是通知渲染线程退出；进程若立刻结束，线程还在拆 GL 上下文会段错误(exit 139)
            time.sleep(0.5)


# ══ 数据流：校验 -> 方向 -> 偏移 -> 裁剪 -> action ══════════════════
def map_action(raw, prev, offset, grip_ref, cal, piper, dt):
    """返回 (action(7), valid, clipped)。读数无效时保持上一帧 action。

    关节：sign*读数 + 偏移，再限位、限速。
    夹爪：J6 相对确定偏移时的读数 grip_ref 增加 0..open_range_deg 对应夹爪 0..gripper_max（开启）；
    增加量变负或超出该范围时保持上一帧夹爪值（不是裁剪到端点）。
    """
    if np.isnan(raw).any() or ((raw < cal.uarm_min) | (raw > cal.uarm_max)).any():
        return prev.copy(), False, False

    q = cal.sign * np.radians(raw[:NUM_JOINTS]) + offset  # 方向 + 本轮偏移
    lo, hi = piper.lo + cal.margin, piper.hi - cal.margin
    clipped_q = np.clip(q, lo, hi)  # 限位
    max_step = cal.max_joint_speed * dt  # 限速
    new_q = prev[:NUM_JOINTS] + np.clip(clipped_q - prev[:NUM_JOINTS], -max_step, max_step)

    delta = raw[6] - grip_ref
    if 0.0 <= delta <= cal.grip_range_deg:
        g_target = delta / cal.grip_range_deg * piper.gripper_max
        g_step = cal.max_gripper_speed * dt
        new_g = prev[6] + np.clip(g_target - prev[6], -g_step, g_step)
    else:
        new_g = prev[6]  # 变负或超出范围：保持

    return np.append(new_q, new_g), True, bool(np.any(q != clipped_q))


class OffsetError(RuntimeError):
    pass


def determine_offset(uarm, piper, cal, fps):
    """U-Arm 静止在座上时多帧平均，使『U-Arm 当前姿态』对应『Piper 当前姿态』。
    返回的 mean[6] 同时是本轮夹爪映射的基准读数。

    偏移本身包含两套坐标系的固定差，数值可以很大，所以不限制偏移大小，
    而是检查『U-Arm 静止』以及（标定里有 seat_deg 时）『确实在座上』。
    """
    dt = 1.0 / fps
    samples = []
    t0 = time.perf_counter()
    for k in range(cal.offset_samples):
        samples.append(uarm.read_angles())
        remaining = t0 + (k + 1) * dt - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
    a = np.array(samples)

    if np.isnan(a).any():
        raise OffsetError(f"{int(np.isnan(a).any(axis=1).sum())}/{len(a)} 帧读取失败")
    out = (a < cal.uarm_min) | (a > cal.uarm_max)
    if out.any():
        bad = [i for i in range(NUM_SERVOS) if out[:, i].any()]
        raise OffsetError(f"舵机 {bad} 读数超出标定范围，U-Arm 是否在座上？")
    std = a.std(axis=0)  # 含夹爪：夹爪读数要作为本轮基准，也需静止
    if std.max() > cal.offset_max_std_deg:
        raise OffsetError(f"U-Arm 不够静止，各关节标准差(deg)={np.round(std, 3).tolist()}")

    mean = a.mean(axis=0)
    if cal.seat_deg is not None:
        dev = np.abs(mean[:NUM_JOINTS] - cal.seat_deg)
        if dev.max() > cal.seat_tolerance_deg:
            raise OffsetError(f"U-Arm 不在座上，与 seat_deg 的偏差(deg)={np.round(dev, 2).tolist()}")
    piper_q = piper.get_state()[:NUM_JOINTS]
    offset = piper_q - cal.sign * np.radians(mean[:NUM_JOINTS])
    return offset, mean, std


# ══ 录制 ═══════════════════════════════════════════════════════════
def enter_pressed():
    """非阻塞检查 stdin 是否有回车。"""
    if select.select([sys.stdin], [], [], 0)[0]:
        sys.stdin.readline()
        return True
    return False


def record(args, cal, uarm, piper, offset, grip_ref):
    """接合并录制一个 episode，返回 (数据 dict, 统计 dict, 是否中断整个会话)。"""
    fps = args.fps
    dt = 1.0 / fps
    n_max = int(args.episode_time * fps)

    uarm.on_engage()
    prev = piper.get_state()  # 接合瞬间 action = 当前姿态，不会跳变
    piper.begin_follow(cal.follow_speed)

    ts, obs_rows, act_rows, raw_rows, valid_rows = [], [], [], [], []
    loop_dts = []
    invalid_run = invalid_total = clipped_total = overruns = 0
    end_reason, interrupted = "time", False
    last_print = 0.0

    t_start = time.perf_counter()
    last_tick = t_start
    try:
        for k in range(n_max):
            obs = piper.get_state()  # 先观测，再动作（与 lerobot 的 record_loop 顺序一致）
            raw = uarm.read_angles()
            action, valid, clipped = map_action(raw, prev, offset, grip_ref, cal, piper, dt)

            if valid:
                invalid_run = 0
            else:
                invalid_run += 1
                invalid_total += 1
            clipped_total += int(clipped)

            piper.send_action(action)
            prev = action

            now = time.perf_counter()
            ts.append(now - t_start)
            obs_rows.append(obs)
            act_rows.append(action)
            raw_rows.append(raw)
            valid_rows.append(valid)
            loop_dts.append(now - last_tick)
            last_tick = now

            if invalid_run > cal.max_invalid:
                end_reason = "uarm_invalid"
                break
            if not args.non_interactive and enter_pressed():
                end_reason = "enter"
                break

            if now - last_print > 0.5:
                last_print = now
                print(f"\r  recording {ts[-1]:5.1f}/{args.episode_time:.0f}s  frame {k + 1}/{n_max}  "
                      f"invalid {invalid_total}  clipped {clipped_total}", end="", flush=True)

            remaining = t_start + (k + 1) * dt - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            else:
                overruns += 1
    except KeyboardInterrupt:
        end_reason, interrupted = "interrupted", True
    print()

    n = len(ts)
    data = {
        "timestamp": np.asarray(ts, dtype=np.float32),
        "frame_index": np.arange(n, dtype=np.int64),
        "observation.state": np.asarray(obs_rows, dtype=np.float32).reshape(n, NUM_SERVOS),
        "action": np.asarray(act_rows, dtype=np.float32).reshape(n, NUM_SERVOS),
        "uarm.raw_deg": np.asarray(raw_rows, dtype=np.float32).reshape(n, NUM_SERVOS),
        "uarm.valid": np.asarray(valid_rows, dtype=bool),
    }
    stats = {
        "end_reason": end_reason,
        "num_frames": n,
        "duration_s": float(ts[-1]) if n else 0.0,
        "invalid_frames": invalid_total,
        "clipped_frames": clipped_total,
        "overrun_frames": overruns,
        "loop_dt_mean_ms": float(np.mean(loop_dts) * 1e3) if n else 0.0,
        "loop_dt_max_ms": float(np.max(loop_dts) * 1e3) if n else 0.0,
    }
    return data, stats, interrupted


def save_episode(out_dir, ep_idx, data, stats, offset, offset_info, args, cal):
    out_dir.mkdir(parents=True, exist_ok=True)
    n = stats["num_frames"]
    data = {**data, "episode_index": np.full(n, ep_idx, dtype=np.int64)}
    npz_path = out_dir / f"episode_{ep_idx:06d}.npz"
    np.savez(npz_path, **data)

    meta = {
        "episode_index": ep_idx,
        "task": args.task,
        "fps": args.fps,
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        "uarm": args.uarm,
        "piper": args.piper,
        "features": {
            "observation.state": {"shape": [NUM_SERVOS], "names": STATE_NAMES, "unit": "rad (joints), m (gripper)"},
            "action": {"shape": [NUM_SERVOS], "names": STATE_NAMES, "unit": "rad (joints), m (gripper)"},
        },
        "offset_rad": offset.tolist(),
        "offset_uarm_seat_deg_mean": offset_info[0].tolist(),
        "gripper_ref_uarm_deg": float(offset_info[0][6]),
        "offset_uarm_seat_deg_std": offset_info[1].tolist(),
        "stats": stats,
        "calibration_file": str(cal.path),
        "calibration": cal.raw,
    }
    (out_dir / f"episode_{ep_idx:06d}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return npz_path


def run_episode(ep_idx, args, cal, uarm, piper, out_dir):
    """跑一个完整 episode 周期，返回是否应停止整个会话。"""
    print("=" * 60)
    print(f"episode {ep_idx}")
    print("=" * 60)

    # 1. 复位：Piper 限速回零，U-Arm 在座上
    print("[1/3] reset: Piper 回零位（限速）...")
    piper.move_to(cal.zero, cal.reset_speed)
    uarm.on_reset()
    if not args.non_interactive:
        input("      请把 U-Arm 放回座上并保持静止，按 Enter 继续 ")

    # 2. 确定偏移：多帧平均 + 检查，失败可重试
    while True:
        print("[2/3] 确定偏移（多帧平均 + 检查）...")
        try:
            offset, mean, std = determine_offset(uarm, piper, cal, args.fps)
            break
        except OffsetError as e:
            print(f"      偏移检查失败: {e}")
            if args.non_interactive or input("      Enter 重试，输入 q 结束: ").strip().lower() == "q":
                return True
    print(f"      offset(rad) = {np.round(offset, 4).tolist()}")

    # 3. 接合并录制
    print(f"[3/3] 接合并录制（{args.episode_time:.0f}s，{args.fps}fps；"
          f"{'按 Enter 提前结束，' if not args.non_interactive else ''}Ctrl+C 中断）")
    data, stats, interrupted = record(args, cal, uarm, piper, offset, float(mean[6]))

    path = save_episode(out_dir, ep_idx, data, stats, offset, (mean, std), args, cal)
    print(f"      saved {stats['num_frames']} frames ({stats['end_reason']}) -> {path}")
    print(f"      invalid {stats['invalid_frames']}, clipped {stats['clipped_frames']}, "
          f"overrun {stats['overrun_frames']}, loop dt mean/max "
          f"{stats['loop_dt_mean_ms']:.1f}/{stats['loop_dt_max_ms']:.1f} ms")
    return interrupted or stats["end_reason"] == "uarm_invalid"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calibration", default=str(HERE / "calibration.json"))
    p.add_argument("--uarm", choices=["real", "sim"], default="real")
    p.add_argument("--piper", choices=["real", "sim"], default="real")
    p.add_argument("--sim-model", default=str(HERE.parents[2] / "agilex_piper" / "scene.xml"),
                   help="--piper sim 时用 MuJoCo 窗口显示的模型")
    p.add_argument("--no-viewer", action="store_true", help="--piper sim 时不弹 MuJoCo 窗口")
    p.add_argument("--uarm-port", default=None, help="覆盖标定文件里的串口")
    p.add_argument("--fps", type=int, default=20,
                   help="录制帧率。真 U-Arm 逐个舵机问答，7 个约 45ms，上限约 22Hz，所以默认 20")
    p.add_argument("--episode-time", type=float, default=20.0, help="每个 episode 最长录制秒数")
    p.add_argument("--num-episodes", type=int, default=1)
    p.add_argument("--task", default="teleop test", help="写入元数据的任务描述")
    p.add_argument("--out", default="recordings", help="输出根目录，实际写到 <out>/<时间戳>/")
    p.add_argument("--no-shutdown", action="store_true", help="结束时不回安全位、不失能")
    p.add_argument("--allow-uncalibrated", action="store_true", help="标定文件 calibrated=false 时仍允许驱动真机")
    p.add_argument("--non-interactive", action="store_true", help="不等回车、不监听按键（用于离线自测）")
    return p.parse_args()


def main():
    args = parse_args()
    cal = Calibration(args.calibration)

    if args.piper == "real" and not cal.calibrated and not args.allow_uncalibrated:
        sys.exit(f"{cal.path} 的 calibrated=false，是占位模板。请先标定并改为 true；"
                 "仅想测流程可用 --piper sim（dry-run），或明知风险加 --allow-uncalibrated。")
    if not cal.calibrated:
        print("WARNING: 标定文件 calibrated=false，驱动真机前请确认标定后改为 true。")

    out_dir = Path(args.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    uarm = SimUArm(cal) if args.uarm == "sim" else UArm(args.uarm_port or cal.port, cal.baudrate)
    piper = None
    try:
        if args.piper == "sim":
            piper = SimPiper(cal, None if args.no_viewer else args.sim_model)
        else:
            piper = RealPiper(cal)
        for ep_idx in range(args.num_episodes):
            if run_episode(ep_idx, args, cal, uarm, piper, out_dir):
                break
    except KeyboardInterrupt:
        print("\nCtrl+C received")
    finally:
        if piper is not None and not args.no_shutdown:
            try:
                piper.shutdown()
            except Exception as e:  # noqa: BLE001  收尾阶段尽量不吞掉原始异常
                print(f"shutdown failed: {e}")
        if piper is not None:
            piper.close()
        uarm.close()
    print(f"done. recordings: {out_dir}")


if __name__ == "__main__":
    main()
