"""
show_status.py 的表格版：原地刷新显示 Piper 关节角（rad / deg）和夹爪位置，不输出时间戳。
"""

import math
import time

from piper_control import piper_connect, piper_interface

NUM_JOINTS = 6
COL_WIDTH = 10  # 每列宽度，保证表头与数值对齐
HEADERS = [f"J{i}" for i in range(NUM_JOINTS)] + ["gripper"]
LOOP_HZ = 200.0  # 采样频率
DISPLAY_HZ = 20.0  # 刷新显示的频率（太高终端会闪烁）
BLOCK_LINES = 9  # 一帧显示占用的行数，需与 render() 保持一致


def format_row(values):
    """固定宽度右对齐，保留 4 位小数。"""
    return "".join(f"{v:>{COL_WIDTH}.4f}" for v in values)


def format_header():
    return "".join(f"{h:>{COL_WIDTH}}" for h in HEADERS)


def render(joints, gripper):
    """生成一帧要显示的文本（共 BLOCK_LINES 行）。

    夹爪位置不是角度，rad / deg 两张表里显示同一个原始值。
    """
    rad = list(joints) + [gripper]
    deg = [math.degrees(q) for q in joints] + [gripper]
    sep = "-" * (COL_WIDTH * len(HEADERS))
    lines = [
        "Joint angles (rad):",
        format_header(),
        sep,
        format_row(rad),
        "Joint angles (deg):",
        format_header(),
        sep,
        format_row(deg),
        "",
    ]
    assert len(lines) == BLOCK_LINES
    return lines


def main():
    ports = piper_connect.find_ports()
    print(f"found ports: {ports}")
    piper_connect.activate(ports)
    active = piper_connect.active_ports()
    if not active:
        raise RuntimeError("No active CAN ports found.")
    print(f"active ports: {active}")

    robot = piper_interface.PiperInterface(can_port=active[0])
    robot.set_installation_pos(piper_interface.ArmInstallationPos.UPRIGHT)

    # wait for the robot to settle
    time.sleep(0.3)

    robot.show_status()
    time.sleep(2.0)
    print()

    start_time = time.perf_counter()
    frame_count = 0
    dt = 1.0 / LOOP_HZ
    display_every = max(1, round(LOOP_HZ / DISPLAY_HZ))
    first = True

    try:
        while True:
            joints = robot.get_joint_positions()
            gripper_pos, _gripper_effort = robot.get_gripper_state()

            if frame_count % display_every == 0:
                # 第一帧之后，光标上移回到表格起点，逐行清除并覆盖，原地刷新
                if not first:
                    print(f"\033[{BLOCK_LINES}A", end="")
                first = False
                for line in render(joints, gripper_pos):
                    print(f"\033[K{line}")

            frame_count += 1
            target_time = start_time + frame_count * dt
            remaining = target_time - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        print("Stopped")


if __name__ == "__main__":
    main()
