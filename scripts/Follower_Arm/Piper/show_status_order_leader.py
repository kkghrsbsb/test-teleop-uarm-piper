"""
show_status_order.py 的主臂版本：原地刷新显示主臂（示教输入臂）的关节角和夹爪位置。

主臂模式（set_leader_mode）下，Piper 不再发 0x2Ax 反馈帧，而是把自己的角度作为控制帧
（关节 0x155-0x157，夹爪 0x159）发出，所以 get_joint_positions() 读不到。这里改为：
  - 关节：pyAgxArm 的 agx_robot.get_leader_joint_angles()（rad）
  - 夹爪：piper_control 底层 piper_sdk 的 GetArmGripperCtrl()（0.001mm -> m）

和 connect_init.py 一样同时创建 piper_control 与 pyAgxArm 两个实例。本脚本只读取，
不切换模式，请先用 connect_init.py（输入 g）把臂切到主臂模式。
"""

import time

from piper_control import piper_connect, piper_interface
from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config

# 复用 show_status_order.py 的格式化，保证两个脚本输出一致
from show_status_order import BLOCK_LINES, DISPLAY_HZ, LOOP_HZ, NUM_JOINTS, render

GRIPPER_UNIT_TO_M = 1e-6  # GetArmGripperCtrl 的 grippers_angle 单位是 0.001 mm


def read_leader(agx_robot, robot):
    """返回 (关节 rad 列表, 夹爪 m, 状态文本)。"""
    ja = agx_robot.get_leader_joint_angles()
    gripper = robot.piper.GetArmGripperCtrl().gripper_ctrl.grippers_angle * GRIPPER_UNIT_TO_M
    if ja is None:
        return [0.0] * NUM_JOINTS, gripper, "no leader frames (0x155-0x157): arm not in leader mode?"
    return list(ja.msg), gripper, f"leader joint frames: {ja.hz:.0f} Hz"


def main():
    # 1. 发现并激活 CAN
    ports = piper_connect.find_ports()
    print(f"found ports: {ports}")
    piper_connect.activate(ports)
    active = piper_connect.active_ports()
    if not active:
        raise RuntimeError("No active CAN ports found.")
    print(f"active ports: {active}")

    # 2. piper_control 实例（夹爪控制帧、状态打印）
    robot = piper_interface.PiperInterface(can_port=active[0])
    robot.set_installation_pos(piper_interface.ArmInstallationPos.UPRIGHT)
    print(f"PiperInterface created on {active[0]}")

    # 3. pyAgxArm 实例（主臂关节角）
    cfg = create_agx_arm_config(
        robot=ArmModel.PIPER, firmeware_version=PiperFW.V189, channel=active[0]
    )
    agx_robot = AgxArmFactory.create_arm(cfg)
    agx_robot.connect()
    print(f"机械臂连接状态: {agx_robot.is_connected()}")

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
            if frame_count % display_every == 0:
                joints, gripper, status = read_leader(agx_robot, robot)
                lines = render(joints, gripper)
                lines[-1] = status  # 最后一行（原为空行）显示数据来源状态
                assert len(lines) == BLOCK_LINES
                # 第一帧之后，光标上移回到表格起点，逐行清除并覆盖，原地刷新
                if not first:
                    print(f"\033[{BLOCK_LINES}A", end="")
                first = False
                for line in lines:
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
