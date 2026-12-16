import time

from piper_control import piper_connect, piper_interface


def main():
    ports = piper_connect.find_ports()
    print(f"Piper ports: {ports}")
    piper_connect.activate(ports)
    ports = piper_connect.active_ports()
    if not ports:
        raise ValueError(
            "No ports found. Make sure the Piper is connected and turned on."
        )

    robot = piper_interface.PiperInterface(can_port=ports[0])

    time.sleep(1)

    input("WARNING: the robot will be disabled. Press Enter to continue...")
    robot.disable_arm()
    robot.disable_gripper()


if __name__ == "__main__":
    main()
