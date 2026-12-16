# test-teleop-uarm-piper

测试 [U-arm](https://github.com/MINT-SJTU/LeRobot-Anything-U-Arm) 自制开源低成本主臂摇操 Piper 机械臂从臂能力。为迁移 Lerobot 做准备。

新机器一次性 CAN 口激活（需要 udev rule，参考 [piper-control](https://github.com/Reimagine-Robotics/piper_control) 文档）：

```bash
sudo ./scripts/Follower_Arm/Piper/piper-generate-udev-rule -i can0 -b 1000000
```
