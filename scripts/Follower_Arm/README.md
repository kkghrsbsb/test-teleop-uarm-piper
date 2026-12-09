# Follower_Arm

包含一些机械臂摇操测试脚本。

对于 `Piper/connect_init.py`，中间使能过程中实时切换主从臂其实是为了手动拖动调试，利用在主臂模式下能零力拖动 `restore_leader_drag_mode()` 。这部分逻辑修改危险，请避免意外失能。主臂模式夹爪失效，因为固件里默认会是末端已从夹爪改装了示教器。

由于 leader / follower 模式下的状态获取不同，可以切换运行 `Piper/show_status_order.py` 和 `Piper/show_status_order_leader.py` 的终端查看 Piper 机械臂状态。
