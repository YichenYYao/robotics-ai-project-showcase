# MoveIt2 Panda 笛卡尔运动规划笔记

## 项目解决什么问题
给 Panda 机械臂末端指定位置和姿态，让 MoveIt2 在关节空间搜索可行轨迹，再由演示环境 mock controller 执行。验证的是规划和 ROS 控制器软件链路，不是真机操作。

## 核心算法
本项目请求 `MoveGroup` action。MoveIt 使用 OMPL 的 `geometric::RRTConnect` 双向扩展关节空间搜索树，再由轨迹处理器做时间参数化，最后将轨迹发送给 FollowJointTrajectory 控制器。末端位置用半径 15 mm 的球约束，姿态轴向容差为 0.08 rad。

## 代码、输入输出
`src/send_pose_goal.py` 创建 action goal，输入 xyz 与输出目录；结果在 `runs/mock-panda-01/results/`，包括 `result.json`、关节轨迹 CSV 和由 URDF 正运动学计算的末端轨迹。`src/render_trajectory.py` 从实际返回的关节值重建 Panda 连杆骨架，生成 PNG、WebP、图表和 MP4。

## 关键参数及方案
`group_name=panda_arm` 和 `link_name=panda_link8` 指定规划组与末端；球体半径定义可接受位置误差；姿态容差帮助规划器找到可行解；规划时限/次数控制搜索预算；0.2 的速度和加速度缩放用于慢速 mock 执行。使用官方配置来复用 Panda 模型、规划器和控制器。

## 实验结果说明
MoveGroup 返回成功；轨迹包含 53 点、时间跨度 5.136 s，控制器日志报告 Goal reached 和 SUCCEEDED。使用安装的 Panda URDF 对最终关节值做独立 FK，末端距目标 13.46 mm，在 15 mm 球约束内。action wall time 5.284 s。未测试真机误差、动态障碍或多目标鲁棒性。

## 如何扩展
可以添加多个目标比较规划器和规划预算；把碰撞几何加入 PlanningScene；订阅真实 JointState 对比参考轨迹。真机使用需要硬件驱动、标定、速度/力矩限制和完整安全验证。

## 面试问答
1. **MoveIt 的 move_group 做什么？** 接收规划请求，结合机器人模型、规划场景、规划插件和控制器接口执行规划任务。
2. **RRTConnect 如何工作？** 从起点和终点分别扩展搜索树，尝试快速连通；找到路径后仍需检查质量与平滑度。
3. **为什么采用笛卡尔约束区域？** 明确末端容差体积，同时允许规划器选择可行的关节解。
4. **规划成功是否代表真机执行成功？** 不代表；本例是 mock controller，没测真机跟踪、延迟和安全状态。
5. **几何路径与时间参数化轨迹有什么区别？** 前者只定义配置空间路径，后者增加时间、速度和加速度约束。
6. **如何核实最终末端误差？** 用同一 Panda URDF 将最后的关节值做 FK，再与目标 pose 比较。
7. **为什么不是精确到目标点？** 数值 IK 和规划使用容差；本例公开了 15 mm 球形位置容差。
8. **如何加入障碍物？** 将几何对象添加到 PlanningScene，并确认 move_group 的场景监视器接收后重新规划。
