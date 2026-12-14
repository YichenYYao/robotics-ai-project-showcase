# TurtleBot3 SLAM 建图技术笔记

## 项目解决的问题
机器人在未知室内环境中移动时，用激光雷达观测和里程计估计同步构建二维占据栅格地图。本项目在 Gazebo 中完成并导出实际 ROS 消息，不是实机采集。

## 核心算法
`slam_toolbox` 使用异步 scan matching。它以 odom/TF 作为相邻扫描初值，通过 Ceres 优化扫描间配准，再更新 `map→odom` 并把激光观测累计到占据栅格。地图分辨率为 0.05 m/cell，lidar 最大量程为 3.5 m。

## 输入输出与代码
`src/run_slam.sh` 启动 Gazebo、TurtleBot3、ROS-Gazebo bridge、SLAM 与地图保存器；`src/slam_capture.py` 发布 `/cmd_vel` 并收集 `/odom`、`/scan`、`/tf`、`/map`。输出包括 50 Hz 左右的仿真 odometry CSV、完整 LaserScan JSON、TF 样本、地图 NPZ 快照、PNG/JSON 占据栅格及 PGM/YAML 地图。

## 关键参数
`resolution` 控制网格尺寸和细节；`max_laser_range` 与传感器量程匹配；`minimum_travel_distance` 和 `minimum_travel_heading` 限制何时处理新扫描；`scan_buffer_size`、`scan_buffer_maximum_scan_distance` 影响局部匹配缓存；`use_sim_time` 保证节点统一使用仿真时钟。domain 49 与 CLI `--no-daemon` 减少 ROS graph 发现被旧 daemon 状态污染的机会。

## 为什么采用此方案
本机已安装 ROS Jazzy、Gazebo、TurtleBot3 和 slam_toolbox，可以在已有环境完整运行。工作站缺相关 ROS 组件且需要管理员安装，因此不值得为了该 CPU 仿真请求 sudo。算法和传感器数据均来自原生 ROS/Gazebo 链路。

## 实验结果说明
最终 run-11 的具体扫描、里程计点数、地图尺寸、栅格占用计数、路径长度及地图保存状态在 `runs/run-11/results/metrics.json`。截图和视频只由该 run 的地图、命令和里程计数据生成。单次地图展示环境覆盖情况，但没有 ground-truth 地图，因此不能计算绝对定位误差或地图精度。

## 扩展方式
可加入 Nav2 goal 与路径规划，保存 global/local path 和 costmap；加入 ground-truth TF 评估漂移；改变分辨率、最大范围或回环检测参数做新 run 对比；实机部署需验证 lidar/odom 外参、TF 时间戳和传感器 QoS。

## 面试问答
1. **SLAM 如何解决定位和建图互相依赖？** 同时估计轨迹与环境地图，利用连续观测约束纠正漂移。
2. **激光 scan matching 的作用是什么？** 将相邻扫描中的几何结构对齐，估计机器人相对运动并优化地图。
3. **`map` 与 `odom` 有何区别？** `odom` 短期连续但会漂移；`map` 由 SLAM 修正，`map→odom` 连接两者。
4. **为什么使用 `use_sim_time`？** 让 Gazebo、SLAM、TF 和数据记录共享 `/clock` 时间基准。
5. **栅格分辨率怎么选？** 小像素更精细但内存/计算更高；需结合传感器量程和任务空间尺度。
6. **5 cm/cell 是实测误差吗？** 不是，这是输出网格分辨率，不是定位精度。
7. **为什么保存 PGM 与 YAML？** PGM 保存占据像素，YAML 保存分辨率、原点及图像格式，便于 ROS map_server 加载。
8. **本实验能证明导航成功吗？** 不能；只验证 SLAM 建图和地图保存，没有执行目标点导航。
9. **`/scan` 无消息如何排查？** 分别检查 Gazebo Transport 话题、bridge 节点和 ROS 侧消息；用合适 QoS 和独立 ROS domain。
