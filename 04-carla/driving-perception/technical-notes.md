# 技术笔记：CARLA 相机感知与多目标跟踪

## 项目解决什么问题

把仿真车辆的 RGB 相机图像转成带类别、置信度、边界框和跨帧跟踪 ID 的结构化结果。本项目用 CARLA 生成输入，再用现成的 YOLO11n + ByteTrack 回放处理，演示传感器采集、推理、追踪和评估数据导出。

## 核心算法和数据流

- `src/capture_carla.py`：CARLA 0.9.15 同步仿真，20 Hz RGB 相机，生成原始 H.264、ego 位姿和交通车辆观测。
- `src/run_perception.py`：Ultralytics `YOLO.track()` 对每帧检测，ByteTrack 根据框位置和运动线索进行关联。
- 输入 RGB 图片为 1280×720；YOLO 使用 640 图像尺寸。输出是像素坐标 `x1,y1,x2,y2`、类别、置信度和 clip-local tracker ID。
- 轨迹 CSV 的世界坐标单位是米；CARLA yaw 是角度制。视频时间由帧编号/20 Hz 获得。

## 参数和实验结果

run-01 用 Town10HD_Opt、12 秒、240 帧、10 个 Traffic Manager 交通车辆，最终记录 2,400 行交通 actor 观测。YOLO11n 使用 0.18 置信度阈值、640 输入尺寸和 ByteTrack，在 RTX 3090 上处理 240 帧用了 5.093 秒，即 47.12 帧/秒。检测输出有 225 条框记录、19 个 tracker ID。类别计数来自模型预测，不能当作真实目标数量；没有 ground-truth，因此没有准确率指标。

采集、视频写入、CSV 和指标保存均完成，但 Python 进程在 CARLA actor 清理时发生 native abort。日志已保留，且未重跑采集。源码随后改成通过 CARLA server-side batch 请求清理 actor；该修复版本还没有经过新的仿真验证。

## 重要代码和参数

- `src/capture_carla.py` 的 `--seconds`、`--fps`、`--traffic` 控制时长、相机采样和车辆数量；RPC 端口独立设置为 2288。
- `src/run_perception.py` 的 `--device 0` 对应 `CUDA_VISIBLE_DEVICES=1` 映射后的 RTX 3090。`imgsz=640`、`conf=0.18` 控制推理输入和阈值。
- ByteTrack 是检测框后处理的关联器，不会训练检测模型。
- `runs/carla-perception-01/yolo/detections.csv` 每行是一帧的一次预测；`per-frame.json` 有逐帧计数。

## 如何扩展

可以新增夜晚、雨天、不同 FOV/分辨率和拥堵密度的独立 CARLA run；用 CARLA bounding-box ground truth 对齐 YOLO 输出并计算 precision、recall、mAP 和 IDF1；比较 ByteTrack 与 BoT-SORT。每次变更使用新的 run 文件夹，保存模型 revision、配置、原始视频和日志。

## 面试问题与简答

1. **检测和跟踪有什么区别？** 检测只给单帧的框和类别；跟踪把跨帧检测关联成有时序的轨迹 ID。
2. **为什么需要同步仿真？** 固定步长让传感器帧与世界状态有稳定对应，便于复现实验和关联轨迹。
3. **ByteTrack 如何补充检测器？** 它使用高、低置信检测与运动/重叠线索做数据关联，减少短暂漏检导致的轨迹断裂。
4. **47.12 FPS 代表模型准确率吗？** 不是；它是本次解码、推理、绘制和编码 pipeline 的处理速度，不能代替 precision/recall。
5. **为什么不报告 mAP？** 没有匹配的 ground-truth 标注框；模型自己的预测不能用来证明自己的准确率。
6. **19 个 tracker ID 表示仿真里有 19 辆车吗？** 不是；ID 是跟踪器在视频里的标识，受检测质量和遮挡影响，也不是 CARLA actor ID。
7. **为何选择小型 YOLO11n？** 它让 RTX 3090 可快速完成演示推理；与更大模型相比，精度、速度和资源需要另做同条件测量。
8. **怎样降低重复框或错分类？** 调整阈值和 NMS 参数，按域收集标注数据微调，然后用独立场景测试并报告置信区间。
