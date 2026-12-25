# VIRA ROS2 Humble C++ 组件化感知–控制中间件

将 `rk3588_edge_inspection_agent` 的视觉检测、确定性 PPE 合规规则与运动控制封装为标准 **ROS2 Humble (`rclcpp_components`)** C++17 组件节点，并通过 **WSL Ubuntu 22.04 ROS2 Humble** 实测验证：

1. **进程内零拷贝（Intra-Process Communication）**：同一 `component_container_mt` 进程内通过 `std::unique_ptr<sensor_msgs::msg::Image>` 传递 1080p 图像帧，验证 `PUB_PTR == SUB_PTR`（零序列化、零拷贝）。
2. **QoS 背压策略对照**：在慢速推理过载（60 FPS 输入 / 35 ms 推理）下，对比 `Reliable + KeepLast(16)` 与 `BestEffort + KeepLast(1)` 的帧龄尾延迟。
3. **真实 YOLOv11n PPE6 闭环与 TF2 坐标树**：加载 `best_full.onnx`（ONNX Runtime C++）在 50 张真实 PPE6 `val` 图上跑通 `ImageSourceNode → YoloDetectorNode → ComplianceControlNode` 与静态 `TF2 (base_link → camera_link)` 校验，输出 `/vira/cmd_vel`（合规巡航 / 违规急停 + 比例偏航视觉伺服）。

> 注：本目录实测数据为 **WSL Ubuntu 22.04 ROS2 Humble (x86_64)** 结果，与仓库根目录中的 **RK3588 板端真机基准** 严格分表记录。RK3588 端可通过 `InferenceBackend` 接口挂载 `librknnrt` + DMA-BUF/RGA 零拷贝实现（见 `benchmarks/rk3588_unified_bench/unified_bench.cc`）。

## 节点拓扑

```text
ImageSourceNode ── /vira/image_raw (UniquePtr, 1080p RGB8) ──► YoloDetectorNode (ONNX / Stub)
      │                                                               │
      └── /tf_static (base_link → camera_link)                        ▼ /vira/detections
                                                              ComplianceControlNode (PPE 规则 + TF2 校验)
                                                                 ├──► /vira/cmd_vel (geometry_msgs/Twist)
                                                                 └──► /vira/inspection_cmd (InspectionCommand)
```

## 目录结构

```text
ros2/
├── src/
│   ├── vira_msgs/             自定义消息：Detection2D, DetectionArray, InspectionCommand
│   └── vira_perception_cpp/   C++17 组件化节点、ONNX Runtime 后端、GTest 与 launch 文件
├── results/
│   └── wsl_humble_bench.txt   WSL ROS2 Humble 实测原始输出
└── README.md
```

## 编译与运行

```bash
source /opt/ros/humble/setup.bash
mkdir -p ~/vira_ros2_ws/src
cp -r ros2/src/* ~/vira_ros2_ws/src/
cd ~/vira_ros2_ws

# 默认模式（仅 Stub 后端，无需 ONNX Runtime）
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release

# 启用 ONNX Runtime C++ 后端
colcon build --symlink-install --cmake-args \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_ONNXRUNTIME=ON \
  -DONNXRUNTIME_INCLUDE_DIR=/path/to/onnxruntime/include/core/session \
  -DONNXRUNTIME_LIB=/path/to/libonnxruntime.so

source install/setup.bash

# 单元测试
colcon test --packages-select vira_perception_cpp
colcon test-result --verbose

# 标准 ComposableNodeContainer 启动
ros2 launch vira_perception_cpp vira_composable.launch.py
```

## 基准复现命令

```bash
RUNNER=install/vira_perception_cpp/lib/vira_perception_cpp/vira_pipeline_runner

# 1) 进程内零拷贝 (1080p, 30 FPS)
"$RUNNER" --role all --intra 1 --qos latest --backend stub --sim-infer-ms 0 \
  --resize-w 1920 --resize-h 1080 --fps 30 --frames 120 --dur 10

# 2) 跨进程 FastDDS 对照（两个终端分别启动）
"$RUNNER" --role consumer --intra 0 --qos latest --backend stub --sim-infer-ms 0 --dur 8
"$RUNNER" --role source --intra 0 --qos latest --resize-w 1920 --resize-h 1080 --fps 30 --frames 120 --dur 8

# 3) 真实 YOLOv11n PPE6 ONNX 闭环
"$RUNNER" --role all --intra 1 --qos latest --backend onnx \
  --model /path/to/best_full.onnx --img-dir /path/to/datasets_ppe6/images/val \
  --fps 15 --frames 50 --dur 30
```
