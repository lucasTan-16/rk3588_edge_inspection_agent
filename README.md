# VIRA — RK3588 端侧多模态巡检 Agent

**Vision → Inference → Reasoning → Action**

一个在 **RK3588 / RK3588S（4 GB）** 上完整跑通「**感知 → 量化推理 → 合规判定 → 语言决策 → 硬件动作**」本地闭环的端侧多模态 Agent。视觉检测运行在 NPU 上，合规判定由确定性规则层完成，小语言模型（`Qwen2.5-0.5B`）经 `function calling` 做工具编排与自然语言回复，最终驱动 GPIO / MAVLink 完成动作；**全程无云端依赖**。

本仓库同时包含完整的 **C++17 异构基准套件**（[`benchmarks/rk3588_unified_bench/`](benchmarks/rk3588_unified_bench/)），记录了真机零拷贝、DMA-BUF Cache 一致性排查、RGA 16 字节 Stride 兜底、INT8 懒反量化、三核异步流水线、双模型共存治理、6 小时烤机以及 FP16/INT8 同口径精度对齐的全部可复现证据。

---

## 1. 系统架构与硬件职责分工

```text
USB 摄像头 / 视频 / 图片 / 合成源
      │ capturekit 采集抽象层（V4L2 + 最新帧优先调度）
      ▼
[Pre]  DMA-BUF + RGA 2D 硬件（imfill / improcess, 16-px w_stride 对齐）
      │ rknn_set_io_mem 零拷贝直绑 NPU 输入
      ▼
[V]    YOLOv11n INT8 (RKNN NPU Core 0/1/2) ── 6 类实体检测（Person + 5 类 PPE）
      │ rknn_set_io_mem NCHW INT8 输出
      ▼
[Post] A76 大核 C++ 原地 INT8 懒反量化 + DFL 解码 + NMS
      ▼
[C]    确定性 PPE 合规规则层（Python）── 人-装备空间归属（一致率 87.5%, Kappa 0.706）
      ▼
[R]    Qwen2.5-0.5B (RKLLM W8A8) ── 手写 asyncio Agent Loop + function calling
      │        run_detection / query_state / control_device
      ▼
[A]    GPIO 继电器/LED & MAVLink 协议 ── 报警/停机/状态回传
```

| 阶段 | 执行硬件 | 关键技术 | 放置原因 |
|---|---|---|---|
| 图像 letterbox / 填充 / 格式转换 | **RGA 2D 硬件** | `wrapbuffer_fd_t`、`imfill`、`improcess` | 避免 A76 逐像素缩放与内存搬运，CPU 占用降 78.1% |
| 视觉主干与检测头推理 | **NPU（CORE_0/1/2）** | RKNN INT8 PTQ、`rknn_set_io_mem` | 算力密集型张量计算，单核提速 2.46× |
| 后处理阈值过滤与 DFL 解码 | **A76 大核（CPU 4–7）** | C++17 INT8 懒反量化、候选框按需反量化 | 跳过驱动层全量转浮点，后处理提速 28.4× |
| 合规判定与规则审计 | **CPU（确定性 Python）** | IoU / 空间归属规则 | 消除 0.5B 模型对坐标与数字的幻觉误判 |
| 决策编排与自然语言交互 | **NPU + CPU（RKLLM）** | `Qwen2.5-0.5B W8A8`、手写 `asyncio` Agent Loop | 工具返回确定性 `summary`，模型只转述与编排 |

> **关键工程坑位修复（DMA-BUF Cache Coherency）**：早期 `p3_rga --mode rga` 先在 CPU 侧对可缓存 DMA-BUF 执行 `memset(dst, 114)` 填充底色，随后直接启动 RGA DMA 写入且未做 cache sync，导致 `rknn_inputs_set` 读取脏缓存行、检测输出暴跌 95%（`DET_SUM: 2700 → 133`）。在 `unified_bench.cc` 中改为全程使用 RGA 硬件 `imfill` + `improcess` 经 `wrapbuffer_fd_t` 直写 `input_mems[0]->fd` 并绑定 `rknn_set_io_mem`，与 FP32 参考路径误差降至 `0.0000 px`。

---

## 2. RK3588 真机实测数据

> **口径声明**：以下各表严格标注测试环境（锁频 vs 默认调度、`val` vs `test`、独立微基准 vs 端到端流），不同口径数字不做混合对比。

### 2.1 C++ 零拷贝 + RGA 硬件预处理 + INT8 懒反量化

测试条件：143 张真实 PPE6 `val` 统一 1080p 输入流，200 帧测量（20 帧预热），`NPU_CORE_0`，`taskset -c 4-7` 绑 A76 大核，`Swap used = 0 MB`，`pidstat -u 1` 采样。

- **Path A**：OpenCV CPU letterbox + `rknn_inputs_set` + `want_float=1` 全量转浮点 DFL 解码
- **Path B**：DMA-BUF + RGA `wrapbuffer_fd_t`（`imfill` + `improcess`）+ `rknn_set_io_mem` + C++ INT8 懒反量化

| 指标 | Path A（CPU 基线） | Path B（零拷贝 + 懒反量化） | 变化 |
|---|---|---|---|
| 预处理 `pre` | 11.408 ms | **3.313 ms** | **↓71.0%**（3.44×） |
| 输入拷贝 `set` | 0.385 ms | **0.000 ms** | 消除拷贝 |
| 输出同步 `get / mem_sync` | 2.471 ms | **0.084 ms** | **↓96.6%** |
| 后处理 `post` | 16.518 ms | **0.582 ms** | **↓96.5%**（**28.4×**） |
| 端到端均值 `e2e` | 59.051 ms | **34.283 ms** | **↓41.9%** |
| 端到端 P99 | 65.954 ms | **41.252 ms** | **↓37.5%** |
| 单核流吞吐 FPS | 16.93 FPS | **29.17 FPS** | **+72.3%** |
| 稳态 `%usr`（`pidstat`） | 53.6% | **7.1%** | **↓86.7%** |
| 稳态总 `%CPU`（`pidstat`） | 55.3% | **12.1%** | **↓78.1%** |

**数值等价性与微基准校验**：

- **单图 640×640 等价性（`--mode verify`）**：Path A、Path B 与 Python `board/e2e_infer.py` 输出全部 8 个检测框完全一致，**`max_score_diff = 0.000000`**，**`max_box_diff = 0.0000 px`**（已确认 `rknn_init(..., flag=0)` 自动失效输出 cache）。
- **孤立后处理 A/B（200 轮，同份 NPU 输出）**：`get(want_float=1) = 0.572 ms`，`post_full_float = 6.246 ms`（P50 `6.210` / P99 `6.782`）→ `post_int8_lazy = 0.170 ms`（P50 `0.169` / P99 `0.181`），**纯后处理提速 36.80×**，**`get+post` 提速 40.17×**。
- **143 帧 1080p 检测框一致率（同类 `IoU≥0.75`）**：`93.37% / 94.29%`，`mean_IoU = 0.9473`，`0/143` RGA 报错，`VmRSS` 零增长，`open_fds` 干净回收（`160 → 161 → 5`）。

### 2.2 多分辨率原图 RGA 16 字节 Stride 对齐兜底

测试条件：143 张真实 PPE6 `val` 原始尺寸（`W=[612, 1024]`，`H=[401, 1024]`，总计 `189.81 MiB` RGB），其中 **`14/143 (9.8%)`** 宽度不满足 16 字节对齐（如 `683, 685, 792, 638, 1023`）。

| 方案 | 报错次数（/286 帧） | `pre` mean | `pre` P95 | `pre` P99 | `pre` max |
|---|---|---|---|---|---|
| `RGA_NAIVE`（无 Stride 对齐） | 28/286（9.8%） | — | 10.712 ms | 15.729 ms | 21.346 ms |
| **`RGA_STRIDE_PAD`**（16-px `w_stride`, 2-px `h_stride`） | **0/286（0.0%）** | **1.401 ms** | **2.002 ms（↓81.3%）** | **2.335 ms（↓85.2%）** | **2.457 ms（↓88.5%）** |

- 错误信息：`rgb888 width stride should be 16 aligned`；加入 Stride 对齐后全部消除。
- 全链路对照（`CPU_MULTI` vs `RGA_STRIDE_PAD + ZC + LAZY`）：`e2e` **`63.147 → 31.533 ms`（↓50.1%）**，`post` **`16.835 → 0.600 ms`（28.1×）**。
- 143 帧框一致率（`1,086` vs `1,085` 框，单帧 1–47 目标）：`A→B` **`99.45%`（1080/1086）**，`B→A` **`99.54%`（1080/1085）**，**`mean_IoU = 0.9940`**。

### 2.3 多核并发扩展与 C++ 三核异步流水线

**锁定频率 T4 多实例对照**（`DDR 2112 MHz / NPU 1 GHz / CPU performance`，`n=3` 取中位，跑完恢复 `ondemand`，全程 SOC `42–47°C`）：

| 场景 | 实测结果 | 说明 |
|---|---|---|
| 单核 `CORE_0` 纯推理 / 端到端串行 | `21.0 ms`（47.5 FPS）/ `30.4 ms` | 三轮极差 0.04%；三核 AUTO 单图 `20.5 ms`（ConvSwish 限单核） |
| 流水线 + `taskset` 绑 A76 | `28.7 FPS`，端到端 P95 `54 → 37 ms` | 掩盖后处理尾延迟 |
| **三进程各绑一核 + A76（B 组）** | **132.17 FPS**（范围 130.8–135.8） | 相对同轮单实例 `49.13 FPS` 扩展效率 **89.7%** |
| 单进程三线程（D 组） | 133.73 FPS（`B/D = 0.99`） | **Python GIL 非瓶颈**（RKNN 推理期间释放 GIL），缺口来自 DDR 与调度共享 |
| 旧版仅绑 NPU 不绑 A76 | 102 FPS（98.5–112.5） | A55/A76 抢占与迁移导致性能退化 |

**C++ 三核异步流水线**（`CORE_0/1/2` + A76 `CPU 4/5/6`，120 FPS 真实 PPE6 输入）：

| 队列策略 | 时长 | 聚合吞吐 | 最大队列深度 | 丢帧率 | `QWAIT_ALL` P99 | `E2E_ALL` P99 | 资源状态 |
|---|---|---|---|---|---|---|---|
| `policy=0`（无界队列） | 8 s | 119.47 FPS | 8 | 0.00% | 55.293 ms | 80.243 ms | — |
| **`policy=1`（`drop_oldest`, `cap=1`）** | 10 s | **119.62 FPS** | **1** | **0.00%** | **0.118 ms** | **23.956 ms（↓70.1%）** | `VmRSS 87.22→87.67 MiB`, `fds 187→5` |

> 历史过载场景参考（`~/tmp_bench/t09`，旧 CPU letterbox 30 FPS 输入）：无界队列 `P99 = 10,353.0 ms` → `drop_oldest(cap=1)` `P99 = 101.7 ms`（**↓99.0%**，丢帧率 `38.2%`）。

### 2.4 量化精度对齐与逐头敏感度分析（FP16 vs INT8 PTQ）

**A. 锁频 `test` 集口径**（141 图 / `1,097 GT`，`board/e2e_infer.py`）：

| 指标 | FP32（PC） | FP16（NPU） | INT8（NPU） |
|---|---|---|---|
| `mAP50` | 0.817 | 0.8131 | **0.811** |
| `mAP50-95` | 0.447 | 0.4432 | **0.444** |
| 单帧纯 NPU 延迟 | — | 44.2 ms | **21.0 ms**（47.5 FPS） |
| 单帧端到端（NPU + 后处理） | — | 53.5 ms | **30.4 ms** |
| 模型体积 | 5.3 MB | 7.3 MB | **4.7 MB** |
| 单实例峰值 RSS | — | 122.8 MB | **103.4 MB** |

**B. 板端 `rknnlite` 同口径 `val` 集评测**（143 图 / `1,026 GT`，[`eval_fp16_vs_int8.py`](benchmarks/rk3588_unified_bench/eval_fp16_vs_int8.py)，原始结果 [`step5_fp16_vs_int8.json`](benchmarks/rk3588_unified_bench/results/step5_fp16_vs_int8.json)）：

| 指标 | FP16 | INT8 | 变化 |
|---|---|---|---|
| 模型体积 | 6.64 MiB（6.7 MB） | **4.01 MiB（4.1 MB）** | **↓39.5%** |
| 单核 `rknnlite` NPU 均值（非锁频） | 89.71 ms | **36.49 ms** | **2.46× 提速** |
| `mAP@0.50` | 0.8097 | **0.8082** | **`Δ = -0.0015`** |
| `mAP@0.50:0.95` | 0.4308 | **0.4304** | **`Δ = -0.0003`** |
| 操作点 Recall（`conf=0.25, IoU=0.50`） | 0.7943 | **0.7943** | **零召回损失**（TP=815, FN=211） |
| 操作点 Precision / F1 | 0.7603 / 0.7769 | 0.7546 / 0.7740 | FP `257 → 265` |
| `NaN / Inf` 张量 | 0 | 0 | 无数值溢出 |

**逐类 `AP50` 差异**（`cls 4 boots` 降幅最大，适合后续针对性混合精度或校准集增强）：

| 类别 ID | 名称 | GT 数 | FP16 `AP50` | INT8 `AP50` | `Δ` |
|---|---|---|---|---|---|
| 0 | `Person` | 320 | 0.8248 | 0.8291 | +0.0043 |
| 1 | `helmet` | 201 | 0.8218 | 0.8341 | +0.0123 |
| 2 | `gloves` | 136 | 0.8012 | 0.8049 | +0.0036 |
| 3 | `vest` | 171 | 0.8575 | 0.8456 | **-0.0119** |
| 4 | `boots` | 151 | 0.7658 | 0.7433 | **-0.0225** |
| 5 | `goggles` | 47 | 0.7872 | 0.7921 | +0.0049 |

**9 张输出头逐张量数值一致性（50 图）**：

| 输出头 | `cos_mean` | `cos_min` | `mae_mean` | `max_abs_err` |
|---|---|---|---|---|
| `H0_P3_box(64,80,80)` | 0.9883 | 0.9690 | 0.3387 | 7.4995 |
| `H0_P3_cls(6,80,80)` | 0.5377 | 0.0051 | **0.00186** | 0.2539 |
| `H0_P3_sum(1,80,80)` | 0.4840 | 0.0125 | **0.01103** | 0.2631 |
| `H1_P4_box(64,40,40)` | 0.9909 | 0.9805 | 0.2847 | 6.6653 |
| `H1_P4_cls(6,40,40)` | 0.9678 | 0.7604 | 0.00193 | 0.6728 |
| `H1_P4_sum(1,40,40)` | 0.9627 | 0.7903 | 0.01131 | 0.6642 |
| `H2_P5_box(64,20,20)` | 0.9929 | 0.9836 | 0.2532 | 5.3381 |
| `H2_P5_cls(6,20,20)` | 0.9842 | 0.8197 | 0.00224 | 0.6567 |
| `H2_P5_sum(1,20,20)` | 0.9826 | 0.8280 | 0.01307 | 0.6668 |

> 解释：`P3` 分类头/置信度头余弦相似度偏低但 `MAE` 极小（`0.00186`），源于大量接近 0 的稀疏背景响应落在量化步长（`scale≈0.0036`）附近被取整为 0；高置信前景目标不受影响，因此整网 `mAP50` 几乎无损。

### 2.5 本地大模型（RKLLM）、双模型共存治理与 6 小时烤机

**A. 锁频 T2 LLM 单模型基准**（`Qwen2.5-0.5B-Instruct`，`DDR 2112 MHz / NPU 1 GHz / CPU performance`，`n=3` 取中位）：

| 精度 | Decode 速度 | 峰值内存（`VmHWM`） | 相对 FP16 |
|---|---|---|---|
| FP16 | 24.66 tok/s | 1,139.9 MiB | 基线 |
| **W8A8** | **39.15 tok/s** | **671.8 MiB** | **速度 +58.8%，内存 -41.1%** |

**B. 双模型在线共存与卸载回收验证（[`run_step4.sh`](benchmarks/rk3588_unified_bench/run_step4.sh)）**：

| 阶段 | 视觉主链路 FPS | 视觉 `VmRSS` | `open_fds` | 系统 `MemAvailable` | RKLLM 状态 |
|---|---|---|---|---|---|
| Phase 1：仅视觉（t=1–4 s） | 36.82 FPS | 52.83 MiB | 161 | 2,669.6 MiB | 未加载 |
| Phase 2：视觉 + RKLLM 共存（t=5–17 s） | **37.96–43.62 FPS**（均值 39.81，零断流） | 52.83 MiB | 161 | 2,010.9 MiB | 峰值 `VmHWM 666.8 MiB`，争抢态 `12.81 tok/s` |
| Phase 3：LLM 卸载后（t=18–25 s） | 35.18–37.98 FPS | 52.83 MiB | 161（退出后 5） | **2,670.8 MiB（100% 回收）** | `VmRSS 666.8 → 60.0 MiB` |

**C. 长稳烤机与 4 GB 内存预算**：

- **6.06 小时烤机（`p0_soak_24h.csv`）**：总时长 **`21,821.7 s`**（728 个采样点），稳态 **`103.23 FPS`**（范围 `98.00–109.71`），延迟中位 **`29.06 ms`**，NPU 最高温度 **`64.69°C`**，NPU 频率全程 **`1000.0 MHz` 零降频**，中位 RSS **`488.0 MiB`**。
- **合规规则层**：vs 原始标注 616 次判定一致率 **`87.5%`**，`Cohen Kappa = 0.706`。
- **4 GB 板并发容量基线**：视觉单核 `103.4 MiB` / 三核 `175.7 MiB` / LLM W8A8 `671.8 MiB`（双模型系统级 `MemAvailable` 增量约 `704 MB`，加载后仍余约 `2.3 GB`）。

---

## 3. ROS2 Humble C++ 组件化中间件封装与零拷贝/QoS 实测

为了把感知–合规–控制链路无缝接入标准机器人中间件生态，在 [`ros2/`](ros2/) 下新增两个 `ament_cmake` 包（`vira_msgs`、`vira_perception_cpp`），以 **ROS2 Humble (`rclcpp_components`)** 封装出 3 个可组合 C++17 节点，通过 `MultiThreadedExecutor` + 独立 `CallbackGroup` 隔离慢速推理与控制回调，并打通静态 `TF2 (base_link → camera_link)` 与 `/vira/cmd_vel` 视觉伺服指令。

> **口径声明**：以下数据为 **WSL Ubuntu 22.04 ROS2 Humble（x86_64）** 实测（原始输出见 [`ros2/results/wsl_humble_bench.txt`](ros2/results/wsl_humble_bench.txt)），与上文 **RK3588 板端真机数据** 严格分表，不做混合对比。5 项 GTest 单元测试全部通过（`5 tests, 0 errors, 0 failures`）。

```text
ImageSourceNode ── /vira/image_raw (UniquePtr, 1080p RGB8) ──► YoloDetectorNode (ONNX / Stub)
      │                                                               │
      └── /tf_static (base_link → camera_link)                        ▼ /vira/detections
                                                              ComplianceControlNode (PPE 规则 + TF2 校验)
                                                                 ├──► /vira/cmd_vel (geometry_msgs/Twist)
                                                                 └──► /vira/inspection_cmd (InspectionCommand)
```

### 3.1 1080p 进程内零拷贝 vs 跨进程 FastDDS（30 FPS，120 帧，`6.22 MB/帧`）

| 传输模式 | 指针地址校验（`PUB_PTR` vs `SUB_PTR`） | 接收 / 丢帧 | 传输均值 | 传输 P50 | 传输 P95 | 传输 P99 | 端到端 P99 |
|---|---|---|---|---|---|---|---|
| 跨进程 FastDDS（`--intra 0`） | 不同地址（`0x791218000e40` vs `0x7afe90001cf0`） | 90 / 29（24.37%） | 9.38 ms | 8.78 ms | 13.62 ms | 15.57 ms | 16.18 ms |
| **进程内组件零拷贝（`--intra 1`）** | **同一堆地址**（`0x61edf5ba6350 == 0x61edf5ba6350`） | **120 / 0（0.00%）** | **1.45 ms（↓84.5%，6.46×）** | **1.32 ms** | **2.29 ms** | **3.30 ms（↓78.8%）** | **3.45 ms（↓78.7%）** |

### 3.2 慢推理过载 QoS 背压对照（60 FPS 输入，`sim_infer=35 ms`，180 帧，跨进程）

| QoS 策略 | 接收 / 主动丢弃旧帧 | 传输排队均值 | 传输 P99 | 端到端均值 | 端到端 P99 |
|---|---|---|---|---|---|
| `Reliable + KeepLast(16)` | 90 / 90（50.00%） | 292.29 ms | 597.32 ms | 327.66 ms | 632.67 ms |
| **`BestEffort + KeepLast(1)`** | **65 / 106（61.99%）** | **20.80 ms（↓92.9%）** | **42.84 ms（↓92.8%）** | **56.22 ms（↓82.8%）** | **78.20 ms（↓87.6%）** |

### 3.3 真实 YOLOv11n PPE6 ONNX 端到端闭环（50 张真实 `val` 图，`15 FPS`，`--intra 1 --qos latest`）

- **真实模型推理**：ONNX Runtime C++ (`best_full.onnx`)，过载下 `BestEffort + KeepLast(1)` 自动丢弃 29 帧陈旧帧（接收 21 帧，丢弃 58.00%），`infer mean = 164.98 ms`（P50 `130.66 ms`）。
- **合规判定与 TF2 闭环**：检测出 **`64` 人次、`51` 例未戴安全帽**，输出 **`5` 帧合规巡航 / `16` 帧急停告警（`STOP_AND_ALERT` + 偏航伺服）**，`TF2 base_link→camera_link` 校验 **`21/21`（100%）**，端到端均值 `208.25 ms` / P99 `374.28 ms`。
- **RK3588 部署挂接点**：在 `vira_perception_cpp/include/vira_perception_cpp/inference_backend.hpp` 预留 `InferenceBackend` 抽象，可零改动替换为 `librknnrt` + DMA-BUF/RGA 零拷贝后端。

---

## 4. 采集抽象层与帧调度（`capturekit`）

改造前 `cv2.VideoCapture` 散落在三处且使用阻塞 `queue.Queue(maxsize=4)`，下游变慢会导致延迟线性累积。改造后收敛为统一 `FrameSource` + `LatestFrameSlot`：

| 模块 | 职责 |
|---|---|
| `capturekit/base.py` | `FrameSource` 抽象接口（`open`/`read`/`close`），统一时间戳、统计与重连 |
| `capturekit/sources/` | `camera`（V4L2/UVC）、`video`、`image`、`synthetic` 四种源统一语义 |
| `capturekit/config.py` | 启动期配置校验（非法分辨率/格式直接报错） |
| `capturekit/preprocess.py` | letterbox 640×640 + BGR→RGB 全项目唯一实现 |
| `capturekit/scheduler.py` | `LatestFrameSlot`（非阻塞最新帧优先）与 `BlockingFrameQueue`（基线对照） |
| `capturekit/metrics.py` / `devices.py` | 吞吐、丢弃数、端到端帧年龄（avg/p95/max）与 `/dev/video*` 探测 |

**开发机合成源调度对照（产帧 120 FPS，每档 3 s，非板端 NPU 数字）**：

| 单帧处理耗时 | 策略 | 产帧 | 消费 | 丢弃 | avg 帧年龄 | p95 帧年龄 |
|---|---|---|---|---|---|---|
| 30 ms | `latest` | 361 | 99 | 260 | **4.17 ms** | **8.03 ms** |
| 30 ms | `blocking` | 105 | 100 | 0 | 144.11 ms | 150.22 ms |
| 50 ms | `latest` | 363 | 60 | 301 | **4.49 ms** | **7.89 ms** |
| 50 ms | `blocking` | 65 | 60 | 0 | 235.47 ms | 250.13 ms |
| 100 ms | `latest` | 363 | 30 | 331 | **4.17 ms** | **7.86 ms** |
| 100 ms | `blocking` | 35 | 30 | 0 | 446.21 ms | 500.60 ms |

> 细节见 [docs/capture_refactor.md](docs/capture_refactor.md)。板载 USB 摄像头当前未枚举，摄像头分支代码保留完整，调度与流水线验证均走合成源/视频源。

---

## 5. 目录结构与复现命令

```text
rk3588_edge_inspection_agent/
├── benchmarks/
│   └── rk3588_unified_bench/  C++ 零拷贝/RGA/INT8 懒反量化/三核流水线/共存/FP16 vs INT8 基准套件
├── ros2/
│   ├── src/vira_msgs/         ROS2 Humble 自定义消息（Detection2D / DetectionArray / InspectionCommand）
│   ├── src/vira_perception_cpp/ C++17 组件化节点（零拷贝/QoS/TF2/ONNX 后端/GTest/launch）
│   └── results/               WSL ROS2 Humble 零拷贝/QoS/ONNX 闭环实测原始输出
├── capturekit/                采集抽象层：FrameSource、四种源、配置校验、调度、指标、设备探测
├── vision/                    数据清洗、YOLOv11n 训练、ONNX 导出、RKNN 转换与校准
├── board/                     RK3588 板端推理流水线、实时 CLI、摄像头冒烟、内存测量
├── compliance/                确定性 PPE 合规规则层 + 单测 + 一致率验证
├── llm/                       RKLLM 转换脚本（W8A8/FP16）、C API 头文件与示例
├── agent/                     手写 asyncio Agent Loop、RKLLM 运行时、工具注册表、CLI
├── scripts/                   采集调度压测（bench_capture / bench_sweep）
├── tests/                     66 项单元测试（无摄像头与 NPU 可跑）
└── eval/                      精度 / 延迟 / 内存 benchmark 与口径对齐
```

```bash
# 1) 环境与调度语义自检 + 66 项单元测试（无摄像头与 NPU 可跑）
python3 -m capturekit.diagnostics --selftest
python3 -m pytest tests -q

# 2) 无摄像头流水线演示与基线对照
python3 board/camera_infer.py int8 --source synthetic --frames 120
python3 board/camera_infer.py int8 --policy blocking --frames 300

# 3) 调度策略压测
python3 scripts/bench_capture.py --consumer-ms 50 --duration 3
bash scripts/bench_sweep.sh

# 4) RK3588 C++ 统一基准（零拷贝 / RGA Stride / INT8 懒反量化 / 共存 / FP16 vs INT8）
cd benchmarks/rk3588_unified_bench
bash run_b.sh
bash run_step4.sh
python3 eval_fp16_vs_int8.py
```

---

## 6. 技术栈与硬件

- **语言 / 工具链**：C++17、Python 3.10、`ctypes`、CMake、`pidstat`、`pytest`、`colcon` / GTest
- **推理 / 部署**：RKNN-Toolkit2 / RKNNLite、RKLLM-Toolkit / `librkllmrt`、ONNX Runtime C++、RGA（`librga`）、DMA-BUF、PyTorch、Ultralytics
- **机器人中间件**：ROS2 Humble（`rclcpp_components` 进程内零拷贝、QoS、`TF2`、`MultiThreadedExecutor`）
- **Agent / 采集**：手写 `asyncio` Agent Loop、`capturekit`（OpenCV / V4L2）、`libgpiod`
- **硬件环境**：香橙派 5（RK3588S，4 GB，三核 NPU 6 TOPS）；训练/转换端 RTX 2070 8 GB

## 7. 路线图

- [x] 6 类 PPE YOLOv11n 训练与 ONNX → RKNN INT8 PTQ 上板（`test mAP50 = 0.811`；`val mAP50 0.8097 → 0.8082`）
- [x] C++ DMA-BUF + RGA 零拷贝与 Cache 一致性修复、16 字节 Stride 对齐兜底（`pre P99 ↓85.2%`）
- [x] C++ INT8 懒反量化（端到端后处理 `28.4×`，孤立微基准 `36.8×`，`max_box_diff = 0.000 px`）
- [x] 三核并发扩展（`132 FPS`，扩展效率 `89.7%`）与异步流水线（`drop_oldest cap=1`, `E2E P99 ↓70.1%`）
- [x] `Qwen2.5-0.5B` RKLLM W8A8 上板（`39.15 tok/s`）、双模型在线共存与 100% 卸载回收
- [x] 6.06 小时烤机稳态验证（`103.23 FPS`，`1000 MHz` 零降频）
- [x] 采集抽象层 `capturekit` 与 66 项单元测试
- [x] ROS2 Humble C++ 组件化节点封装（进程内零拷贝 `PUB==SUB` 提速 `6.46×`、`BestEffort/KeepLast(1)` P99 降 `87.6%`、真实 ONNX + TF2 闭环、5 项 GTest）
- [ ] USB 摄像头设备恢复后在真实 UVC 上复测全链路
- [ ] 针对 `boots (cls 4)` 敏感头探索混合精度量化 / 校准集扩充
