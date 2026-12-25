# RK3588 C++ / Python 统一基准套件 (`rk3588_unified_bench`)

本目录保存 **RK3588（香橙派 5，4 GB，A76×4 + A55×4，三核 NPU）** 真机上复测端到端异构链路、DMA-BUF + RGA 零拷贝、INT8 懒反量化、16 字节 Stride 对齐兜底、三核异步流水线、双模型共存及 FP16/INT8 同口径精度对齐的源码与原始 JSON 结果。

> 说明：本仓库不提交编译产物（`unified_bench`）、数据集图片（`ppe6_val/`）与模型权重（`.rknn` / `.rkllm`）。

## 文件清单

| 文件 | 作用 |
|---|---|
| `unified_bench.cc` | C++17 独立基准程序（支持零拷贝、`wrapbuffer_fd_t`、`imfill`/`improcess`、Stride 对齐、INT8 懒反量化、三核异步流水线、视觉持续心跳） |
| `run_b.sh` | 编译并执行 143 张 PPE6 1080p 视频流对照（`s1080_verify` / `s1080_a` / `s1080_b` + `pidstat`）与 143 张原图多分辨率 Stride 审计（`multisize`） |
| `run_step4.sh` | 执行三核异步流水线（`unbounded` vs `drop_oldest cap=1`）、Vision + RKLLM 共存恢复验证及已有烤机 CSV 汇总 |
| `run_llm_once.py` | 配合 `vision_loop` 执行 RKLLM `Qwen2.5-0.5B W8A8` 加载、单次推理与显式销毁，采样 `VmRSS` / `VmHWM` / `MemAvailable` |
| `eval_fp16_vs_int8.py` | 板端 `rknnlite` 同口径评测 FP16 vs INT8（143 张 PPE6 `val` / `1,026 GT`），输出 `mAP50`、`mAP50-95`、逐类 `AP50`、操作点 P/R/F1 及 9 张输出头余弦相似度 / MAE |
| `results/step5_fp16_vs_int8.json` | 板端实测 FP16 vs INT8 原始评测 JSON |

## 依赖与编译

依赖 `rknn_model_zoo` 提供的头文件、运行库与 DMA 分配器：

- `librknnrt.so`、`librga.so`
- `3rdparty/rknpu2/include`、`3rdparty/librga/include`
- `3rdparty/allocator/dma/dma_alloc.{h,cpp}`
- `3rdparty/stb_image/stb_image.h`

在 RK3588 板端编译：

```bash
ZOO=/home/orangepi/rknn/rknn_model_zoo
LIBDIR=$ZOO/install/rk3588_linux_aarch64/rknn_yolo_zc_bench_demo/lib

g++ -O3 -march=armv8.2-a -std=c++17 \
  -I$ZOO/3rdparty/rknpu2/include \
  -I$ZOO/3rdparty/librga/include \
  -I$ZOO/3rdparty/allocator/dma \
  -I$ZOO/3rdparty/stb_image \
  unified_bench.cc \
  $ZOO/3rdparty/allocator/dma/dma_alloc.cpp \
  -L$LIBDIR -lrknnrt -lrga -lpthread -ldl \
  -Wl,-rpath,$LIBDIR \
  -o unified_bench
```

## 运行模式

`unified_bench` 支持以下参数：

- `--mode`: `verify` | `s1080_verify` | `s1080_a` | `s1080_b` | `multisize` | `pipeline` | `vision_loop`
- `--model`, `--npy`, `--img-dir`: 覆盖默认模型 / 样本 / 数据集目录
- `--runs`, `--warm`, `--max-imgs`: 测量轮数、预热轮数、图片上限
- `--policy`, `--cap`, `--fps`, `--dur`, `--workers`: 三核流水线策略（`0=unbounded`, `1=drop_oldest`）、队列容量、输入帧率、持续秒数与 worker 数

```bash
# 1) 单图后处理等价性 + 孤立微基准（200 次）
taskset -c 4-7 ./unified_bench --mode verify

# 2) 143 张 PPE6 1080p 流 A/B（含 pidstat）与原图多分辨率 Stride 审计
bash run_b.sh

# 3) 三核异步流水线 + Vision/RKLLM 共存与卸载回收
bash run_step4.sh

# 4) FP16 vs INT8 板端同口径精度与逐头数值一致性评测
python3 eval_fp16_vs_int8.py
```

> 关键避坑记录：RGA 目标缓冲为可缓存 DMA-BUF 时，若先用 CPU `memset(dst, 114)` 填充底色且未做 cache sync，后续 RGA DMA 写入与 `rknn_inputs_set` 会读取到脏缓存行，导致实测漏检 95%（`DET_SUM 2700 → 133`）。改用 RGA 硬件 `imfill` + `improcess` 经 `wrapbuffer_fd_t` 直写 `input_mems[0]->fd` 并绑定 `rknn_set_io_mem` 后，与 FP32 参考路径误差降至 `0.0000 px`。
