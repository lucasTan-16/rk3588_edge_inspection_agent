#!/usr/bin/env bash
set -euo pipefail

ZOO=/home/orangepi/rknn/rknn_model_zoo
LIBDIR=$ZOO/install/rk3588_linux_aarch64/rknn_yolo_zc_bench_demo/lib
BIN=/home/orangepi/rk3588_unified_bench/unified_bench

echo "=== COMPILE ==="
g++ -O3 -march=armv8.2-a -std=c++17 \
  -I$ZOO/3rdparty/rknpu2/include \
  -I$ZOO/3rdparty/librga/include \
  -I$ZOO/3rdparty/allocator/dma \
  -I$ZOO/3rdparty/stb_image \
  /home/orangepi/rk3588_unified_bench/unified_bench.cc \
  $ZOO/3rdparty/allocator/dma/dma_alloc.cpp \
  -L$LIBDIR -lrknnrt -lrga -lpthread -ldl \
  -Wl,-rpath,$LIBDIR \
  -o "$BIN"
echo "BUILD_OK"

echo ""
echo "========================================"
echo "=== 4C. EXISTING p0_soak_24h SUMMARY ==="
echo "========================================"
python3 - <<'PY'
import csv, statistics
path = "/home/orangepi/p0_soak_24h.csv"
with open(path, "r") as f:
    rows = list(csv.DictReader(f))
print(f"File: {path} | samples={len(rows)} | cols={list(rows[0].keys())}")
def col_vals(name):
    for k in rows[0].keys():
        if k == name:
            out = []
            for r in rows:
                try:
                    out.append(float(r[k]))
                except Exception:
                    pass
            return out
    return []
for c in ["elapsed_s", "t_s", "fps", "lat_ms", "soc_c", "npu_temp_c", "npu_mhz", "rss_kb", "throttle", "c4", "cg"]:
    v = col_vals(c)
    if v:
        print(f"  {c:12s} min={min(v):.2f} med={statistics.median(v):.2f} max={max(v):.2f} first={v[0]:.2f} last={v[-1]:.2f}")
print("  sample_row0:", dict(list(rows[0].items())[:12]))
print("  sample_last:", dict(list(rows[-1].items())[:12]))
PY

echo ""
echo "========================================"
echo "=== 4A-1. PIPELINE UNBOUNDED (120FPS) =="
echo "========================================"
"$BIN" --mode pipeline --policy 0 --fps 120 --dur 8 --workers 3

echo ""
echo "========================================"
echo "=== 4A-2. PIPELINE DROP_OLDEST cap=1  =="
echo "========================================"
"$BIN" --mode pipeline --policy 1 --cap 1 --fps 120 --dur 10 --workers 3

echo ""
echo "========================================"
echo "=== 4B. VISION + RKLLM COEXISTENCE    =="
echo "========================================"
"$BIN" --mode vision_loop --dur 26 > /tmp/vis_coexist.log 2>&1 &
VPID=$!
sleep 6
echo "--- [PHASE 2: LAUNCH RKLLM] ---"
LD_LIBRARY_PATH=/home/orangepi/vira/llm python3 /home/orangepi/rk3588_unified_bench/run_llm_once.py || echo "LLM_RC=$?"
echo "--- [PHASE 3: WAIT VISION RECOVERY] ---"
wait "$VPID" || true
cat /tmp/vis_coexist.log
rm -f /tmp/vis_coexist.log

echo ""
echo "=== FREE -M ==="
free -m
echo "=== STEP4_DONE ==="
