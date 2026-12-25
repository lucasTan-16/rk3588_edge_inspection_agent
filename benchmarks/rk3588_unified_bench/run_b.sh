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
echo "=== 1A. S1080_VERIFY (143 real PPE6) ==="
echo "========================================"
taskset -c 4-7 "$BIN" --mode s1080_verify --max-imgs 143

echo ""
echo "========================================"
echo "=== 1B. S1080_A (200 frames, pidstat) ==="
echo "========================================"
taskset -c 4-7 "$BIN" --mode s1080_a --max-imgs 143 --runs 200 --warm 20 > /tmp/s1080_a.out 2>&1 &
P=$!
pidstat -u -p "$P" 1 > /tmp/s1080_a.ps 2>&1 &
S=$!
wait "$P"
kill "$S" 2>/dev/null || true
wait "$S" 2>/dev/null || true
cat /tmp/s1080_a.out
echo "--- pidstat (s1080_a) ---"
cat /tmp/s1080_a.ps
free -m

echo ""
echo "========================================"
echo "=== 1C. S1080_B (200 frames, pidstat) ==="
echo "========================================"
taskset -c 4-7 "$BIN" --mode s1080_b --max-imgs 143 --runs 200 --warm 20 > /tmp/s1080_b.out 2>&1 &
P=$!
pidstat -u -p "$P" 1 > /tmp/s1080_b.ps 2>&1 &
S=$!
wait "$P"
kill "$S" 2>/dev/null || true
wait "$S" 2>/dev/null || true
cat /tmp/s1080_b.out
echo "--- pidstat (s1080_b) ---"
cat /tmp/s1080_b.ps
free -m

echo ""
echo "========================================"
echo "=== 2. MULTISIZE 143 RAW + STRIDE    ==="
echo "========================================"
taskset -c 4-7 "$BIN" --mode multisize --warm 20
free -m

rm -f /tmp/s1080_a.out /tmp/s1080_a.ps /tmp/s1080_b.out /tmp/s1080_b.ps
echo "=== ALL_B_DONE ==="
