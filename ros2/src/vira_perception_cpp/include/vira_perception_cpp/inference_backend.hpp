#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "vira_perception_cpp/types.hpp"

namespace vira {

class InferenceBackend {
 public:
  virtual ~InferenceBackend() = default;
  virtual std::string name() const = 0;
  virtual std::vector<Detection> infer(
      const uint8_t* rgb_data, int width, int height, float conf_thresh) = 0;
};

class StubLatencyBackend final : public InferenceBackend {
 public:
  explicit StubLatencyBackend(double sim_infer_ms = 0.0, bool emit_demo_box = true)
      : sim_infer_ms_(sim_infer_ms), emit_demo_box_(emit_demo_box) {}

  std::string name() const override { return "stub"; }

  std::vector<Detection> infer(
      const uint8_t* /*rgb_data*/, int width, int height, float /*conf_thresh*/) override {
    if (sim_infer_ms_ > 0.0) {
      std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(sim_infer_ms_));
    }
    std::vector<Detection> out;
    if (emit_demo_box_ && width > 0 && height > 0) {
      // Synthetic unhelmeted person box for QoS / transport loop verification
      out.push_back(Detection{
          0, 0.88f, width * 0.60f, height * 0.25f, width * 0.78f, height * 0.85f});
    }
    return out;
  }

 private:
  double sim_infer_ms_{0.0};
  bool emit_demo_box_{true};
};

#ifdef VIRA_ENABLE_ONNXRUNTIME
std::unique_ptr<InferenceBackend> create_ort_yolo_backend(
    const std::string& model_path, int intra_threads = 4);
#endif

// Note: For RK3588 NPU deployment, bind librknnrt + DMA-BUF/RGA zero-copy from
// benchmarks/rk3588_unified_bench/unified_bench.cc by implementing an RknnYoloBackend
// behind #ifdef VIRA_ENABLE_RKNN using the same InferenceBackend interface.

}  // namespace vira
