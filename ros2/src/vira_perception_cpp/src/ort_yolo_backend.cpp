#define ORT_API_VERSION 16
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "vira_perception_cpp/inference_backend.hpp"
#include "vira_perception_cpp/types.hpp"

namespace vira {

class OrtYoloBackend final : public InferenceBackend {
 public:
  OrtYoloBackend(const std::string& model_path, int intra_threads)
      : env_(ORT_LOGGING_LEVEL_WARNING, "vira_ort"),
        mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(std::max(1, intra_threads));
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), opts);

    Ort::AllocatorWithDefaultOptions alloc;
    auto in_name = session_->GetInputNameAllocated(0, alloc);
    auto out_name = session_->GetOutputNameAllocated(0, alloc);
    input_name_ = in_name.get();
    output_name_ = out_name.get();
    input_tensor_data_.resize(1 * 3 * 640 * 640, 0.0f);
  }

  std::string name() const override { return "onnx"; }

  std::vector<Detection> infer(
      const uint8_t* rgb_data, int width, int height, float conf_thresh) override {
    if (!rgb_data || width <= 0 || height <= 0) {
      return {};
    }
    cv::Mat src_rgb(height, width, CV_8UC3, const_cast<uint8_t*>(rgb_data));
    LetterboxMeta meta;
    cv::Mat lb = letterbox_rgb(src_rgb, 640, 640, meta, 114);

    // HWC uint8 RGB -> CHW float32 [0, 1]
    constexpr int kArea = 640 * 640;
    float* c0 = input_tensor_data_.data();
    float* c1 = c0 + kArea;
    float* c2 = c1 + kArea;
    for (int y = 0; y < 640; ++y) {
      const uint8_t* row = lb.ptr<uint8_t>(y);
      const int row_off = y * 640;
      for (int x = 0; x < 640; ++x) {
        c0[row_off + x] = static_cast<float>(row[x * 3 + 0]) * (1.0f / 255.0f);
        c1[row_off + x] = static_cast<float>(row[x * 3 + 1]) * (1.0f / 255.0f);
        c2[row_off + x] = static_cast<float>(row[x * 3 + 2]) * (1.0f / 255.0f);
      }
    }

    const std::array<int64_t, 4> in_shape{1, 3, 640, 640};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info_, input_tensor_data_.data(), input_tensor_data_.size(),
        in_shape.data(), in_shape.size());

    const char* in_names[] = {input_name_.c_str()};
    const char* out_names[] = {output_name_.c_str()};
    auto outputs = session_->Run(
        Ort::RunOptions{nullptr}, in_names, &input_tensor, 1, out_names, 1);

    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    if (shape.size() != 3 || shape[0] != 1) {
      throw std::runtime_error("Unexpected YOLOv11n ONNX output rank");
    }
    const int64_t ch = shape[1];
    const int64_t n_anchors = shape[2];
    const int num_cls = static_cast<int>(ch - 4);
    const float* out = outputs[0].GetTensorData<float>();

    std::vector<Detection> cands;
    cands.reserve(128);
    for (int64_t i = 0; i < n_anchors; ++i) {
      int best_c = -1;
      float best_s = conf_thresh;
      for (int c = 0; c < num_cls; ++c) {
        const float s = out[(4 + c) * n_anchors + i];
        if (s > best_s) {
          best_s = s;
          best_c = c;
        }
      }
      if (best_c < 0) continue;

      const float cx = out[0 * n_anchors + i];
      const float cy = out[1 * n_anchors + i];
      const float bw = out[2 * n_anchors + i];
      const float bh = out[3 * n_anchors + i];
      float x1 = cx - 0.5f * bw;
      float y1 = cy - 0.5f * bh;
      float x2 = cx + 0.5f * bw;
      float y2 = cy + 0.5f * bh;
      unmap_box(x1, y1, x2, y2, meta);
      if (x2 <= x1 || y2 <= y1) continue;
      cands.push_back(Detection{best_c, best_s, x1, y1, x2, y2});
    }

    return nms_per_class(std::move(cands), 0.45f, 300);
  }

 private:
  Ort::Env env_;
  Ort::MemoryInfo mem_info_;
  std::unique_ptr<Ort::Session> session_;
  std::string input_name_;
  std::string output_name_;
  std::vector<float> input_tensor_data_;
};

std::unique_ptr<InferenceBackend> create_ort_yolo_backend(
    const std::string& model_path, int intra_threads) {
  return std::make_unique<OrtYoloBackend>(model_path, intra_threads);
}

}  // namespace vira
