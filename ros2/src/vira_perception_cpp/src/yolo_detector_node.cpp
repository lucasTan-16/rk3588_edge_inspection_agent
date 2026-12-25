#include "vira_perception_cpp/nodes.hpp"
#include "vira_perception_cpp/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "rclcpp_components/register_node_macro.hpp"

namespace vira {

LatencyStats compute_stats(std::vector<double> vals) {
  LatencyStats st;
  if (vals.empty()) return st;
  const double sum = std::accumulate(vals.begin(), vals.end(), 0.0);
  st.mean = sum / static_cast<double>(vals.size());
  std::sort(vals.begin(), vals.end());
  auto pct = [&](double q) -> double {
    const double idx = q * static_cast<double>(vals.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(vals.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
  };
  st.p50 = pct(0.50);
  st.p95 = pct(0.95);
  st.p99 = pct(0.99);
  st.max = vals.back();
  return st;
}

YoloDetectorNode::YoloDetectorNode(const rclcpp::NodeOptions& options)
    : Node("vira_yolo_detector", options) {
  const auto backend_name = declare_parameter<std::string>("backend", "stub");
  const auto model_path = declare_parameter<std::string>("model_path", "");
  const double sim_infer_ms = declare_parameter<double>("sim_infer_ms", 0.0);
  const auto qos_policy = declare_parameter<std::string>("qos_policy", "latest");
  const int ort_threads = declare_parameter<int>("ort_threads", 4);
  conf_thresh_ = static_cast<float>(declare_parameter<double>("conf_thresh", 0.25));

  if (backend_name == "onnx") {
#ifdef VIRA_ENABLE_ONNXRUNTIME
    if (model_path.empty()) {
      throw std::runtime_error("backend=onnx requires non-empty model_path");
    }
    backend_ = create_ort_yolo_backend(model_path, ort_threads);
#else
    throw std::runtime_error("Built without ENABLE_ONNXRUNTIME=ON");
#endif
  } else {
    backend_ = std::make_unique<StubLatencyBackend>(sim_infer_ms, true);
  }

  sub_cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  rclcpp::SubscriptionOptions sub_opts;
  sub_opts.callback_group = sub_cb_group_;

  pub_ = create_publisher<vira_msgs::msg::DetectionArray>(
      "/vira/detections", make_qos(qos_policy));
  sub_ = create_subscription<sensor_msgs::msg::Image>(
      "/vira/image_raw",
      make_qos(qos_policy),
      std::bind(&YoloDetectorNode::on_image, this, std::placeholders::_1),
      sub_opts);

  RCLCPP_INFO(
      get_logger(),
      "YoloDetectorNode ready: backend=%s qos=%s sim_infer_ms=%.1f intra=%s",
      backend_->name().c_str(), qos_policy.c_str(), sim_infer_ms,
      options.use_intra_process_comms() ? "ON" : "OFF");
}

YoloDetectorNode::~YoloDetectorNode() {
  print_summary();
}

void YoloDetectorNode::on_image(sensor_msgs::msg::Image::UniquePtr msg) {
  const int64_t t_recv_ns = steady_now_ns();
  const int64_t t_pub_ns =
      static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
      static_cast<int64_t>(msg->header.stamp.nanosec);
  const double transport_ms = static_cast<double>(t_recv_ns - t_pub_ns) / 1e6;

  std::string base_frame;
  uint64_t seq = 0;
  parse_frame_id(msg->header.frame_id, base_frame, seq);

  const uint64_t idx = received_.fetch_add(1);
  if (idx < 3) {
    std::printf(
        "[SUB_PTR] seq=%llu addr=%p transport_ms=%.4f\n",
        static_cast<unsigned long long>(seq),
        static_cast<const void*>(msg.get()),
        transport_ms);
    std::fflush(stdout);
  }

  const int64_t t_inf0 = steady_now_ns();
  auto dets = backend_->infer(
      msg->data.data(), static_cast<int>(msg->width),
      static_cast<int>(msg->height), conf_thresh_);
  const int64_t t_inf1 = steady_now_ns();
  const double infer_ms = static_cast<double>(t_inf1 - t_inf0) / 1e6;

  {
    std::lock_guard<std::mutex> lk(stats_mtx_);
    if (has_last_seq_ && seq > last_seq_ + 1) {
      dropped_ += (seq - last_seq_ - 1);
    }
    has_last_seq_ = true;
    last_seq_ = seq;
    transport_ms_.push_back(transport_ms);
    infer_ms_.push_back(infer_ms);
  }

  auto out = std::make_unique<vira_msgs::msg::DetectionArray>();
  out->header.stamp = msg->header.stamp;
  out->header.frame_id = base_frame;
  out->frame_seq = seq;
  out->capture_steady_ns = t_pub_ns;
  out->transport_ms = static_cast<float>(transport_ms);
  out->infer_ms = static_cast<float>(infer_ms);
  out->e2e_ms = static_cast<float>(static_cast<double>(t_inf1 - t_pub_ns) / 1e6);
  out->image_width = msg->width;
  out->image_height = msg->height;
  out->detections.reserve(dets.size());
  for (const auto& d : dets) {
    vira_msgs::msg::Detection2D m;
    m.class_id = d.class_id;
    m.class_name = d.class_name();
    m.score = d.score;
    m.x1 = d.x1;
    m.y1 = d.y1;
    m.x2 = d.x2;
    m.y2 = d.y2;
    out->detections.push_back(std::move(m));
  }
  pub_->publish(std::move(out));
}

void YoloDetectorNode::print_summary() {
  std::lock_guard<std::mutex> lk(stats_mtx_);
  if (summary_printed_) return;
  summary_printed_ = true;
  const auto tr = compute_stats(transport_ms_);
  const auto inf = compute_stats(infer_ms_);
  const uint64_t rcv = received_.load();
  const uint64_t tot = rcv + dropped_;
  const double drop_pct = (tot > 0) ? (100.0 * static_cast<double>(dropped_) / tot) : 0.0;
  std::printf(
      "[DETECTOR_SUMMARY] backend=%s recv=%llu drop=%llu drop_pct=%.2f%% "
      "transport_ms(mean=%.4f p50=%.4f p95=%.4f p99=%.4f max=%.4f) "
      "infer_ms(mean=%.3f p50=%.3f p95=%.3f)\n",
      backend_->name().c_str(),
      static_cast<unsigned long long>(rcv),
      static_cast<unsigned long long>(dropped_),
      drop_pct,
      tr.mean, tr.p50, tr.p95, tr.p99, tr.max,
      inf.mean, inf.p50, inf.p95);
  std::fflush(stdout);
}

}  // namespace vira

RCLCPP_COMPONENTS_REGISTER_NODE(vira::YoloDetectorNode)
