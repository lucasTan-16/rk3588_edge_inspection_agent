#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "geometry_msgs/msg/twist.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/static_transform_broadcaster.h"
#include "tf2_ros/transform_listener.h"

#include "vira_msgs/msg/detection_array.hpp"
#include "vira_msgs/msg/inspection_command.hpp"
#include "vira_perception_cpp/inference_backend.hpp"

namespace vira {

inline int64_t steady_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

inline rclcpp::QoS make_qos(const std::string& policy) {
  if (policy == "reliable") {
    return rclcpp::QoS(rclcpp::KeepLast(16)).reliable();
  }
  return rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();
}

struct LatencyStats {
  double mean{0.0};
  double p50{0.0};
  double p95{0.0};
  double p99{0.0};
  double max{0.0};
};

LatencyStats compute_stats(std::vector<double> vals);

class ImageSourceNode : public rclcpp::Node {
 public:
  explicit ImageSourceNode(const rclcpp::NodeOptions& options);
  bool done() const { return done_.load(); }
  uint64_t published_count() const { return seq_.load(); }

 private:
  void publish_static_tf();
  void on_timer();

  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_;
  std::shared_ptr<tf2_ros::StaticTransformBroadcaster> tf_broadcaster_;
  rclcpp::TimerBase::SharedPtr timer_;

  std::vector<cv::Mat> frames_;
  int resize_w_{0};
  int resize_h_{0};
  int max_frames_{200};
  double fps_{30.0};
  int start_delay_ms_{500};
  int64_t start_steady_ns_{0};
  std::atomic<uint64_t> seq_{0};
  std::atomic<bool> done_{false};
};

class YoloDetectorNode : public rclcpp::Node {
 public:
  explicit YoloDetectorNode(const rclcpp::NodeOptions& options);
  ~YoloDetectorNode() override;
  uint64_t received_count() const { return received_.load(); }
  void print_summary();

 private:
  void on_image(sensor_msgs::msg::Image::UniquePtr msg);

  std::unique_ptr<InferenceBackend> backend_;
  rclcpp::CallbackGroup::SharedPtr sub_cb_group_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_;
  rclcpp::Publisher<vira_msgs::msg::DetectionArray>::SharedPtr pub_;

  float conf_thresh_{0.25f};
  std::mutex stats_mtx_;
  std::atomic<uint64_t> received_{0};
  uint64_t dropped_{0};
  bool has_last_seq_{false};
  uint64_t last_seq_{0};
  bool summary_printed_{false};
  std::vector<double> transport_ms_;
  std::vector<double> infer_ms_;
};

class ComplianceControlNode : public rclcpp::Node {
 public:
  explicit ComplianceControlNode(const rclcpp::NodeOptions& options);
  ~ComplianceControlNode() override;
  uint64_t processed_count() const { return frames_.load(); }
  void print_summary();

 private:
  void on_detections(vira_msgs::msg::DetectionArray::UniquePtr msg);

  rclcpp::Subscription<vira_msgs::msg::DetectionArray>::SharedPtr sub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
  rclcpp::Publisher<vira_msgs::msg::InspectionCommand>::SharedPtr cmd_pub_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  std::mutex stats_mtx_;
  std::atomic<uint64_t> frames_{0};
  uint64_t compliant_frames_{0};
  uint64_t alert_frames_{0};
  uint64_t total_persons_{0};
  uint64_t total_missing_helmets_{0};
  uint64_t tf_ok_count_{0};
  bool summary_printed_{false};
  std::vector<double> e2e_ms_;
};

}  // namespace vira
