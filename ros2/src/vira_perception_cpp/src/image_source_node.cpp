#include "vira_perception_cpp/nodes.hpp"
#include "vira_perception_cpp/types.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "rclcpp_components/register_node_macro.hpp"

namespace fs = std::filesystem;

namespace vira {

ImageSourceNode::ImageSourceNode(const rclcpp::NodeOptions& options)
    : Node("vira_image_source", options) {
  const auto img_dir = declare_parameter<std::string>("img_dir", "");
  resize_w_ = declare_parameter<int>("resize_w", 0);
  resize_h_ = declare_parameter<int>("resize_h", 0);
  fps_ = declare_parameter<double>("fps", 30.0);
  max_frames_ = declare_parameter<int>("max_frames", 200);
  start_delay_ms_ = declare_parameter<int>("start_delay_ms", 500);
  const auto qos_policy = declare_parameter<std::string>("qos_policy", "latest");

  if (!img_dir.empty() && fs::exists(img_dir)) {
    std::vector<fs::path> paths;
    for (const auto& entry : fs::directory_iterator(img_dir)) {
      if (!entry.is_regular_file()) continue;
      auto ext = entry.path().extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
      if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") {
        paths.push_back(entry.path());
      }
    }
    std::sort(paths.begin(), paths.end());
    const std::size_t limit =
        std::min(paths.size(), static_cast<std::size_t>(std::max(1, max_frames_)));
    for (std::size_t i = 0; i < limit; ++i) {
      cv::Mat bgr = cv::imread(paths[i].string(), cv::IMREAD_COLOR);
      if (bgr.empty()) continue;
      cv::Mat rgb;
      cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
      if (resize_w_ > 0 && resize_h_ > 0 &&
          (rgb.cols != resize_w_ || rgb.rows != resize_h_)) {
        cv::Mat resized;
        cv::resize(rgb, resized, cv::Size(resize_w_, resize_h_), 0, 0, cv::INTER_LINEAR);
        rgb = resized;
      }
      frames_.push_back(rgb);
    }
  }

  if (frames_.empty()) {
    const int w = (resize_w_ > 0) ? resize_w_ : 1920;
    const int h = (resize_h_ > 0) ? resize_h_ : 1080;
    cv::Mat synth(h, w, CV_8UC3, cv::Scalar(48, 64, 96));
    cv::rectangle(synth, cv::Rect(w / 3, h / 4, w / 6, h / 2), cv::Scalar(220, 180, 90), -1);
    frames_.push_back(synth);
  }

  tf_broadcaster_ = std::make_shared<tf2_ros::StaticTransformBroadcaster>(this);
  publish_static_tf();

  pub_ = create_publisher<sensor_msgs::msg::Image>("/vira/image_raw", make_qos(qos_policy));
  start_steady_ns_ = steady_now_ns() + static_cast<int64_t>(start_delay_ms_) * 1000000LL;

  const auto period_ns = static_cast<int64_t>(1e9 / std::max(1.0, fps_));
  timer_ = create_wall_timer(
      std::chrono::nanoseconds(period_ns),
      std::bind(&ImageSourceNode::on_timer, this));

  RCLCPP_INFO(
      get_logger(),
      "ImageSourceNode ready: frames=%zu size=%dx%d fps=%.1f qos=%s intra=%s",
      frames_.size(), frames_[0].cols, frames_[0].rows, fps_, qos_policy.c_str(),
      options.use_intra_process_comms() ? "ON" : "OFF");
}

void ImageSourceNode::publish_static_tf() {
  geometry_msgs::msg::TransformStamped t;
  t.header.stamp = now();
  t.header.frame_id = "base_link";
  t.child_frame_id = "camera_link";
  t.transform.translation.x = 0.18;
  t.transform.translation.y = 0.0;
  t.transform.translation.z = 0.35;
  t.transform.rotation.x = 0.0;
  t.transform.rotation.y = 0.0;
  t.transform.rotation.z = 0.0;
  t.transform.rotation.w = 1.0;
  tf_broadcaster_->sendTransform(t);
}

void ImageSourceNode::on_timer() {
  const int64_t t_now = steady_now_ns();
  if (t_now < start_steady_ns_) {
    return;
  }
  const uint64_t s = seq_.load();
  if (static_cast<int64_t>(s) >= max_frames_) {
    done_.store(true);
    timer_->cancel();
    std::printf("[SOURCE_DONE] published=%llu\n", static_cast<unsigned long long>(s));
    std::fflush(stdout);
    return;
  }

  const cv::Mat& frame = frames_[s % frames_.size()];
  auto msg = std::make_unique<sensor_msgs::msg::Image>();
  msg->header.stamp.sec = static_cast<int32_t>(t_now / 1000000000LL);
  msg->header.stamp.nanosec = static_cast<uint32_t>(t_now % 1000000000LL);
  msg->header.frame_id = pack_frame_id("camera_link", s);
  msg->height = static_cast<uint32_t>(frame.rows);
  msg->width = static_cast<uint32_t>(frame.cols);
  msg->encoding = "rgb8";
  msg->is_bigendian = 0;
  msg->step = static_cast<uint32_t>(frame.cols * 3);
  const std::size_t nbytes = static_cast<std::size_t>(msg->step) * msg->height;
  msg->data.resize(nbytes);
  std::memcpy(msg->data.data(), frame.data, nbytes);

  if (s < 3) {
    std::printf(
        "[PUB_PTR] seq=%llu addr=%p bytes=%zu\n",
        static_cast<unsigned long long>(s),
        static_cast<const void*>(msg.get()),
        nbytes);
    std::fflush(stdout);
  }

  pub_->publish(std::move(msg));
  seq_.fetch_add(1);
}

}  // namespace vira

RCLCPP_COMPONENTS_REGISTER_NODE(vira::ImageSourceNode)
