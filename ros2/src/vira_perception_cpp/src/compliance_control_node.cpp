#include "vira_perception_cpp/nodes.hpp"
#include "vira_perception_cpp/types.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "rclcpp_components/register_node_macro.hpp"
#include "tf2/exceptions.h"

namespace vira {

ComplianceControlNode::ComplianceControlNode(const rclcpp::NodeOptions& options)
    : Node("vira_compliance_control", options) {
  const auto qos_policy = declare_parameter<std::string>("qos_policy", "latest");

  tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

  cmd_vel_pub_ = create_publisher<geometry_msgs::msg::Twist>("/vira/cmd_vel", 10);
  cmd_pub_ = create_publisher<vira_msgs::msg::InspectionCommand>("/vira/inspection_cmd", 10);
  sub_ = create_subscription<vira_msgs::msg::DetectionArray>(
      "/vira/detections",
      make_qos(qos_policy),
      std::bind(&ComplianceControlNode::on_detections, this, std::placeholders::_1));

  RCLCPP_INFO(
      get_logger(), "ComplianceControlNode ready: qos=%s intra=%s",
      qos_policy.c_str(), options.use_intra_process_comms() ? "ON" : "OFF");
}

ComplianceControlNode::~ComplianceControlNode() {
  print_summary();
}

void ComplianceControlNode::on_detections(vira_msgs::msg::DetectionArray::UniquePtr msg) {
  std::vector<Detection> dets;
  dets.reserve(msg->detections.size());
  for (const auto& m : msg->detections) {
    dets.push_back(Detection{m.class_id, m.score, m.x1, m.y1, m.x2, m.y2});
  }

  const ComplianceResult cr = evaluate_ppe_compliance(dets);
  const TwistCmd tw = compute_visual_servo_twist(cr, msg->image_width);

  bool tf_ok = false;
  try {
    (void)tf_buffer_->lookupTransform("base_link", "camera_link", tf2::TimePointZero);
    tf_ok = true;
  } catch (const tf2::TransformException&) {
    tf_ok = false;
  }

  const int64_t t_done = steady_now_ns();
  const double pipeline_e2e_ms =
      static_cast<double>(t_done - msg->capture_steady_ns) / 1e6;

  geometry_msgs::msg::Twist twist_msg;
  twist_msg.linear.x = tw.linear_x;
  twist_msg.angular.z = tw.angular_z;
  cmd_vel_pub_->publish(twist_msg);

  vira_msgs::msg::InspectionCommand cmd;
  cmd.header.stamp = msg->header.stamp;
  cmd.header.frame_id = "base_link";
  cmd.frame_seq = msg->frame_seq;
  cmd.compliant = cr.compliant;
  cmd.person_count = cr.person_count;
  cmd.missing_helmet_count = cr.missing_helmet_count;
  cmd.action = cr.action;
  cmd.summary = cr.summary;
  cmd.pipeline_e2e_ms = static_cast<float>(pipeline_e2e_ms);
  cmd_pub_->publish(cmd);

  {
    std::lock_guard<std::mutex> lk(stats_mtx_);
    frames_.fetch_add(1);
    if (cr.compliant) {
      ++compliant_frames_;
    } else {
      ++alert_frames_;
    }
    total_persons_ += cr.person_count;
    total_missing_helmets_ += cr.missing_helmet_count;
    if (tf_ok) ++tf_ok_count_;
    e2e_ms_.push_back(pipeline_e2e_ms);
  }
}

void ComplianceControlNode::print_summary() {
  std::lock_guard<std::mutex> lk(stats_mtx_);
  if (summary_printed_) return;
  summary_printed_ = true;
  const auto st = compute_stats(e2e_ms_);
  std::printf(
      "[CONTROL_SUMMARY] frames=%llu compliant=%llu alert=%llu "
      "persons=%llu missing_helmets=%llu tf_ok=%llu "
      "e2e_ms(mean=%.3f p50=%.3f p95=%.3f p99=%.3f max=%.3f)\n",
      static_cast<unsigned long long>(frames_.load()),
      static_cast<unsigned long long>(compliant_frames_),
      static_cast<unsigned long long>(alert_frames_),
      static_cast<unsigned long long>(total_persons_),
      static_cast<unsigned long long>(total_missing_helmets_),
      static_cast<unsigned long long>(tf_ok_count_),
      st.mean, st.p50, st.p95, st.p99, st.max);
  std::fflush(stdout);
}

}  // namespace vira

RCLCPP_COMPONENTS_REGISTER_NODE(vira::ComplianceControlNode)
