#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "vira_perception_cpp/nodes.hpp"

int main(int argc, char** argv) {
  std::string role = "all";
  bool intra = true;
  std::string qos = "latest";
  std::string backend = "stub";
  std::string model;
  std::string img_dir;
  int resize_w = 0;
  int resize_h = 0;
  double fps = 30.0;
  int frames = 120;
  double sim_infer_ms = 0.0;
  double dur = 20.0;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto nx = [&]() -> std::string {
      if (i + 1 < argc) return argv[++i];
      return "";
    };
    if (a == "--role") role = nx();
    else if (a == "--intra") intra = (std::atoi(nx().c_str()) != 0);
    else if (a == "--qos") qos = nx();
    else if (a == "--backend") backend = nx();
    else if (a == "--model") model = nx();
    else if (a == "--img-dir") img_dir = nx();
    else if (a == "--resize-w") resize_w = std::atoi(nx().c_str());
    else if (a == "--resize-h") resize_h = std::atoi(nx().c_str());
    else if (a == "--fps") fps = std::atof(nx().c_str());
    else if (a == "--frames") frames = std::atoi(nx().c_str());
    else if (a == "--sim-infer-ms") sim_infer_ms = std::atof(nx().c_str());
    else if (a == "--dur") dur = std::atof(nx().c_str());
  }

  rclcpp::init(argc, argv);

  rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions{}, 4);
  std::shared_ptr<vira::ImageSourceNode> src;
  std::shared_ptr<vira::YoloDetectorNode> det;
  std::shared_ptr<vira::ComplianceControlNode> ctrl;

  if (role == "all" || role == "consumer" || role == "detector") {
    rclcpp::NodeOptions opts;
    opts.use_intra_process_comms(intra);
    opts.append_parameter_override("backend", backend);
    opts.append_parameter_override("model_path", model);
    opts.append_parameter_override("qos_policy", qos);
    opts.append_parameter_override("sim_infer_ms", sim_infer_ms);
    det = std::make_shared<vira::YoloDetectorNode>(opts);
    exec.add_node(det);
  }

  if (role == "all" || role == "consumer" || role == "control") {
    rclcpp::NodeOptions opts;
    opts.use_intra_process_comms(intra);
    opts.append_parameter_override("qos_policy", qos);
    ctrl = std::make_shared<vira::ComplianceControlNode>(opts);
    exec.add_node(ctrl);
  }

  if (role == "all" || role == "source") {
    rclcpp::NodeOptions opts;
    opts.use_intra_process_comms(intra);
    opts.append_parameter_override("img_dir", img_dir);
    opts.append_parameter_override("resize_w", resize_w);
    opts.append_parameter_override("resize_h", resize_h);
    opts.append_parameter_override("fps", fps);
    opts.append_parameter_override("max_frames", frames);
    opts.append_parameter_override("qos_policy", qos);
    opts.append_parameter_override("start_delay_ms", role == "all" ? 400 : 100);
    src = std::make_shared<vira::ImageSourceNode>(opts);
    exec.add_node(src);
  }

  const auto t_start = std::chrono::steady_clock::now();
  std::thread spin_thread([&]() { exec.spin(); });

  while (rclcpp::ok()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    if (elapsed >= dur) break;
    if (role == "all" && src && src->done()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(400));
      break;
    }
    if (role == "source" && src && src->done()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      break;
    }
  }

  exec.cancel();
  if (spin_thread.joinable()) spin_thread.join();

  if (det) det->print_summary();
  if (ctrl) ctrl->print_summary();

  rclcpp::shutdown();
  return 0;
}
