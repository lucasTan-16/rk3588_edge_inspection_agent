#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace vira {

inline constexpr int kNumClasses = 6;
inline constexpr std::array<const char*, kNumClasses> kPpeClassNames = {
    "Person", "helmet", "gloves", "vest", "boots", "goggles"};

struct Detection {
  int class_id{0};
  float score{0.0f};
  float x1{0.0f};
  float y1{0.0f};
  float x2{0.0f};
  float y2{0.0f};

  std::string class_name() const {
    if (class_id >= 0 && class_id < kNumClasses) {
      return kPpeClassNames[static_cast<std::size_t>(class_id)];
    }
    return "cls_" + std::to_string(class_id);
  }
};

struct LetterboxMeta {
  int orig_w{0};
  int orig_h{0};
  int dst_w{640};
  int dst_h{640};
  float scale{1.0f};
  float pad_x{0.0f};
  float pad_y{0.0f};
};

struct ComplianceResult {
  bool compliant{true};
  uint32_t person_count{0};
  uint32_t missing_helmet_count{0};
  bool has_target_person{false};
  float target_cx{0.0f};
  std::string action{"CRUISE"};
  std::string summary{"No person detected"};
};

struct TwistCmd {
  double linear_x{0.0};
  double angular_z{0.0};
};

inline std::string pack_frame_id(const std::string& base_frame, uint64_t seq) {
  return base_frame + "#" + std::to_string(seq);
}

inline bool parse_frame_id(
    const std::string& packed, std::string& base_frame, uint64_t& seq) {
  const auto pos = packed.rfind('#');
  if (pos == std::string::npos || pos + 1 >= packed.size()) {
    base_frame = packed;
    seq = 0;
    return false;
  }
  base_frame = packed.substr(0, pos);
  try {
    seq = std::stoull(packed.substr(pos + 1));
    return true;
  } catch (...) {
    seq = 0;
    return false;
  }
}

inline cv::Mat letterbox_rgb(
    const cv::Mat& src_rgb, int dst_w, int dst_h, LetterboxMeta& meta,
    uint8_t pad_val = 114) {
  meta.orig_w = src_rgb.cols;
  meta.orig_h = src_rgb.rows;
  meta.dst_w = dst_w;
  meta.dst_h = dst_h;
  const float r = std::min(
      static_cast<float>(dst_w) / static_cast<float>(src_rgb.cols),
      static_cast<float>(dst_h) / static_cast<float>(src_rgb.rows));
  const int new_w = std::max(1, static_cast<int>(std::round(src_rgb.cols * r)));
  const int new_h = std::max(1, static_cast<int>(std::round(src_rgb.rows * r)));
  const float dw = static_cast<float>(dst_w - new_w) * 0.5f;
  const float dh = static_cast<float>(dst_h - new_h) * 0.5f;
  meta.scale = r;
  meta.pad_x = dw;
  meta.pad_y = dh;

  cv::Mat resized;
  if (src_rgb.cols != new_w || src_rgb.rows != new_h) {
    cv::resize(src_rgb, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
  } else {
    resized = src_rgb;
  }

  cv::Mat canvas(dst_h, dst_w, src_rgb.type(), cv::Scalar(pad_val, pad_val, pad_val));
  const int top = static_cast<int>(std::floor(dh));
  const int left = static_cast<int>(std::floor(dw));
  const int copy_w = std::min(new_w, dst_w - left);
  const int copy_h = std::min(new_h, dst_h - top);
  resized(cv::Rect(0, 0, copy_w, copy_h))
      .copyTo(canvas(cv::Rect(left, top, copy_w, copy_h)));
  return canvas;
}

inline void unmap_box(
    float& x1, float& y1, float& x2, float& y2, const LetterboxMeta& meta) {
  const float inv = (meta.scale > 1e-6f) ? (1.0f / meta.scale) : 1.0f;
  x1 = std::clamp((x1 - meta.pad_x) * inv, 0.0f, static_cast<float>(meta.orig_w));
  y1 = std::clamp((y1 - meta.pad_y) * inv, 0.0f, static_cast<float>(meta.orig_h));
  x2 = std::clamp((x2 - meta.pad_x) * inv, 0.0f, static_cast<float>(meta.orig_w));
  y2 = std::clamp((y2 - meta.pad_y) * inv, 0.0f, static_cast<float>(meta.orig_h));
}

inline float box_iou(const Detection& a, const Detection& b) {
  const float ix1 = std::max(a.x1, b.x1);
  const float iy1 = std::max(a.y1, b.y1);
  const float ix2 = std::min(a.x2, b.x2);
  const float iy2 = std::min(a.y2, b.y2);
  const float iw = std::max(0.0f, ix2 - ix1);
  const float ih = std::max(0.0f, iy2 - iy1);
  const float inter = iw * ih;
  const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
  const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
  const float uni = area_a + area_b - inter;
  return (uni > 1e-6f) ? (inter / uni) : 0.0f;
}

inline std::vector<Detection> nms_per_class(
    std::vector<Detection> dets, float iou_thresh = 0.45f, std::size_t max_out = 300) {
  std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) {
    return a.score > b.score;
  });
  std::vector<Detection> kept;
  kept.reserve(std::min(dets.size(), max_out));
  std::vector<uint8_t> suppressed(dets.size(), 0);
  for (std::size_t i = 0; i < dets.size(); ++i) {
    if (suppressed[i]) continue;
    kept.push_back(dets[i]);
    if (kept.size() >= max_out) break;
    for (std::size_t j = i + 1; j < dets.size(); ++j) {
      if (suppressed[j] || dets[j].class_id != dets[i].class_id) continue;
      if (box_iou(dets[i], dets[j]) > iou_thresh) {
        suppressed[j] = 1;
      }
    }
  }
  return kept;
}

inline ComplianceResult evaluate_ppe_compliance(
    const std::vector<Detection>& dets, float min_person_score = 0.25f,
    float min_helmet_score = 0.25f) {
  ComplianceResult res;
  std::vector<const Detection*> persons;
  std::vector<const Detection*> helmets;
  for (const auto& d : dets) {
    if (d.class_id == 0 && d.score >= min_person_score) {
      persons.push_back(&d);
    } else if (d.class_id == 1 && d.score >= min_helmet_score) {
      helmets.push_back(&d);
    }
  }

  res.person_count = static_cast<uint32_t>(persons.size());
  if (persons.empty()) {
    res.compliant = true;
    res.action = "CRUISE";
    res.summary = "No person detected";
    return res;
  }

  const Detection* first_missing = nullptr;
  for (const auto* p : persons) {
    const float head_y2 = p->y1 + 0.45f * (p->y2 - p->y1);
    bool has_helmet = false;
    for (const auto* h : helmets) {
      const float ix1 = std::max(p->x1, h->x1);
      const float iy1 = std::max(p->y1, h->y1);
      const float ix2 = std::min(p->x2, h->x2);
      const float iy2 = std::min(head_y2, h->y2);
      const float iw = std::max(0.0f, ix2 - ix1);
      const float ih = std::max(0.0f, iy2 - iy1);
      const float inter = iw * ih;
      const float h_area = std::max(1e-6f, (h->x2 - h->x1) * (h->y2 - h->y1));
      const float h_cx = 0.5f * (h->x1 + h->x2);
      const bool center_ok = (h_cx >= p->x1 && h_cx <= p->x2 && ih > 0.0f);
      if ((inter / h_area) >= 0.25f || center_ok) {
        has_helmet = true;
        break;
      }
    }
    if (!has_helmet) {
      ++res.missing_helmet_count;
      if (!first_missing) first_missing = p;
    }
  }

  std::ostringstream oss;
  if (res.missing_helmet_count > 0) {
    res.compliant = false;
    res.action = "STOP_AND_ALERT";
    res.has_target_person = (first_missing != nullptr);
    if (first_missing) {
      res.target_cx = 0.5f * (first_missing->x1 + first_missing->x2);
    }
    oss << "ALERT: " << res.missing_helmet_count << "/" << res.person_count
        << " person(s) missing helmet";
  } else {
    res.compliant = true;
    res.action = "CRUISE";
    oss << "OK: " << res.person_count << " person(s) compliant";
  }
  res.summary = oss.str();
  return res;
}

inline TwistCmd compute_visual_servo_twist(
    const ComplianceResult& cr, uint32_t image_width) {
  TwistCmd cmd;
  if (cr.compliant) {
    cmd.linear_x = 0.25;
    cmd.angular_z = 0.0;
    return cmd;
  }
  cmd.linear_x = 0.0;  // E-stop on PPE violation
  if (cr.has_target_person && image_width > 0) {
    const float half_w = 0.5f * static_cast<float>(image_width);
    const float norm_err = (cr.target_cx - half_w) / half_w;  // [-1, 1]
    cmd.angular_z = std::clamp(-0.8 * static_cast<double>(norm_err), -0.6, 0.6);
  }
  return cmd;
}

}  // namespace vira
