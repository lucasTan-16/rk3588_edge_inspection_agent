#include <gtest/gtest.h>

#include "vira_perception_cpp/types.hpp"

using namespace vira;

TEST(ViraPerceptionTest, LetterboxAndUnmapRoundtrip) {
  cv::Mat img(1080, 1920, CV_8UC3, cv::Scalar(10, 20, 30));
  LetterboxMeta meta;
  cv::Mat lb = letterbox_rgb(img, 640, 640, meta);
  EXPECT_EQ(lb.cols, 640);
  EXPECT_EQ(lb.rows, 640);
  EXPECT_NEAR(meta.scale, 1.0f / 3.0f, 1e-5f);
  EXPECT_NEAR(meta.pad_x, 0.0f, 1e-4f);
  EXPECT_NEAR(meta.pad_y, 140.0f, 1e-4f);

  float x1 = 100.0f, y1 = 200.0f, x2 = 400.0f, y2 = 440.0f;
  unmap_box(x1, y1, x2, y2, meta);
  EXPECT_NEAR(x1, 300.0f, 0.5f);
  EXPECT_NEAR(y1, 180.0f, 0.5f);
  EXPECT_NEAR(x2, 1200.0f, 0.5f);
  EXPECT_NEAR(y2, 900.0f, 0.5f);
}

TEST(ViraPerceptionTest, NmsPerClassKeepsDistinctClasses) {
  std::vector<Detection> dets = {
      {0, 0.9f, 10, 10, 100, 100},
      {0, 0.7f, 12, 12, 102, 102},
      {1, 0.8f, 10, 10, 100, 100},
  };
  auto kept = nms_per_class(dets, 0.45f);
  ASSERT_EQ(kept.size(), 2u);
  EXPECT_EQ(kept[0].class_id, 0);
  EXPECT_EQ(kept[1].class_id, 1);
}

TEST(ViraPerceptionTest, ComplianceRulesAndVisualServo) {
  // Compliant person wearing helmet
  auto ok = evaluate_ppe_compliance({
      {0, 0.9f, 100, 100, 220, 400},
      {1, 0.85f, 125, 95, 195, 165},
  });
  EXPECT_TRUE(ok.compliant);
  EXPECT_EQ(ok.person_count, 1u);
  EXPECT_EQ(ok.missing_helmet_count, 0u);
  EXPECT_EQ(ok.action, "CRUISE");
  auto tw_ok = compute_visual_servo_twist(ok, 640);
  EXPECT_GT(tw_ok.linear_x, 0.0);
  EXPECT_DOUBLE_EQ(tw_ok.angular_z, 0.0);

  // Two persons, one missing helmet on the right side
  auto alert = evaluate_ppe_compliance({
      {0, 0.9f, 50, 100, 150, 380},
      {1, 0.8f, 70, 95, 130, 150},
      {0, 0.88f, 450, 100, 590, 400},
  });
  EXPECT_FALSE(alert.compliant);
  EXPECT_EQ(alert.person_count, 2u);
  EXPECT_EQ(alert.missing_helmet_count, 1u);
  EXPECT_EQ(alert.action, "STOP_AND_ALERT");
  auto tw_alert = compute_visual_servo_twist(alert, 640);
  EXPECT_DOUBLE_EQ(tw_alert.linear_x, 0.0);
  EXPECT_LT(tw_alert.angular_z, 0.0);  // target on right -> turn right (negative yaw)
}

TEST(ViraPerceptionTest, FrameIdPackAndParse) {
  const std::string packed = pack_frame_id("camera_link", 42);
  std::string base;
  uint64_t seq = 0;
  EXPECT_TRUE(parse_frame_id(packed, base, seq));
  EXPECT_EQ(base, "camera_link");
  EXPECT_EQ(seq, 42u);
}
