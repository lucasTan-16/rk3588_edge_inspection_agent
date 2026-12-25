#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dirent.h>
#include <fstream>
#include <mutex>
#include <numeric>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <thread>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#include "stb_image.h"

#include "dma_alloc.h"
#include "im2d.h"
#include "im2d_buffer.h"
#include "rga.h"
#include "rknn_api.h"

using clk = std::chrono::steady_clock;
static inline double now_ms() {
  return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static const char* fmt_str(rknn_tensor_format f) {
  switch (f) {
    case RKNN_TENSOR_NCHW: return "NCHW";
    case RKNN_TENSOR_NHWC: return "NHWC";
    case RKNN_TENSOR_NC1HWC2: return "NC1HWC2";
    default: return "UNDEF";
  }
}

static const char* type_str(rknn_tensor_type t) {
  switch (t) {
    case RKNN_TENSOR_FLOAT32: return "FP32";
    case RKNN_TENSOR_FLOAT16: return "FP16";
    case RKNN_TENSOR_INT8: return "INT8";
    case RKNN_TENSOR_UINT8: return "UINT8";
    case RKNN_TENSOR_INT16: return "INT16";
    case RKNN_TENSOR_UINT16: return "UINT16";
    case RKNN_TENSOR_INT32: return "INT32";
    default: return "OTHER";
  }
}

static int count_open_fds() {
  DIR* d = opendir("/proc/self/fd");
  if (!d) return -1;
  int cnt = 0;
  while (readdir(d)) cnt++;
  closedir(d);
  return std::max(0, cnt - 3);
}

static void pin_current_thread(int cpu_id) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu_id, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static long read_mem_avail_kb() {
  FILE* fp = std::fopen("/proc/meminfo", "r");
  long avail = -1;
  if (fp) {
    char line[256];
    while (std::fgets(line, sizeof(line), fp)) {
      if (!std::strncmp(line, "MemAvailable:", 13)) {
        std::sscanf(line + 13, "%ld", &avail);
        break;
      }
    }
    std::fclose(fp);
  }
  return avail;
}

static long read_vmrss_kb() {
  FILE* fp = std::fopen("/proc/self/status", "r");
  long vmrss = -1;
  if (fp) {
    char line[256];
    while (std::fgets(line, sizeof(line), fp)) {
      if (!std::strncmp(line, "VmRSS:", 6)) {
        std::sscanf(line + 6, "%ld", &vmrss);
        break;
      }
    }
    std::fclose(fp);
  }
  return vmrss;
}

static double read_soc_temp_c() {
  FILE* fp = std::fopen("/sys/class/thermal/thermal_zone0/temp", "r");
  long t = 0;
  if (fp) {
    if (std::fscanf(fp, "%ld", &t) != 1) t = 0;
    std::fclose(fp);
  }
  return t / 1000.0;
}

static void print_mem_and_fd(const char* tag) {
  FILE* fp = std::fopen("/proc/self/status", "r");
  long vmrss = -1, vmhwm = -1;
  if (fp) {
    char line[256];
    while (std::fgets(line, sizeof(line), fp)) {
      if (!std::strncmp(line, "VmRSS:", 6)) std::sscanf(line + 6, "%ld", &vmrss);
      else if (!std::strncmp(line, "VmHWM:", 6)) std::sscanf(line + 6, "%ld", &vmhwm);
    }
    std::fclose(fp);
  }
  std::printf("[SYS:%s] VmRSS=%ld kB (%.2f MiB) | VmHWM=%ld kB (%.2f MiB) | open_fds=%d\n",
              tag, vmrss, vmrss / 1024.0, vmhwm, vmhwm / 1024.0, count_open_fds());
}

struct Stat {
  double mean = 0, p50 = 0, p95 = 0, p99 = 0, mn = 0, mx = 0;
};

static Stat calc_stat(std::vector<double> v) {
  Stat s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  s.mn = v.front();
  s.mx = v.back();
  s.mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();
  auto pct = [&](double p) {
    double idx = (v.size() - 1) * p;
    size_t lo = (size_t)std::floor(idx), hi = (size_t)std::ceil(idx);
    double w = idx - lo;
    return v[lo] * (1.0 - w) + v[hi] * w;
  };
  s.p50 = pct(0.50);
  s.p95 = pct(0.95);
  s.p99 = pct(0.99);
  return s;
}

static void print_stat(const char* name, const std::vector<double>& v) {
  Stat s = calc_stat(v);
  std::printf("  %-14s mean=%8.3f ms | P50=%8.3f | P95=%8.3f | P99=%8.3f | min=%7.3f | max=%7.3f\n",
              name, s.mean, s.p50, s.p95, s.p99, s.mn, s.mx);
}

static std::vector<std::string> list_images_sorted(const std::string& dir) {
  std::vector<std::string> out;
  DIR* d = opendir(dir.c_str());
  if (!d) return out;
  while (struct dirent* e = readdir(d)) {
    std::string fn = e->d_name;
    if (fn.size() < 5) continue;
    std::string low = fn;
    std::transform(low.begin(), low.end(), low.begin(), ::tolower);
    if (low.rfind(".jpg") == low.size() - 4 ||
        low.rfind(".jpeg") == low.size() - 5 ||
        low.rfind(".png") == low.size() - 4) {
      out.push_back(dir + "/" + fn);
    }
  }
  closedir(d);
  std::sort(out.begin(), out.end());
  return out;
}

static bool load_npy_u8_hwc3(const std::string& path, std::vector<uint8_t>& data, int& H, int& W) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  char magic[6];
  f.read(magic, 6);
  if (std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
  uint8_t major = 0, minor = 0;
  f.read(reinterpret_cast<char*>(&major), 1);
  f.read(reinterpret_cast<char*>(&minor), 1);
  uint32_t hlen = 0;
  if (major == 1) {
    uint16_t l16 = 0;
    f.read(reinterpret_cast<char*>(&l16), 2);
    hlen = l16;
  } else {
    f.read(reinterpret_cast<char*>(&hlen), 4);
  }
  std::string hdr(hlen, '\0');
  f.read(&hdr[0], hlen);
  size_t p = hdr.find('(');
  size_t q = hdr.find(')', p);
  if (p == std::string::npos || q == std::string::npos) return false;
  int c = 0;
  if (std::sscanf(hdr.c_str() + p + 1, "%d, %d, %d", &H, &W, &c) != 3 || c != 3) return false;
  data.resize((size_t)H * W * 3);
  f.read(reinterpret_cast<char*>(data.data()), data.size());
  return f.good();
}

static void cpu_letterbox_rgb(const uint8_t* src, int sw, int sh,
                              uint8_t* dst, int dw, int dh, uint8_t pad = 114) {
  const size_t dsz = (size_t)dw * dh * 3;
  std::memset(dst, pad, dsz);
  double scale = std::min((double)dw / sw, (double)dh / sh);
  int nw = (int)std::lround(sw * scale);
  int nh = (int)std::lround(sh * scale);
  int padx = (dw - nw) / 2;
  int pady = (dh - nh) / 2;
  for (int y = 0; y < nh; ++y) {
    float sy = (float)((y + 0.5) / scale - 0.5);
    if (sy < 0.f) sy = 0.f;
    int y0 = (int)sy;
    int y1 = std::min(y0 + 1, sh - 1);
    float wy = sy - y0;
    float wy0 = 1.0f - wy;
    const uint8_t* r0 = src + (size_t)y0 * sw * 3;
    const uint8_t* r1 = src + (size_t)y1 * sw * 3;
    uint8_t* drow = dst + (size_t)((y + pady) * dw + padx) * 3;
    for (int x = 0; x < nw; ++x) {
      float sx = (float)((x + 0.5) / scale - 0.5);
      if (sx < 0.f) sx = 0.f;
      int x0 = (int)sx;
      int x1 = std::min(x0 + 1, sw - 1);
      float wx = sx - x0;
      float wx0 = 1.0f - wx;
      const uint8_t* p00 = r0 + x0 * 3;
      const uint8_t* p01 = r0 + x1 * 3;
      const uint8_t* p10 = r1 + x0 * 3;
      const uint8_t* p11 = r1 + x1 * 3;
      for (int c = 0; c < 3; ++c) {
        float v = (p00[c] * wx0 + p01[c] * wx) * wy0 +
                  (p10[c] * wx0 + p11[c] * wx) * wy;
        int iv = (int)std::lround(v);
        drow[x * 3 + c] = (uint8_t)(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
      }
    }
  }
}

struct Box {
  float x1, y1, x2, y2, score;
  int cls;
};

static float box_iou(const Box& a, const Box& b) {
  float x1 = std::max(a.x1, b.x1), y1 = std::max(a.y1, b.y1);
  float x2 = std::min(a.x2, b.x2), y2 = std::min(a.y2, b.y2);
  float w = std::max(0.f, x2 - x1), h = std::max(0.f, y2 - y1);
  float inter = w * h;
  float a1 = (a.x2 - a.x1) * (a.y2 - a.y1);
  float a2 = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / (a1 + a2 - inter + 1e-9f);
}

static std::vector<Box> nms_per_class(const std::vector<Box>& cands,
                                      float iou_thres = 0.7f, int max_det = 300) {
  if (cands.empty()) return {};
  std::vector<int> classes;
  classes.reserve(cands.size());
  for (const auto& b : cands) classes.push_back(b.cls);
  std::sort(classes.begin(), classes.end());
  classes.erase(std::unique(classes.begin(), classes.end()), classes.end());

  std::vector<Box> keep;
  keep.reserve(std::min((size_t)max_det, cands.size()));
  for (int cls : classes) {
    std::vector<size_t> order;
    for (size_t i = 0; i < cands.size(); ++i)
      if (cands[i].cls == cls) order.push_back(i);
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return cands[a].score > cands[b].score; });
    std::vector<uint8_t> dead(order.size(), 0);
    for (size_t i = 0; i < order.size(); ++i) {
      if (dead[i]) continue;
      keep.push_back(cands[order[i]]);
      if ((int)keep.size() >= max_det) return keep;
      for (size_t j = i + 1; j < order.size(); ++j) {
        if (dead[j]) continue;
        if (box_iou(cands[order[i]], cands[order[j]]) > iou_thres) dead[j] = 1;
      }
    }
  }
  return keep;
}

static void print_boxes(const char* tag, const std::vector<Box>& boxes) {
  std::printf("%s: %zu boxes\n", tag, boxes.size());
  for (size_t i = 0; i < boxes.size(); ++i) {
    std::printf("  [%zu] cls=%d score=%.6f xyxy=(%.3f, %.3f, %.3f, %.3f)\n",
                i, boxes[i].cls, boxes[i].score,
                boxes[i].x1, boxes[i].y1, boxes[i].x2, boxes[i].y2);
  }
}

static std::vector<Box> sort_boxes_canonical(std::vector<Box> v) {
  std::sort(v.begin(), v.end(), [](const Box& a, const Box& b) {
    if (a.cls != b.cls) return a.cls < b.cls;
    return a.score > b.score;
  });
  return v;
}

struct AgreementStats {
  size_t total_a = 0, total_b = 0;
  size_t matched_a2b = 0, matched_b2a = 0;
  double iou_sum = 0.0;
  size_t iou_cnt = 0;
  size_t zero_a = 0, zero_b = 0;
  std::vector<double> cnts_a, cnts_b;

  void add_frame(const std::vector<Box>& A, const std::vector<Box>& B, float iou_thr = 0.75f) {
    total_a += A.size();
    total_b += B.size();
    if (A.empty()) zero_a++;
    if (B.empty()) zero_b++;
    cnts_a.push_back((double)A.size());
    cnts_b.push_back((double)B.size());

    std::vector<uint8_t> used_b(B.size(), 0);
    for (const auto& ba : A) {
      float best = 0.f; int bi = -1;
      for (size_t j = 0; j < B.size(); ++j) {
        if (used_b[j] || B[j].cls != ba.cls) continue;
        float v = box_iou(ba, B[j]);
        if (v > best) { best = v; bi = (int)j; }
      }
      if (bi >= 0 && best >= iou_thr) {
        used_b[bi] = 1;
        matched_a2b++;
        iou_sum += best;
        iou_cnt++;
      }
    }
    std::vector<uint8_t> used_a(A.size(), 0);
    for (const auto& bb : B) {
      float best = 0.f; int ai = -1;
      for (size_t i = 0; i < A.size(); ++i) {
        if (used_a[i] || A[i].cls != bb.cls) continue;
        float v = box_iou(A[i], bb);
        if (v > best) { best = v; ai = (int)i; }
      }
      if (ai >= 0 && best >= iou_thr) {
        used_a[ai] = 1;
        matched_b2a++;
      }
    }
  }

  void print(const char* label) const {
    Stat sa = calc_stat(cnts_a);
    Stat sb = calc_stat(cnts_b);
    double r_ab = total_a ? 100.0 * matched_a2b / total_a : 100.0;
    double r_ba = total_b ? 100.0 * matched_b2a / total_b : 100.0;
    double miou = iou_cnt ? iou_sum / iou_cnt : 0.0;
    std::printf("[%s] Frames=%zu | A_boxes=%zu (min=%.0f P50=%.0f max=%.0f zero=%zu) | B_boxes=%zu (min=%.0f P50=%.0f max=%.0f zero=%zu)\n",
                label, cnts_a.size(), total_a, sa.mn, sa.p50, sa.mx, zero_a,
                total_b, sb.mn, sb.p50, sb.mx, zero_b);
    std::printf("  Match(IoU>=0.75, same cls): A->B = %zu/%zu (%.2f%%) | B->A = %zu/%zu (%.2f%%) | mean_IoU = %.4f\n",
                matched_a2b, total_a, r_ab, matched_b2a, total_b, r_ba, miou);
  }
};

struct OutLayout {
  rknn_tensor_format fmt;
  int n, c, h, w;
  int w_stride;
  int c2;
  int zp;
  float scale;
  bool is_native_nc1hwc2 = false;
  rknn_tensor_attr bound_attr;
};

static inline int8_t read_i8(const int8_t* ptr, const OutLayout& L, int ch, int y, int x) {
  if (L.fmt == RKNN_TENSOR_NCHW) {
    int ws = (L.w_stride > 0) ? L.w_stride : L.w;
    return ptr[(size_t)ch * L.h * ws + (size_t)y * ws + x];
  } else if (L.fmt == RKNN_TENSOR_NHWC) {
    int ws = (L.w_stride > 0) ? L.w_stride : L.w;
    return ptr[((size_t)y * ws + x) * L.c + ch];
  } else if (L.fmt == RKNN_TENSOR_NC1HWC2) {
    int c1 = ch / L.c2;
    int c2i = ch % L.c2;
    int ws = (L.w_stride > 0) ? L.w_stride : L.w;
    return ptr[(((size_t)c1 * L.h + y) * ws + x) * L.c2 + c2i];
  }
  return 0;
}

static std::vector<Box> post_full_float(const float* const outs[9],
                                        const rknn_tensor_attr attrs[9],
                                        int img_w, int img_h,
                                        float conf_thres = 0.25f,
                                        float iou_thres = 0.7f,
                                        int max_det = 300) {
  std::vector<Box> cands;
  cands.reserve(128);
  for (int h = 0; h < 3; ++h) {
    const rknn_tensor_attr& battr = attrs[h * 3];
    const rknn_tensor_attr& cattr = attrs[h * 3 + 1];
    int bc = (int)battr.dims[1], gh = (int)battr.dims[2], gw = (int)battr.dims[3];
    int nc = (int)cattr.dims[1];
    int mc = bc / 4;
    int hw = gh * gw;
    float stride_x = (float)(img_w / gw);
    float stride_y = (float)(img_h / gh);
    const float* bp = outs[h * 3];
    const float* cp = outs[h * 3 + 1];

    std::vector<float> decoded((size_t)4 * hw);
    std::vector<float> exps(mc);
    for (int y = 0; y < gh; ++y) {
      for (int x = 0; x < gw; ++x) {
        int idx = y * gw + x;
        for (int k = 0; k < 4; ++k) {
          float mx = -1e30f;
          for (int m = 0; m < mc; ++m) {
            float val = bp[(size_t)(k * mc + m) * hw + idx];
            if (val > mx) mx = val;
          }
          float sum = 0.f;
          for (int m = 0; m < mc; ++m) {
            float e = std::exp(bp[(size_t)(k * mc + m) * hw + idx] - mx);
            exps[m] = e;
            sum += e;
          }
          float acc = 0.f;
          for (int m = 0; m < mc; ++m) acc += (exps[m] / sum) * m;
          decoded[(size_t)k * hw + idx] = acc;
        }
      }
    }

    for (int y = 0; y < gh; ++y) {
      for (int x = 0; x < gw; ++x) {
        int idx = y * gw + x;
        for (int c = 0; c < nc; ++c) {
          float s = cp[(size_t)c * hw + idx];
          if (s > conf_thres) {
            float x1 = (x + 0.5f - decoded[(size_t)0 * hw + idx]) * stride_x;
            float y1 = (y + 0.5f - decoded[(size_t)1 * hw + idx]) * stride_y;
            float x2 = (x + 0.5f + decoded[(size_t)2 * hw + idx]) * stride_x;
            float y2 = (y + 0.5f + decoded[(size_t)3 * hw + idx]) * stride_y;
            cands.push_back(Box{x1, y1, x2, y2, s, c});
          }
        }
      }
    }
  }
  return nms_per_class(cands, iou_thres, max_det);
}

static std::vector<Box> post_int8_lazy(const int8_t* const outs[9],
                                       const OutLayout layouts[9],
                                       int img_w, int img_h,
                                       float conf_thres = 0.25f,
                                       float iou_thres = 0.7f,
                                       int max_det = 300) {
  std::vector<Box> cands;
  cands.reserve(64);
  for (int h = 0; h < 3; ++h) {
    const OutLayout& BL = layouts[h * 3];
    const OutLayout& CL = layouts[h * 3 + 1];
    const int gh = CL.h, gw = CL.w, nc = CL.c;
    const int mc = BL.c / 4;
    const float stride_x = (float)(img_w / gw);
    const float stride_y = (float)(img_h / gh);
    const int8_t* bp = outs[h * 3];
    const int8_t* cp = outs[h * 3 + 1];

    int q_thr_raw = (int)std::floor(conf_thres / CL.scale + CL.zp) - 1;
    int8_t q_thr = (int8_t)std::max(-128, std::min(127, q_thr_raw));

    auto decode_one_anchor = [&](int y, int x, float out_xyxy[4]) {
      float dist[4];
      float exps[32];
      for (int k = 0; k < 4; ++k) {
        int8_t qvals[32];
        int8_t qmax = -128;
        for (int m = 0; m < mc; ++m) {
          int8_t q = read_i8(bp, BL, k * mc + m, y, x);
          qvals[m] = q;
          if (q > qmax) qmax = q;
        }
        float sum = 0.f;
        for (int m = 0; m < mc; ++m) {
          float e = std::exp((float)(qvals[m] - qmax) * BL.scale);
          exps[m] = e;
          sum += e;
        }
        float acc = 0.f;
        for (int m = 0; m < mc; ++m) acc += (exps[m] / sum) * m;
        dist[k] = acc;
      }
      out_xyxy[0] = (x + 0.5f - dist[0]) * stride_x;
      out_xyxy[1] = (y + 0.5f - dist[1]) * stride_y;
      out_xyxy[2] = (x + 0.5f + dist[2]) * stride_x;
      out_xyxy[3] = (y + 0.5f + dist[3]) * stride_y;
    };

    if (CL.fmt == RKNN_TENSOR_NCHW) {
      int ws_c = (CL.w_stride > 0) ? CL.w_stride : gw;
      size_t plane_c = (size_t)gh * ws_c;
      for (int c = 0; c < nc; ++c) {
        const int8_t* cplane = cp + (size_t)c * plane_c;
        for (int y = 0; y < gh; ++y) {
          const int8_t* crow = cplane + (size_t)y * ws_c;
          for (int x = 0; x < gw; ++x) {
            int8_t q = crow[x];
            if (q <= q_thr) continue;
            float s = ((float)q - CL.zp) * CL.scale;
            if (s <= conf_thres) continue;
            float xyxy[4];
            decode_one_anchor(y, x, xyxy);
            cands.push_back(Box{xyxy[0], xyxy[1], xyxy[2], xyxy[3], s, c});
          }
        }
      }
    } else if (CL.fmt == RKNN_TENSOR_NHWC) {
      int ws_c = (CL.w_stride > 0) ? CL.w_stride : gw;
      for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
          const int8_t* px = cp + ((size_t)y * ws_c + x) * nc;
          bool decoded_flag = false;
          float xyxy[4];
          for (int c = 0; c < nc; ++c) {
            int8_t q = px[c];
            if (q <= q_thr) continue;
            float s = ((float)q - CL.zp) * CL.scale;
            if (s <= conf_thres) continue;
            if (!decoded_flag) {
              decode_one_anchor(y, x, xyxy);
              decoded_flag = true;
            }
            cands.push_back(Box{xyxy[0], xyxy[1], xyxy[2], xyxy[3], s, c});
          }
        }
      }
    } else {
      for (int y = 0; y < gh; ++y) {
        for (int x = 0; x < gw; ++x) {
          bool decoded_flag = false;
          float xyxy[4];
          for (int c = 0; c < nc; ++c) {
            int8_t q = read_i8(cp, CL, c, y, x);
            if (q <= q_thr) continue;
            float s = ((float)q - CL.zp) * CL.scale;
            if (s <= conf_thres) continue;
            if (!decoded_flag) {
              decode_one_anchor(y, x, xyxy);
              decoded_flag = true;
            }
            cands.push_back(Box{xyxy[0], xyxy[1], xyxy[2], xyxy[3], s, c});
          }
        }
      }
    }
  }
  return nms_per_class(cands, iou_thres, max_det);
}

static bool load_model_bytes(const std::string& path, std::vector<char>& buf) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  buf.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  return !buf.empty();
}

struct ModelA {
  rknn_context ctx = 0;
  rknn_input_output_num ionum{};
  rknn_tensor_attr in_attr{};
  rknn_tensor_attr out_attrs[9]{};
  int W = 640, H = 640;

  bool init(const std::vector<char>& mdata) {
    if (rknn_init(&ctx, (void*)mdata.data(), (uint32_t)mdata.size(), 0, nullptr) < 0) return false;
    rknn_set_core_mask(ctx, RKNN_NPU_CORE_0);
    rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &ionum, sizeof(ionum));
    in_attr.index = 0;
    rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));
    if (in_attr.fmt == RKNN_TENSOR_NCHW) {
      H = (int)in_attr.dims[2];
      W = (int)in_attr.dims[3];
    } else {
      H = (int)in_attr.dims[1];
      W = (int)in_attr.dims[2];
    }
    for (uint32_t i = 0; i < ionum.n_output; ++i) {
      std::memset(&out_attrs[i], 0, sizeof(rknn_tensor_attr));
      out_attrs[i].index = i;
      rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attrs[i], sizeof(rknn_tensor_attr));
    }
    return ionum.n_output == 9;
  }

  void release() {
    if (ctx) { rknn_destroy(ctx); ctx = 0; }
  }
};

struct ModelB {
  rknn_context ctx = 0;
  rknn_input_output_num ionum{};
  rknn_tensor_attr in_attr{};
  rknn_tensor_attr out_attrs[9]{};
  OutLayout out_layouts[9]{};
  rknn_tensor_mem* in_mem = nullptr;
  rknn_tensor_mem* out_mems[9]{};
  int W = 640, H = 640;

  bool init(const std::vector<char>& mdata, bool verbose = false,
            rknn_core_mask core_mask = RKNN_NPU_CORE_0) {
    if (rknn_init(&ctx, (void*)mdata.data(), (uint32_t)mdata.size(), 0, nullptr) < 0) return false;
    rknn_set_core_mask(ctx, core_mask);
    rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &ionum, sizeof(ionum));
    if (ionum.n_output != 9) return false;

    in_attr.index = 0;
    rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));
    if (in_attr.fmt == RKNN_TENSOR_NCHW) {
      H = (int)in_attr.dims[2];
      W = (int)in_attr.dims[3];
    } else {
      H = (int)in_attr.dims[1];
      W = (int)in_attr.dims[2];
    }

    in_attr.type = RKNN_TENSOR_UINT8;
    in_attr.fmt = RKNN_TENSOR_NHWC;
    in_attr.pass_through = 0;
    uint32_t in_sz = in_attr.size_with_stride ? in_attr.size_with_stride : in_attr.size;
    in_mem = rknn_create_mem(ctx, in_sz);
    if (!in_mem) { std::printf("ERROR: create input mem fail\n"); return false; }
    int ret = rknn_set_io_mem(ctx, in_mem, &in_attr);
    if (ret < 0) { std::printf("ERROR: set input io_mem fail ret=%d\n", ret); return false; }
    if (verbose) {
      std::printf("[IN_ZC] fd=%d size=%u fmt=%s type=%s dims=[%u,%u,%u,%u] w_stride=%u\n",
                  in_mem->fd, in_sz, fmt_str(in_attr.fmt), type_str(in_attr.type),
                  in_attr.dims[0], in_attr.dims[1], in_attr.dims[2], in_attr.dims[3], in_attr.w_stride);
    }

    for (uint32_t i = 0; i < 9; ++i) {
      rknn_tensor_attr oat{}, nat{}, nhwc_at{};
      oat.index = i;
      nat.index = i;
      nhwc_at.index = i;
      rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &oat, sizeof(oat));
      rknn_query(ctx, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &nat, sizeof(nat));
      rknn_query(ctx, RKNN_QUERY_NATIVE_NHWC_OUTPUT_ATTR, &nhwc_at, sizeof(nhwc_at));
      out_attrs[i] = oat;

      uint32_t out_sz = std::max({oat.size, oat.size_with_stride, nat.size_with_stride, nhwc_at.size_with_stride});
      out_mems[i] = rknn_create_mem(ctx, out_sz);
      if (!out_mems[i]) { std::printf("ERROR: create out[%u] mem fail\n", i); return false; }

      rknn_tensor_attr bind = oat;
      bind.pass_through = 0;
      bind.type = nat.type;
      ret = rknn_set_io_mem(ctx, out_mems[i], &bind);
      if (ret < 0) {
        bind = nhwc_at;
        bind.pass_through = 0;
        ret = rknn_set_io_mem(ctx, out_mems[i], &bind);
      }
      if (ret < 0) {
        bind = nat;
        bind.pass_through = 1;
        ret = rknn_set_io_mem(ctx, out_mems[i], &bind);
      }
      if (ret < 0) {
        std::printf("ERROR: set out[%u] io_mem fail ret=%d\n", i, ret);
        return false;
      }

      OutLayout L{};
      L.fmt = bind.fmt;
      L.zp = oat.zp;
      L.scale = oat.scale;
      L.bound_attr = bind;
      if (bind.fmt == RKNN_TENSOR_NCHW) {
        L.n = (int)bind.dims[0];
        L.c = (int)bind.dims[1];
        L.h = (int)bind.dims[2];
        L.w = (int)bind.dims[3];
        L.w_stride = (int)bind.w_stride;
      } else if (bind.fmt == RKNN_TENSOR_NHWC) {
        L.n = (int)bind.dims[0];
        L.h = (int)bind.dims[1];
        L.w = (int)bind.dims[2];
        L.c = (int)bind.dims[3];
        L.w_stride = (int)bind.w_stride;
      } else {
        L.n = (int)oat.dims[0];
        L.c = (int)oat.dims[1];
        L.h = (int)oat.dims[2];
        L.w = (int)oat.dims[3];
        L.c2 = (int)(bind.dims[4] ? bind.dims[4] : 16);
        L.w_stride = (int)bind.w_stride;
        L.is_native_nc1hwc2 = true;
      }
      out_layouts[i] = L;
    }
    return true;
  }

  void release() {
    if (in_mem && ctx) { rknn_destroy_mem(ctx, in_mem); in_mem = nullptr; }
    for (int i = 0; i < 9; ++i) {
      if (out_mems[i] && ctx) { rknn_destroy_mem(ctx, out_mems[i]); out_mems[i] = nullptr; }
    }
    if (ctx) { rknn_destroy(ctx); ctx = 0; }
  }
};

static bool run_rga_letterbox_stride(int src_fd, int sw, int sh, int sw_stride, int sh_stride,
                                     int dst_fd, int dw, int dh,
                                     uint8_t pad = 114, bool verbose_err = false,
                                     IM_STATUS* out_status = nullptr) {
  double scale = std::min((double)dw / sw, (double)dh / sh);
  int nw = (int)std::lround(sw * scale);
  int nh = (int)std::lround(sh * scale);
  int padx = (dw - nw) / 2;
  int pady = (dh - nh) / 2;

  rga_buffer_t src_buf = wrapbuffer_fd_t(src_fd, sw, sh, sw_stride, sh_stride, RK_FORMAT_RGB_888);
  rga_buffer_t dst_buf = wrapbuffer_fd_t(dst_fd, dw, dh, dw, dh, RK_FORMAT_RGB_888);

  im_rect whole = {0, 0, dw, dh};
  uint32_t col = ((uint32_t)pad << 24) | ((uint32_t)pad << 16) | ((uint32_t)pad << 8) | pad;
  IM_STATUS fs = imfill(dst_buf, whole, (int)col);
  if (fs != IM_STATUS_SUCCESS && fs != IM_STATUS_NOERROR) {
    if (out_status) *out_status = fs;
    if (verbose_err) std::printf("  RGA imfill err: %s (%d)\n", imStrError(fs), (int)fs);
    return false;
  }

  im_rect srect = {0, 0, sw, sh};
  im_rect drect = {padx, pady, nw, nh};
  im_rect prect = {0, 0, 0, 0};
  IM_STATUS st = improcess(src_buf, dst_buf, {}, srect, drect, prect, IM_SYNC);
  if (out_status) *out_status = st;
  if (st != IM_STATUS_SUCCESS && st != IM_STATUS_NOERROR) {
    if (verbose_err) {
      std::printf("  RGA improcess err: %s (%d) src=%dx%d(str=%dx%d) drect=%d,%d,%dx%d\n",
                  imStrError(st), (int)st, sw, sh, sw_stride, sh_stride, padx, pady, nw, nh);
    }
    return false;
  }
  return true;
}

static bool run_rga_letterbox(int src_fd, int sw, int sh,
                              int dst_fd, int dw, int dh,
                              uint8_t pad = 114, bool debug_print = false) {
  IM_STATUS st = IM_STATUS_SUCCESS;
  bool ok = run_rga_letterbox_stride(src_fd, sw, sh, sw, sh, dst_fd, dw, dh, pad, debug_print, &st);
  if (debug_print) {
    std::printf("[RGA] %s (%d) %dx%d -> %dx%d\n", imStrError(st), (int)st, sw, sh, dw, dh);
  }
  return ok;
}

struct RawImg {
  std::string name;
  int w = 0, h = 0;
  std::vector<uint8_t> rgb;
};

static std::vector<RawImg> load_raw_images(const std::string& dir, int max_imgs = 0) {
  auto paths = list_images_sorted(dir);
  if (max_imgs > 0 && (int)paths.size() > max_imgs) paths.resize(max_imgs);
  std::vector<RawImg> out;
  out.reserve(paths.size());
  for (const auto& p : paths) {
    int iw = 0, ih = 0, ic = 0;
    unsigned char* pix = stbi_load(p.c_str(), &iw, &ih, &ic, 3);
    if (!pix) {
      std::printf("WARN: failed to decode %s\n", p.c_str());
      continue;
    }
    RawImg im;
    size_t sl = p.find_last_of('/');
    im.name = (sl == std::string::npos) ? p : p.substr(sl + 1);
    im.w = iw;
    im.h = ih;
    im.rgb.assign(pix, pix + (size_t)iw * ih * 3);
    stbi_image_free(pix);
    out.push_back(std::move(im));
  }
  return out;
}

int main(int argc, char** argv) {
  std::string model_path = "/home/orangepi/vira/models/best_rknnopt_int8.rknn";
  std::string npy_path = "/home/orangepi/vira/board/sample_640.npy";
  std::string img_dir = "/home/orangepi/rk3588_unified_bench/ppe6_val/images/val";
  std::string mode = "verify";
  int runs = 200, warm = 20, max_imgs = 143;
  int policy = 1, cap = 1, fps_in = 120, dur_s = 10, workers = 3;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
    if (a == "--model") model_path = nx();
    else if (a == "--npy") npy_path = nx();
    else if (a == "--img-dir") img_dir = nx();
    else if (a == "--mode") mode = nx();
    else if (a == "--runs") runs = std::atoi(nx().c_str());
    else if (a == "--warm") warm = std::atoi(nx().c_str());
    else if (a == "--max-imgs") max_imgs = std::atoi(nx().c_str());
    else if (a == "--policy") policy = std::atoi(nx().c_str());
    else if (a == "--cap") cap = std::atoi(nx().c_str());
    else if (a == "--fps") fps_in = std::atoi(nx().c_str());
    else if (a == "--dur") dur_s = std::atoi(nx().c_str());
    else if (a == "--workers") workers = std::atoi(nx().c_str());
  }

  std::printf("=== RK3588 Unified Benchmark (mode=%s, runs=%d, warm=%d, max_imgs=%d) ===\n",
              mode.c_str(), runs, warm, max_imgs);

  std::vector<char> mdata;
  if (!load_model_bytes(model_path, mdata)) {
    std::printf("ERROR: failed to load model %s\n", model_path.c_str());
    return 1;
  }
  std::printf("[MODEL] Loaded %s (%zu bytes)\n", model_path.c_str(), mdata.size());

  // =========================================================================
  // MODE 1: 1080p Unified Real Multi-Image Stream (s1080_verify / a / b)
  // =========================================================================
  if (mode == "s1080_verify" || mode == "s1080_a" || mode == "s1080_b") {
    const int SW = 1920, SH = 1080;
    const size_t FSZ = (size_t)SW * SH * 3;
    auto raws = load_raw_images(img_dir, max_imgs);
    if (raws.empty()) { std::printf("ERROR: no images in %s\n", img_dir.c_str()); return 1; }
    std::printf("[DATA] Loaded %zu real PPE images from %s\n", raws.size(), img_dir.c_str());

    if (mode == "s1080_a") {
      std::vector<std::vector<uint8_t>> frames(raws.size());
      for (size_t i = 0; i < raws.size(); ++i) {
        frames[i].resize(FSZ);
        cpu_letterbox_rgb(raws[i].rgb.data(), raws[i].w, raws[i].h, frames[i].data(), SW, SH, 114);
      }
      raws.clear();
      raws.shrink_to_fit();
      std::printf("[DATA] Prepared %zu distinct 1920x1080 RGB888 frames (%.1f MiB)\n",
                  frames.size(), (double)frames.size() * FSZ / (1024.0 * 1024.0));

      ModelA ma;
      if (!ma.init(mdata)) { std::printf("ERROR: ma.init fail\n"); return 1; }
      std::vector<uint8_t> lb(640 * 640 * 3);
      rknn_input in{};
      rknn_output outs[9]{};
      auto step = [&](size_t idx, double& dpre, double& dset, double& drun, double& dget, double& dpost) -> size_t {
        const auto& fr = frames[idx % frames.size()];
        double t0 = now_ms();
        cpu_letterbox_rgb(fr.data(), SW, SH, lb.data(), 640, 640, 114);
        double t1 = now_ms();
        in.index = 0; in.type = RKNN_TENSOR_UINT8; in.fmt = RKNN_TENSOR_NHWC;
        in.size = (uint32_t)lb.size(); in.buf = lb.data(); in.pass_through = 0;
        rknn_inputs_set(ma.ctx, 1, &in);
        double t2 = now_ms();
        rknn_run(ma.ctx, nullptr);
        double t3 = now_ms();
        for (int i = 0; i < 9; ++i) { outs[i].index = i; outs[i].want_float = 1; }
        rknn_outputs_get(ma.ctx, 9, outs, nullptr);
        const float* fptrs[9];
        for (int i = 0; i < 9; ++i) fptrs[i] = (const float*)outs[i].buf;
        double t4 = now_ms();
        auto det = post_full_float(fptrs, ma.out_attrs, 640, 640);
        rknn_outputs_release(ma.ctx, 9, outs);
        double t5 = now_ms();
        dpre = t1 - t0; dset = t2 - t1; drun = t3 - t2; dget = t4 - t3; dpost = t5 - t4;
        return det.size();
      };

      print_mem_and_fd("before_loop");
      for (int i = 0; i < warm; ++i) { double a,b,c,d,e; step(i, a,b,c,d,e); }
      size_t det_sum = 0;
      std::vector<double> vp, vs, vr, vg, vo, vt;
      double wall0 = now_ms();
      for (int i = 0; i < runs; ++i) {
        double a,b,c,d,e;
        det_sum += step(i, a,b,c,d,e);
        vp.push_back(a); vs.push_back(b); vr.push_back(c);
        vg.push_back(d); vo.push_back(e); vt.push_back(a+b+c+d+e);
      }
      double wall_s = (now_ms() - wall0) / 1000.0;
      print_mem_and_fd("after_loop");
      std::printf("\n[S1080_A RESULT] unique_imgs=%zu runs=%d DET_SUM=%zu (avg %.2f/frame) WALL=%.3fs FPS=%.2f\n",
                  frames.size(), runs, det_sum, (double)det_sum / runs, wall_s, runs / wall_s);
      print_stat("pre_cpu", vp);
      print_stat("inputs_set", vs);
      print_stat("rknn_run", vr);
      print_stat("outputs_get", vg);
      print_stat("post_float", vo);
      print_stat("e2e_total", vt);
      ma.release();
      print_mem_and_fd("after_release");
      return 0;
    }

    if (mode == "s1080_b") {
      struct DmaFrame { int fd = -1; void* va = nullptr; };
      std::vector<DmaFrame> dframes;
      dframes.reserve(raws.size());
      std::vector<uint8_t> tmp(FSZ);
      for (size_t i = 0; i < raws.size(); ++i) {
        DmaFrame df;
        if (dma_buf_alloc(DMA_HEAP_PATH, FSZ, &df.fd, &df.va) != 0) {
          std::printf("WARN: dma_buf_alloc stopped at %zu frames (out of heap/fds), continuing with %zu\n", i, i);
          break;
        }
        cpu_letterbox_rgb(raws[i].rgb.data(), raws[i].w, raws[i].h, tmp.data(), SW, SH, 114);
        std::memcpy(df.va, tmp.data(), FSZ);
        dma_sync_cpu_to_device(df.fd);
        dframes.push_back(df);
      }
      raws.clear();
      raws.shrink_to_fit();
      tmp.clear();
      tmp.shrink_to_fit();
      std::printf("[DATA] Allocated %zu distinct 1920x1080 DMA-BUF frames (%.1f MiB)\n",
                  dframes.size(), (double)dframes.size() * FSZ / (1024.0 * 1024.0));

      ModelB mb;
      if (!mb.init(mdata, false)) { std::printf("ERROR: mb.init fail\n"); return 1; }
      const int8_t* iptrs[9];
      for (int i = 0; i < 9; ++i) iptrs[i] = (const int8_t*)mb.out_mems[i]->virt_addr;

      auto step = [&](size_t idx, double& dpre, double& drun, double& dsync, double& dpost) -> size_t {
        const auto& df = dframes[idx % dframes.size()];
        double t0 = now_ms();
        run_rga_letterbox(df.fd, SW, SH, mb.in_mem->fd, 640, 640, 114, false);
        double t1 = now_ms();
        rknn_run(mb.ctx, nullptr);
        double t2 = now_ms();
        for (int i = 0; i < 9; ++i) rknn_mem_sync(mb.ctx, mb.out_mems[i], RKNN_MEMORY_SYNC_FROM_DEVICE);
        double t3 = now_ms();
        auto det = post_int8_lazy(iptrs, mb.out_layouts, 640, 640);
        double t4 = now_ms();
        dpre = t1 - t0; drun = t2 - t1; dsync = t3 - t2; dpost = t4 - t3;
        return det.size();
      };

      print_mem_and_fd("before_loop");
      for (int i = 0; i < warm; ++i) { double a,b,c,d; step(i, a,b,c,d); }
      size_t det_sum = 0;
      std::vector<double> vp, vr, vg, vo, vt;
      double wall0 = now_ms();
      for (int i = 0; i < runs; ++i) {
        double a,b,c,d;
        det_sum += step(i, a,b,c,d);
        vp.push_back(a); vr.push_back(b); vg.push_back(c);
        vo.push_back(d); vt.push_back(a+b+c+d);
      }
      double wall_s = (now_ms() - wall0) / 1000.0;
      print_mem_and_fd("after_loop");
      std::printf("\n[S1080_B RESULT] unique_imgs=%zu runs=%d DET_SUM=%zu (avg %.2f/frame) WALL=%.3fs FPS=%.2f\n",
                  dframes.size(), runs, det_sum, (double)det_sum / runs, wall_s, runs / wall_s);
      print_stat("pre_rga_dma", vp);
      print_stat("rknn_run", vr);
      print_stat("mem_sync_get", vg);
      print_stat("post_i8_lazy", vo);
      print_stat("e2e_total", vt);

      for (auto& df : dframes) dma_buf_free(FSZ, &df.fd, df.va);
      mb.release();
      print_mem_and_fd("after_release");
      return 0;
    }

    // s1080_verify: check box agreement across ALL loaded real 1080p frames
    ModelA ma;
    ModelB mb;
    if (!ma.init(mdata) || !mb.init(mdata, false)) { std::printf("ERROR: model init fail\n"); return 1; }
    int src_fd = -1; void* src_va = nullptr;
    if (dma_buf_alloc(DMA_HEAP_PATH, FSZ, &src_fd, &src_va) != 0) {
      std::printf("ERROR: dma_buf_alloc fail\n"); return 1;
    }
    std::vector<uint8_t> f1080(FSZ), lb_cpu(640 * 640 * 3);
    rknn_input in{};
    rknn_output outs[9]{};
    const float* fptrs[9];
    const int8_t* iptrs[9];
    for (int i = 0; i < 9; ++i) iptrs[i] = (const int8_t*)mb.out_mems[i]->virt_addr;
    AgreementStats ag;
    int rga_fail = 0;
    for (size_t i = 0; i < raws.size(); ++i) {
      cpu_letterbox_rgb(raws[i].rgb.data(), raws[i].w, raws[i].h, f1080.data(), SW, SH, 114);
      // Path A
      cpu_letterbox_rgb(f1080.data(), SW, SH, lb_cpu.data(), 640, 640, 114);
      in.index = 0; in.type = RKNN_TENSOR_UINT8; in.fmt = RKNN_TENSOR_NHWC;
      in.size = (uint32_t)lb_cpu.size(); in.buf = lb_cpu.data(); in.pass_through = 0;
      rknn_inputs_set(ma.ctx, 1, &in);
      rknn_run(ma.ctx, nullptr);
      for (int k = 0; k < 9; ++k) { outs[k].index = k; outs[k].want_float = 1; }
      rknn_outputs_get(ma.ctx, 9, outs, nullptr);
      for (int k = 0; k < 9; ++k) fptrs[k] = (const float*)outs[k].buf;
      auto da = post_full_float(fptrs, ma.out_attrs, 640, 640);
      rknn_outputs_release(ma.ctx, 9, outs);

      // Path B
      std::memcpy(src_va, f1080.data(), FSZ);
      dma_sync_cpu_to_device(src_fd);
      if (!run_rga_letterbox(src_fd, SW, SH, mb.in_mem->fd, 640, 640, 114, (rga_fail < 3))) rga_fail++;
      rknn_run(mb.ctx, nullptr);
      for (int k = 0; k < 9; ++k) rknn_mem_sync(mb.ctx, mb.out_mems[k], RKNN_MEMORY_SYNC_FROM_DEVICE);
      auto db = post_int8_lazy(iptrs, mb.out_layouts, 640, 640);
      ag.add_frame(da, db, 0.75f);
    }
    ag.print("S1080_VERIFY");
    std::printf("  RGA failures: %d/%zu\n", rga_fail, raws.size());
    dma_buf_free(FSZ, &src_fd, src_va);
    ma.release();
    mb.release();
    print_mem_and_fd("after_s1080_verify");
    return 0;
  }

  // =========================================================================
  // MODE 2: Raw Multi-Resolution 143 Images + RGA Stride Alignment Audit
  // =========================================================================
  if (mode == "multisize") {
    auto raws = load_raw_images(img_dir, 0);
    if (raws.empty()) { std::printf("ERROR: no images in %s\n", img_dir.c_str()); return 1; }

    int min_w = 1e9, max_w = 0, min_h = 1e9, max_h = 0;
    int not16 = 0, not4 = 0, not2h = 0;
    size_t total_rgb = 0;
    std::vector<std::string> sample_unaligned;
    for (const auto& im : raws) {
      min_w = std::min(min_w, im.w); max_w = std::max(max_w, im.w);
      min_h = std::min(min_h, im.h); max_h = std::max(max_h, im.h);
      if (im.w % 16 != 0) not16++;
      if (im.w % 4 != 0) not4++;
      if (im.h % 2 != 0) not2h++;
      total_rgb += im.rgb.size();
      if (sample_unaligned.size() < 6 && (im.w % 16 != 0 || im.w % 4 != 0 || im.h % 2 != 0)) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%s(%dx%d)", im.name.c_str(), im.w, im.h);
        sample_unaligned.push_back(buf);
      }
    }
    std::printf("\n[RESOLUTION AUDIT] total=%zu | W=[%d, %d] | H=[%d, %d] | raw_RGB=%.2f MiB\n",
                raws.size(), min_w, max_w, min_h, max_h, total_rgb / (1024.0 * 1024.0));
    std::printf("  w%%16!=0: %d/%zu (%.1f%%) | w%%4!=0: %d/%zu (%.1f%%) | h%%2!=0: %d/%zu (%.1f%%)\n",
                not16, raws.size(), 100.0 * not16 / raws.size(),
                not4, raws.size(), 100.0 * not4 / raws.size(),
                not2h, raws.size(), 100.0 * not2h / raws.size());
    std::printf("  samples:");
    for (const auto& s : sample_unaligned) std::printf(" %s", s.c_str());
    std::printf("\n");

    // Pre-allocate DMA buffers for raw and 16-aligned stride-padded images
    struct MultiDma {
      int raw_fd = -1; void* raw_va = nullptr; size_t raw_sz = 0;
      int pad_fd = -1; void* pad_va = nullptr; size_t pad_sz = 0;
      int w_stride = 0, h_stride = 0;
    };
    std::vector<MultiDma> dmas(raws.size());
    for (size_t i = 0; i < raws.size(); ++i) {
      const auto& im = raws[i];
      auto& dm = dmas[i];
      dm.raw_sz = im.rgb.size();
      if (dma_buf_alloc(DMA_HEAP_PATH, dm.raw_sz, &dm.raw_fd, &dm.raw_va) != 0) {
        std::printf("ERROR: raw dma_buf_alloc fail at %zu\n", i); return 1;
      }
      std::memcpy(dm.raw_va, im.rgb.data(), dm.raw_sz);
      dma_sync_cpu_to_device(dm.raw_fd);

      dm.w_stride = (im.w + 15) & ~15;
      dm.h_stride = (im.h + 1) & ~1;
      dm.pad_sz = (size_t)dm.w_stride * dm.h_stride * 3;
      if (dma_buf_alloc(DMA_HEAP_PATH, dm.pad_sz, &dm.pad_fd, &dm.pad_va) != 0) {
        std::printf("ERROR: pad dma_buf_alloc fail at %zu\n", i); return 1;
      }
      std::memset(dm.pad_va, 114, dm.pad_sz);
      for (int y = 0; y < im.h; ++y) {
        std::memcpy((uint8_t*)dm.pad_va + (size_t)y * dm.w_stride * 3,
                    im.rgb.data() + (size_t)y * im.w * 3,
                    (size_t)im.w * 3);
      }
      dma_sync_cpu_to_device(dm.pad_fd);
    }
    print_mem_and_fd("multisize_after_alloc");

    ModelA ma;
    ModelB mb;
    if (!ma.init(mdata) || !mb.init(mdata, false)) { std::printf("ERROR: model init fail\n"); return 1; }
    const int8_t* iptrs[9];
    for (int i = 0; i < 9; ++i) iptrs[i] = (const int8_t*)mb.out_mems[i]->virt_addr;
    std::vector<uint8_t> lb_cpu(640 * 640 * 3);
    rknn_input in{};
    rknn_output outs[9]{};
    const float* fptrs[9];

    // 1. CPU_MULTI (20 warm + 2 full passes = 286 frames)
    const int total_frames = (int)raws.size() * 2;
    for (int i = 0; i < warm; ++i) {
      const auto& im = raws[i % raws.size()];
      cpu_letterbox_rgb(im.rgb.data(), im.w, im.h, lb_cpu.data(), 640, 640, 114);
      in.index = 0; in.type = RKNN_TENSOR_UINT8; in.fmt = RKNN_TENSOR_NHWC;
      in.size = (uint32_t)lb_cpu.size(); in.buf = lb_cpu.data(); in.pass_through = 0;
      rknn_inputs_set(ma.ctx, 1, &in);
      rknn_run(ma.ctx, nullptr);
      for (int k = 0; k < 9; ++k) { outs[k].index = k; outs[k].want_float = 1; }
      rknn_outputs_get(ma.ctx, 9, outs, nullptr);
      for (int k = 0; k < 9; ++k) fptrs[k] = (const float*)outs[k].buf;
      (void)post_full_float(fptrs, ma.out_attrs, 640, 640);
      rknn_outputs_release(ma.ctx, 9, outs);
    }
    std::vector<double> c_pre, c_set, c_run, c_get, c_post, c_e2e;
    std::vector<std::vector<Box>> ref_boxes(raws.size());
    for (int i = 0; i < total_frames; ++i) {
      size_t idx = i % raws.size();
      const auto& im = raws[idx];
      double t0 = now_ms();
      cpu_letterbox_rgb(im.rgb.data(), im.w, im.h, lb_cpu.data(), 640, 640, 114);
      double t1 = now_ms();
      in.index = 0; in.type = RKNN_TENSOR_UINT8; in.fmt = RKNN_TENSOR_NHWC;
      in.size = (uint32_t)lb_cpu.size(); in.buf = lb_cpu.data(); in.pass_through = 0;
      rknn_inputs_set(ma.ctx, 1, &in);
      double t2 = now_ms();
      rknn_run(ma.ctx, nullptr);
      double t3 = now_ms();
      for (int k = 0; k < 9; ++k) { outs[k].index = k; outs[k].want_float = 1; }
      rknn_outputs_get(ma.ctx, 9, outs, nullptr);
      for (int k = 0; k < 9; ++k) fptrs[k] = (const float*)outs[k].buf;
      double t4 = now_ms();
      auto det = post_full_float(fptrs, ma.out_attrs, 640, 640);
      rknn_outputs_release(ma.ctx, 9, outs);
      double t5 = now_ms();
      if (i < (int)raws.size()) ref_boxes[idx] = std::move(det);
      c_pre.push_back(t1 - t0); c_set.push_back(t2 - t1); c_run.push_back(t3 - t2);
      c_get.push_back(t4 - t3); c_post.push_back(t5 - t4); c_e2e.push_back(t5 - t0);
    }

    // 2. RGA_NAIVE (no stride padding; measure error + slow fallback > 10 ms)
    std::vector<double> n_pre;
    int naive_err = 0, naive_slow = 0, naive_err_printed = 0;
    for (int i = 0; i < total_frames; ++i) {
      size_t idx = i % raws.size();
      const auto& im = raws[idx];
      const auto& dm = dmas[idx];
      IM_STATUS st = IM_STATUS_SUCCESS;
      double t0 = now_ms();
      bool ok = run_rga_letterbox_stride(dm.raw_fd, im.w, im.h, im.w, im.h,
                                         mb.in_mem->fd, 640, 640, 114, (naive_err_printed < 5), &st);
      if (!ok) {
        naive_err++;
        naive_err_printed++;
        cpu_letterbox_rgb(im.rgb.data(), im.w, im.h, (uint8_t*)mb.in_mem->virt_addr, 640, 640, 114);
        rknn_mem_sync(mb.ctx, mb.in_mem, RKNN_MEMORY_SYNC_TO_DEVICE);
      }
      double dt = now_ms() - t0;
      if (dt > 10.0) naive_slow++;
      n_pre.push_back(dt);
    }

    // 3. RGA_STRIDE_PAD (16-pixel w_stride + 2-pixel h_stride aligned)
    for (int i = 0; i < warm; ++i) {
      size_t idx = i % raws.size();
      const auto& im = raws[idx];
      const auto& dm = dmas[idx];
      run_rga_letterbox_stride(dm.pad_fd, im.w, im.h, dm.w_stride, dm.h_stride,
                               mb.in_mem->fd, 640, 640, 114, false, nullptr);
      rknn_run(mb.ctx, nullptr);
      for (int k = 0; k < 9; ++k) rknn_mem_sync(mb.ctx, mb.out_mems[k], RKNN_MEMORY_SYNC_FROM_DEVICE);
      (void)post_int8_lazy(iptrs, mb.out_layouts, 640, 640);
    }
    std::vector<double> p_pre, p_run, p_sync, p_post, p_e2e;
    int pad_err = 0, pad_slow = 0, pad_err_printed = 0;
    AgreementStats ag;
    for (int i = 0; i < total_frames; ++i) {
      size_t idx = i % raws.size();
      const auto& im = raws[idx];
      const auto& dm = dmas[idx];
      IM_STATUS st = IM_STATUS_SUCCESS;
      double t0 = now_ms();
      bool ok = run_rga_letterbox_stride(dm.pad_fd, im.w, im.h, dm.w_stride, dm.h_stride,
                                         mb.in_mem->fd, 640, 640, 114, (pad_err_printed < 5), &st);
      if (!ok) {
        pad_err++;
        pad_err_printed++;
        cpu_letterbox_rgb(im.rgb.data(), im.w, im.h, (uint8_t*)mb.in_mem->virt_addr, 640, 640, 114);
        rknn_mem_sync(mb.ctx, mb.in_mem, RKNN_MEMORY_SYNC_TO_DEVICE);
      }
      double t1 = now_ms();
      if ((t1 - t0) > 10.0) pad_slow++;
      rknn_run(mb.ctx, nullptr);
      double t2 = now_ms();
      for (int k = 0; k < 9; ++k) rknn_mem_sync(mb.ctx, mb.out_mems[k], RKNN_MEMORY_SYNC_FROM_DEVICE);
      double t3 = now_ms();
      auto det = post_int8_lazy(iptrs, mb.out_layouts, 640, 640);
      double t4 = now_ms();
      if (i < (int)raws.size()) ag.add_frame(ref_boxes[idx], det, 0.75f);
      p_pre.push_back(t1 - t0); p_run.push_back(t2 - t1);
      p_sync.push_back(t3 - t2); p_post.push_back(t4 - t3);
      p_e2e.push_back(t4 - t0);
    }

    std::printf("\n[RGA_NAIVE vs RGA_STRIDE_PAD] (%d frames across %zu raw images)\n", total_frames, raws.size());
    std::printf("  RGA_NAIVE      err=%d/%d (%.1f%%) slow(>10ms)=%d\n", naive_err, total_frames, 100.0 * naive_err / total_frames, naive_slow);
    print_stat("naive_pre", n_pre);
    std::printf("  RGA_STRIDE_PAD err=%d/%d (%.1f%%) slow(>10ms)=%d\n", pad_err, total_frames, 100.0 * pad_err / total_frames, pad_slow);
    print_stat("pad_pre", p_pre);

    std::printf("\n[CPU_MULTI RESULT] (%d frames across %zu raw images)\n", total_frames, raws.size());
    print_stat("pre_cpu", c_pre);
    print_stat("inputs_set", c_set);
    print_stat("rknn_run", c_run);
    print_stat("outputs_get", c_get);
    print_stat("post_float", c_post);
    print_stat("e2e_total", c_e2e);

    std::printf("\n[RGA_STRIDE_PAD + ZC + LAZY RESULT] (%d frames across %zu raw images)\n", total_frames, raws.size());
    print_stat("pre_rga_pad", p_pre);
    print_stat("rknn_run", p_run);
    print_stat("mem_sync_get", p_sync);
    print_stat("post_i8_lazy", p_post);
    print_stat("e2e_total", p_e2e);

    ag.print("MULTISIZE_VERIFY (CPU vs RGA_STRIDE_PAD)");

    for (auto& dm : dmas) {
      dma_buf_free(dm.raw_sz, &dm.raw_fd, dm.raw_va);
      dma_buf_free(dm.pad_sz, &dm.pad_fd, dm.pad_va);
    }
    ma.release();
    mb.release();
    print_mem_and_fd("multisize_after_release");
    return 0;
  }

  // =========================================================================
  // TEST 4A: 3-core NPU + A76 async pipeline with backpressure (143 PPE6)
  // =========================================================================
  if (mode == "pipeline") {
    auto raws = load_raw_images(img_dir, 0);
    if (raws.empty()) { std::printf("ERROR: no images in %s\n", img_dir.c_str()); return 1; }
    workers = std::max(1, std::min(3, workers));

    struct PadDma { int fd = -1; void* va = nullptr; size_t sz = 0; int w = 0, h = 0, ws = 0, hs = 0; };
    std::vector<PadDma> dmas(raws.size());
    for (size_t i = 0; i < raws.size(); ++i) {
      const auto& im = raws[i];
      auto& dm = dmas[i];
      dm.w = im.w; dm.h = im.h;
      dm.ws = (im.w + 15) & ~15;
      dm.hs = (im.h + 1) & ~1;
      dm.sz = (size_t)dm.ws * dm.hs * 3;
      if (dma_buf_alloc(DMA_HEAP_PATH, dm.sz, &dm.fd, &dm.va) != 0) {
        std::printf("ERROR: pad dma_buf_alloc fail at %zu\n", i); return 1;
      }
      std::memset(dm.va, 114, dm.sz);
      for (int y = 0; y < im.h; ++y) {
        std::memcpy((uint8_t*)dm.va + (size_t)y * dm.ws * 3,
                    im.rgb.data() + (size_t)y * im.w * 3,
                    (size_t)im.w * 3);
      }
      dma_sync_cpu_to_device(dm.fd);
    }
    raws.clear();
    raws.shrink_to_fit();

    const rknn_core_mask masks[3] = {RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2};
    std::vector<ModelB> mbs(workers);
    for (int w = 0; w < workers; ++w) {
      if (!mbs[w].init(mdata, false, masks[w])) {
        std::printf("ERROR: mbs[%d].init fail\n", w); return 1;
      }
      // Warmup each worker
      const int8_t* iptrs[9];
      for (int k = 0; k < 9; ++k) iptrs[k] = (const int8_t*)mbs[w].out_mems[k]->virt_addr;
      for (int i = 0; i < 10; ++i) {
        const auto& dm = dmas[i % dmas.size()];
        run_rga_letterbox_stride(dm.fd, dm.w, dm.h, dm.ws, dm.hs, mbs[w].in_mem->fd, 640, 640, 114, false, nullptr);
        rknn_run(mbs[w].ctx, nullptr);
        for (int k = 0; k < 9; ++k) rknn_mem_sync(mbs[w].ctx, mbs[w].out_mems[k], RKNN_MEMORY_SYNC_FROM_DEVICE);
        (void)post_int8_lazy(iptrs, mbs[w].out_layouts, 640, 640);
      }
    }

    print_mem_and_fd("pipe_before_loop");
    std::printf("[PIPELINE CFG] workers=%d policy=%d(%s) cap=%d fps_in=%d dur=%ds unique_imgs=%zu\n",
                workers, policy, policy == 0 ? "unbounded" : "drop_oldest", cap, fps_in, dur_s, dmas.size());

    struct Job { long seq; int img_idx; double cap_ms; };
    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::deque<Job> q;
    bool q_done = false;
    long dropped = 0, accepted = 0;
    size_t max_q_depth = 0;

    std::atomic<long> processed{0};
    std::atomic<long> det_total{0};
    std::atomic<int> rga_errs{0};
    std::mutex rec_mtx;
    struct Rec { long seq; double qwait, proc, e2e; };
    std::vector<Rec> recs;
    recs.reserve((size_t)fps_in * dur_s);

    std::mutex rga_mtx;  // serialize RGA checks only if needed? Test concurrent first, track errors.
    (void)rga_mtx;

    double t_start = now_ms();
    std::thread prod([&] {
      pin_current_thread(7);
      const double period = 1000.0 / fps_in;
      long total = (long)fps_in * dur_s;
      double t0 = now_ms() + 20.0;
      for (long i = 0; i < total; ++i) {
        double due = t0 + i * period;
        while (now_ms() < due) std::this_thread::sleep_for(std::chrono::microseconds(150));
        Job j{i, (int)(i % (long)dmas.size()), now_ms()};
        {
          std::lock_guard<std::mutex> lk(q_mtx);
          if (policy == 1 && (int)q.size() >= cap) {
            q.pop_front();
            dropped++;
          }
          q.push_back(j);
          accepted++;
          if (q.size() > max_q_depth) max_q_depth = q.size();
        }
        q_cv.notify_one();
      }
      {
        std::lock_guard<std::mutex> lk(q_mtx);
        q_done = true;
      }
      q_cv.notify_all();
    });

    std::vector<std::thread> wthreads;
    for (int w = 0; w < workers; ++w) {
      wthreads.emplace_back([&, w] {
        pin_current_thread(4 + w);
        const int8_t* iptrs[9];
        for (int k = 0; k < 9; ++k) iptrs[k] = (const int8_t*)mbs[w].out_mems[k]->virt_addr;
        while (true) {
          Job j;
          {
            std::unique_lock<std::mutex> lk(q_mtx);
            q_cv.wait(lk, [&] { return !q.empty() || q_done; });
            if (q.empty() && q_done) break;
            j = q.front();
            q.pop_front();
          }
          double st = now_ms();
          const auto& dm = dmas[j.img_idx];
          bool ok = run_rga_letterbox_stride(dm.fd, dm.w, dm.h, dm.ws, dm.hs,
                                             mbs[w].in_mem->fd, 640, 640, 114, false, nullptr);
          if (!ok) rga_errs++;
          rknn_run(mbs[w].ctx, nullptr);
          for (int k = 0; k < 9; ++k) rknn_mem_sync(mbs[w].ctx, mbs[w].out_mems[k], RKNN_MEMORY_SYNC_FROM_DEVICE);
          auto det = post_int8_lazy(iptrs, mbs[w].out_layouts, 640, 640);
          double en = now_ms();
          processed++;
          det_total += (long)det.size();
          {
            std::lock_guard<std::mutex> lk(rec_mtx);
            recs.push_back(Rec{j.seq, st - j.cap_ms, en - st, en - j.cap_ms});
          }
        }
      });
    }

    prod.join();
    for (auto& t : wthreads) t.join();
    double wall_s = (now_ms() - t_start) / 1000.0;
    print_mem_and_fd("pipe_after_loop");

    std::sort(recs.begin(), recs.end(), [](const Rec& a, const Rec& b) { return a.seq < b.seq; });
    std::vector<double> qw_all, pr_all, e2e_all, qw_tail, e2e_tail, e2e_head;
    size_t half = recs.size() / 2;
    for (size_t i = 0; i < recs.size(); ++i) {
      qw_all.push_back(recs[i].qwait);
      pr_all.push_back(recs[i].proc);
      e2e_all.push_back(recs[i].e2e);
      if (i < half) e2e_head.push_back(recs[i].e2e);
      else { qw_tail.push_back(recs[i].qwait); e2e_tail.push_back(recs[i].e2e); }
    }
    long produced = (long)fps_in * dur_s;
    std::printf("[PIPELINE RESULT] produced=%ld accepted=%ld processed=%ld dropped=%ld (%.2f%%) max_q=%zu rga_err=%d\n",
                produced, accepted, (long)processed, dropped, 100.0 * dropped / std::max(1L, produced),
                max_q_depth, (int)rga_errs);
    std::printf("  WALL=%.3fs | AGG_FPS=%.2f | DET_TOTAL=%ld\n", wall_s, (double)processed / wall_s, (long)det_total);
    print_stat("PROC_ALL", pr_all);
    print_stat("QWAIT_ALL", qw_all);
    print_stat("QWAIT_TAIL", qw_tail);
    print_stat("E2E_HEAD", e2e_head);
    print_stat("E2E_TAIL", e2e_tail);
    print_stat("E2E_ALL", e2e_all);

    for (auto& dm : dmas) dma_buf_free(dm.sz, &dm.fd, dm.va);
    for (int w = 0; w < workers; ++w) mbs[w].release();
    print_mem_and_fd("pipe_after_release");
    return 0;
  }

  // =========================================================================
  // TEST 4B: Continuous vision heartbeat loop for LLM coexistence test
  // =========================================================================
  if (mode == "vision_loop") {
    auto raws = load_raw_images(img_dir, 0);
    if (raws.empty()) { std::printf("ERROR: no images in %s\n", img_dir.c_str()); return 1; }
    struct PadDma { int fd = -1; void* va = nullptr; size_t sz = 0; int w = 0, h = 0, ws = 0, hs = 0; };
    std::vector<PadDma> dmas(raws.size());
    for (size_t i = 0; i < raws.size(); ++i) {
      const auto& im = raws[i];
      auto& dm = dmas[i];
      dm.w = im.w; dm.h = im.h;
      dm.ws = (im.w + 15) & ~15;
      dm.hs = (im.h + 1) & ~1;
      dm.sz = (size_t)dm.ws * dm.hs * 3;
      if (dma_buf_alloc(DMA_HEAP_PATH, dm.sz, &dm.fd, &dm.va) != 0) {
        std::printf("ERROR: pad dma_buf_alloc fail at %zu\n", i); return 1;
      }
      std::memset(dm.va, 114, dm.sz);
      for (int y = 0; y < im.h; ++y) {
        std::memcpy((uint8_t*)dm.va + (size_t)y * dm.ws * 3,
                    im.rgb.data() + (size_t)y * im.w * 3,
                    (size_t)im.w * 3);
      }
      dma_sync_cpu_to_device(dm.fd);
    }
    raws.clear(); raws.shrink_to_fit();

    pin_current_thread(4);
    ModelB mb;
    if (!mb.init(mdata, false, RKNN_NPU_CORE_0)) { std::printf("ERROR: mb.init fail\n"); return 1; }
    const int8_t* iptrs[9];
    for (int k = 0; k < 9; ++k) iptrs[k] = (const int8_t*)mb.out_mems[k]->virt_addr;
    // Warmup
    for (int i = 0; i < 15; ++i) {
      const auto& dm = dmas[i % dmas.size()];
      run_rga_letterbox_stride(dm.fd, dm.w, dm.h, dm.ws, dm.hs, mb.in_mem->fd, 640, 640, 114, false, nullptr);
      rknn_run(mb.ctx, nullptr);
      for (int k = 0; k < 9; ++k) rknn_mem_sync(mb.ctx, mb.out_mems[k], RKNN_MEMORY_SYNC_FROM_DEVICE);
      (void)post_int8_lazy(iptrs, mb.out_layouts, 640, 640);
    }
    std::printf("[VIS_READY] imgs=%zu vmrss=%.2fMiB open_fds=%d mem_avail=%.1fMiB\n",
                dmas.size(), read_vmrss_kb() / 1024.0, count_open_fds(), read_mem_avail_kb() / 1024.0);
    std::fflush(stdout);

    double t_start = now_ms();
    double t_hb = t_start;
    size_t idx = 0;
    std::vector<double> win_lat;
    while ((now_ms() - t_start) < dur_s * 1000.0) {
      const auto& dm = dmas[idx % dmas.size()];
      idx++;
      double f0 = now_ms();
      run_rga_letterbox_stride(dm.fd, dm.w, dm.h, dm.ws, dm.hs, mb.in_mem->fd, 640, 640, 114, false, nullptr);
      rknn_run(mb.ctx, nullptr);
      for (int k = 0; k < 9; ++k) rknn_mem_sync(mb.ctx, mb.out_mems[k], RKNN_MEMORY_SYNC_FROM_DEVICE);
      (void)post_int8_lazy(iptrs, mb.out_layouts, 640, 640);
      double f1 = now_ms();
      win_lat.push_back(f1 - f0);
      if ((f1 - t_hb) >= 1000.0) {
        double dt_s = (f1 - t_hb) / 1000.0;
        Stat st = calc_stat(win_lat);
        std::printf("[VIS t=%4.1fs] fps=%5.2f p50=%5.2f p95=%5.2f vmrss=%6.2fMiB fds=%3d mem_avail=%6.1fMiB soc=%4.1fC\n",
                    (f1 - t_start) / 1000.0, win_lat.size() / dt_s, st.p50, st.p95,
                    read_vmrss_kb() / 1024.0, count_open_fds(), read_mem_avail_kb() / 1024.0, read_soc_temp_c());
        std::fflush(stdout);
        win_lat.clear();
        t_hb = f1;
      }
    }
    for (auto& dm : dmas) dma_buf_free(dm.sz, &dm.fd, dm.va);
    mb.release();
    print_mem_and_fd("vis_after_release");
    return 0;
  }

  // =========================================================================
  // Original single-image modes (kept intact)
  // =========================================================================
  std::vector<uint8_t> img640;
  int h640 = 0, w640 = 0;
  if (!load_npy_u8_hwc3(npy_path, img640, h640, w640)) {
    std::printf("ERROR: failed to load %s\n", npy_path.c_str());
    return 1;
  }
  const int SW = 1920, SH = 1080;
  std::vector<uint8_t> frame1080((size_t)SW * SH * 3, 114);
  cpu_letterbox_rgb(img640.data(), w640, h640, frame1080.data(), SW, SH, 114);

  if (mode == "verify") {
    ModelA ma;
    ModelB mb;
    if (!ma.init(mdata) || !mb.init(mdata, true)) { std::printf("ERROR: init fail\n"); return 1; }
    rknn_input in{};
    in.index = 0; in.type = RKNN_TENSOR_UINT8; in.fmt = RKNN_TENSOR_NHWC;
    in.size = (uint32_t)img640.size(); in.buf = img640.data(); in.pass_through = 0;
    rknn_inputs_set(ma.ctx, 1, &in);
    rknn_run(ma.ctx, nullptr);
    rknn_output outs[9]{};
    for (int i = 0; i < 9; ++i) { outs[i].index = i; outs[i].want_float = 1; }
    rknn_outputs_get(ma.ctx, 9, outs, nullptr);
    const float* fptrs[9];
    for (int i = 0; i < 9; ++i) fptrs[i] = (const float*)outs[i].buf;
    auto det_a = sort_boxes_canonical(post_full_float(fptrs, ma.out_attrs, 640, 640));

    std::memcpy(mb.in_mem->virt_addr, img640.data(), img640.size());
    rknn_mem_sync(mb.ctx, mb.in_mem, RKNN_MEMORY_SYNC_TO_DEVICE);
    rknn_run(mb.ctx, nullptr);
    const int8_t* iptrs[9];
    for (int i = 0; i < 9; ++i) {
      rknn_mem_sync(mb.ctx, mb.out_mems[i], RKNN_MEMORY_SYNC_FROM_DEVICE);
      iptrs[i] = (const int8_t*)mb.out_mems[i]->virt_addr;
    }
    auto det_b = sort_boxes_canonical(post_int8_lazy(iptrs, mb.out_layouts, 640, 640));
    print_boxes("Path A (full float)", det_a);
    print_boxes("Path B (int8 lazy)", det_b);
    rknn_outputs_release(ma.ctx, 9, outs);
    ma.release();
    mb.release();
    return 0;
  }

  std::printf("Unknown mode: %s\n", mode.c_str());
  return 2;
}
