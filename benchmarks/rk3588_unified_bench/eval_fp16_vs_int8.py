#!/usr/bin/env python3
"""Step 5: Exact FP16 vs INT8 accuracy, per-tensor numerical consistency & latency on 143 real PPE6 val images."""
import glob
import json
import os
import statistics
import time

import cv2
import numpy as np
from rknnlite.api import RKNNLite

IMG_SIZE = (640, 640)
CONF = 0.001
IOU_NMS = 0.7
MAX_DET = 300
OP_CONF = 0.25
OP_IOU = 0.50

DATA_IMG = "/home/orangepi/rk3588_unified_bench/ppe6_val/images/val"
DATA_LBL = "/home/orangepi/rk3588_unified_bench/ppe6_val/labels/val"
MODEL_FP16 = "/home/orangepi/vira/models/best_rknnopt_fp16.rknn"
MODEL_INT8 = "/home/orangepi/vira/models/best_rknnopt_int8.rknn"
OUT_JSON = "/home/orangepi/rk3588_unified_bench/step5_fp16_vs_int8.json"

HEAD_NAMES = [
    "H0_P3_box(64,80,80)",
    "H0_P3_cls(6,80,80)",
    "H0_P3_sum(1,80,80)",
    "H1_P4_box(64,40,40)",
    "H1_P4_cls(6,40,40)",
    "H1_P4_sum(1,40,40)",
    "H2_P5_box(64,20,20)",
    "H2_P5_cls(6,20,20)",
    "H2_P5_sum(1,20,20)",
]


def dfl(position):
    n, c, h, w = position.shape
    mc = c // 4
    x = position.reshape(n, 4, mc, h, w).astype(np.float32)
    e = np.exp(x - x.max(axis=2, keepdims=True))
    y = e / e.sum(axis=2, keepdims=True)
    acc = np.arange(mc, dtype=np.float32).reshape(1, 1, mc, 1, 1)
    return (y * acc).sum(axis=2)


def box_process(position):
    grid_h, grid_w = position.shape[2:4]
    col, row = np.meshgrid(np.arange(0, grid_w), np.arange(0, grid_h))
    col = col.reshape(1, 1, grid_h, grid_w)
    row = row.reshape(1, 1, grid_h, grid_w)
    grid = np.concatenate((col, row), axis=1)
    stride = np.array([IMG_SIZE[1] // grid_h, IMG_SIZE[0] // grid_w]).reshape(1, 2, 1, 1)
    position = dfl(position)
    xy = grid + 0.5 - position[:, 0:2]
    xy2 = grid + 0.5 + position[:, 2:4]
    return np.concatenate((xy * stride, xy2 * stride), axis=1)


def decode_three_head(input_data):
    boxes_out, cls_out = [], []
    ppb = len(input_data) // 3
    for i in range(3):
        boxes_out.append(box_process(input_data[ppb * i]))
        cls_out.append(input_data[ppb * i + 1])

    def flat(x):
        ch = x.shape[1]
        return x.transpose(0, 2, 3, 1).reshape(-1, ch)

    xyxy = np.concatenate([flat(x) for x in boxes_out])
    xywh = np.empty_like(xyxy)
    xywh[:, 0] = (xyxy[:, 0] + xyxy[:, 2]) / 2
    xywh[:, 1] = (xyxy[:, 1] + xyxy[:, 3]) / 2
    xywh[:, 2] = xyxy[:, 2] - xyxy[:, 0]
    xywh[:, 3] = xyxy[:, 3] - xyxy[:, 1]
    cls = np.concatenate([flat(x) for x in cls_out])
    return xywh.astype(np.float32), cls.astype(np.float32)


def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    h, w = im.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw = (new_shape[1] - nw) / 2
    dh = (new_shape[0] - nh) / 2
    if (w, h) != (nw, nh):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (left, top)


def nms_classwise(xywh, scores, conf_thres=CONF, iou_thr=IOU_NMS, max_det=MAX_DET):
    boxes = np.empty_like(xywh)
    boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
    boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
    boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
    boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2

    ii, jj = np.where(scores > conf_thres)
    if len(ii) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    b, cf, cl = boxes[ii], scores[ii, jj], jj.astype(np.float32)

    keep = []
    for c in np.unique(cl):
        m = np.where(cl == c)[0]
        bc, cc = b[m], cf[m]
        order = cc.argsort()[::-1][:1000]  # standard max_nms cap per class for speed
        c_keep = []
        while len(order) > 0:
            i = order[0]
            c_keep.append(m[i])
            if len(c_keep) >= max_det:
                break
            rest = order[1:]
            if len(rest) == 0:
                break
            xx1 = np.maximum(bc[i, 0], bc[rest, 0])
            yy1 = np.maximum(bc[i, 1], bc[rest, 1])
            xx2 = np.minimum(bc[i, 2], bc[rest, 2])
            yy2 = np.minimum(bc[i, 3], bc[rest, 3])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            a1 = (bc[i, 2] - bc[i, 0]) * (bc[i, 3] - bc[i, 1])
            a2 = (bc[rest, 2] - bc[rest, 0]) * (bc[rest, 3] - bc[rest, 1])
            iou = inter / (a1 + a2 - inter + 1e-9)
            order = rest[iou <= iou_thr]
        keep.extend(c_keep)

    keep = np.array(keep, dtype=np.int64)
    if len(keep) > max_det:
        top_idx = np.argsort(cf[keep])[::-1][:max_det]
        keep = keep[top_idx]
    return np.concatenate([b[keep], cf[keep, None], cl[keep, None]], axis=1)


def box_iou_matrix(a, b):
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def compute_ap_101(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapz(np.interp(x, mrec, mpre), x))


def load_dataset():
    img_paths = sorted(
        p for p in glob.glob(os.path.join(DATA_IMG, "*"))
        if os.path.splitext(p)[1].lower() in (".jpg", ".jpeg", ".png")
    )
    items = []
    n_gt_total = 0
    for p in img_paths:
        im_bgr = cv2.imread(p)
        if im_bgr is None:
            continue
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        h, w = im_rgb.shape[:2]
        lb, r, (left, top) = letterbox(im_rgb, IMG_SIZE)
        stem = os.path.splitext(os.path.basename(p))[0]
        lbl_path = os.path.join(DATA_LBL, stem + ".txt")
        gts = []
        if os.path.exists(lbl_path):
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    c = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:5])
                    x1 = (xc - bw / 2.0) * w
                    y1 = (yc - bh / 2.0) * h
                    x2 = (xc + bw / 2.0) * w
                    y2 = (yc + bh / 2.0) * h
                    gts.append([x1, y1, x2, y2, c])
        gts = np.array(gts, dtype=np.float32) if gts else np.zeros((0, 5), dtype=np.float32)
        n_gt_total += len(gts)
        items.append({
            "name": os.path.basename(p),
            "w": w, "h": h,
            "inp": lb[None, ...],
            "r": r, "left": left, "top": top,
            "gts": gts,
        })
    return items, n_gt_total


def run_model(model_path, items, tag):
    rk = RKNNLite()
    assert rk.load_rknn(model_path) == 0, f"load fail: {model_path}"
    assert rk.init_runtime(core_mask=RKNNLite.NPU_CORE_0) == 0, f"init fail: {model_path}"
    # Warmup
    for i in range(5):
        _ = rk.inference(inputs=[items[i % len(items)]["inp"]], data_format="nhwc")

    times_ms = []
    dets_all = []
    nan_inf = 0
    for idx_it, it in enumerate(items):
        t0 = time.perf_counter()
        outs = rk.inference(inputs=[it["inp"]], data_format="nhwc")
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
        for o in outs:
            if not np.isfinite(o).all():
                nan_inf += 1
        xywh, cls_scores = decode_three_head(outs)
        det = nms_classwise(xywh, cls_scores, CONF, IOU_NMS, MAX_DET)
        if len(det) > 0:
            # Map back to original image pixels
            det[:, [0, 2]] = np.clip((det[:, [0, 2]] - it["left"]) / it["r"], 0, it["w"])
            det[:, [1, 3]] = np.clip((det[:, [1, 3]] - it["top"]) / it["r"], 0, it["h"])
        dets_all.append(det)
        if (idx_it + 1) % 35 == 0 or (idx_it + 1) == len(items):
            print(f"    [{tag}] {idx_it + 1}/{len(items)} done (last npu={times_ms[-1]:.1f}ms)", flush=True)

    rk.release()
    arr = np.array(times_ms)
    stats = {
        "tag": tag,
        "model_size_mib": os.path.getsize(model_path) / (1024.0 * 1024.0),
        "nan_inf_tensors": nan_inf,
        "npu_mean_ms": float(arr.mean()),
        "npu_p50_ms": float(np.percentile(arr, 50)),
        "npu_p95_ms": float(np.percentile(arr, 95)),
        "npu_min_ms": float(arr.min()),
        "npu_max_ms": float(arr.max()),
    }
    return dets_all, stats


def evaluate_map(items, dets_all, num_classes=6):
    iouv = np.linspace(0.50, 0.95, 10)
    ap_mat = np.zeros((num_classes, len(iouv)), dtype=np.float64)
    gt_counts = np.zeros(num_classes, dtype=np.int64)

    # Operating point P/R/F1 at conf=0.25, IoU=0.50
    tp_op = fp_op = fn_op = 0

    for c in range(num_classes):
        preds_c = []
        gt_by_img = {}
        n_gt_c = 0
        for idx, it in enumerate(items):
            g = it["gts"]
            gc = g[g[:, 4] == c, :4] if len(g) else np.zeros((0, 4), dtype=np.float32)
            gt_by_img[idx] = gc
            n_gt_c += len(gc)
            d = dets_all[idx]
            if len(d):
                dc = d[d[:, 5] == c]
                for row in dc:
                    preds_c.append((float(row[4]), idx, row[:4]))
        gt_counts[c] = n_gt_c

        if n_gt_c == 0 or len(preds_c) == 0:
            if n_gt_c > 0:
                fn_op += n_gt_c
            continue

        preds_c.sort(key=lambda x: x[0], reverse=True)
        n_pred = len(preds_c)
        tp_flags = np.zeros((n_pred, len(iouv)), dtype=np.float64)
        used = {idx: np.zeros((len(gc), len(iouv)), dtype=bool) for idx, gc in gt_by_img.items()}

        for p_i, (score, idx, box) in enumerate(preds_c):
            gc = gt_by_img[idx]
            if len(gc) == 0:
                continue
            ious = box_iou_matrix(box[None, :], gc)[0]
            best_j = int(np.argmax(ious))
            best_iou = float(ious[best_j])
            for k, thr in enumerate(iouv):
                if best_iou >= thr and not used[idx][best_j, k]:
                    tp_flags[p_i, k] = 1.0
                    used[idx][best_j, k] = True

        # Operating point conf>=0.25, iou=0.50 (k=0)
        op_mask = np.array([x[0] >= OP_CONF for x in preds_c], dtype=bool)
        tp_c = int(tp_flags[op_mask, 0].sum())
        fp_c = int(op_mask.sum() - tp_c)
        fn_c = int(n_gt_c - tp_c)
        tp_op += tp_c
        fp_op += fp_c
        fn_op += fn_c

        # AP per IoU threshold
        tpc = np.cumsum(tp_flags, axis=0)
        fpc = np.cumsum(1.0 - tp_flags, axis=0)
        rec = tpc / (n_gt_c + 1e-16)
        pre = tpc / (tpc + fpc + 1e-16)
        for k in range(len(iouv)):
            ap_mat[c, k] = compute_ap_101(rec[:, k], pre[:, k])

    valid_cls = gt_counts > 0
    ap50_per_cls = {int(c): float(ap_mat[c, 0]) for c in range(num_classes)}
    map50 = float(ap_mat[valid_cls, 0].mean())
    map50_95 = float(ap_mat[valid_cls].mean())
    P = tp_op / (tp_op + fp_op + 1e-16)
    R = tp_op / (tp_op + fn_op + 1e-16)
    F1 = 2 * P * R / (P + R + 1e-16)
    return {
        "mAP50": map50,
        "mAP50_95": map50_95,
        "ap50_per_cls": ap50_per_cls,
        "gt_counts": {int(c): int(gt_counts[c]) for c in range(num_classes)},
        "op_conf": OP_CONF,
        "op_iou": OP_IOU,
        "P": float(P),
        "R": float(R),
        "F1": float(F1),
        "tp": int(tp_op),
        "fp": int(fp_op),
        "fn": int(fn_op),
    }


def tensor_consistency(items, n_imgs=50):
    rk_f = RKNNLite()
    rk_i = RKNNLite()
    assert rk_f.load_rknn(MODEL_FP16) == 0 and rk_f.init_runtime(core_mask=RKNNLite.NPU_CORE_0) == 0
    assert rk_i.load_rknn(MODEL_INT8) == 0 and rk_i.init_runtime(core_mask=RKNNLite.NPU_CORE_1) == 0

    sub = items[:n_imgs]
    cos_list = [[] for _ in range(9)]
    mae_list = [[] for _ in range(9)]
    maxerr_list = [0.0 for _ in range(9)]
    nan_inf_f = 0
    nan_inf_i = 0

    for it in sub:
        of = rk_f.inference(inputs=[it["inp"]], data_format="nhwc")
        oi = rk_i.inference(inputs=[it["inp"]], data_format="nhwc")
        for idx in range(9):
            a = of[idx].astype(np.float64).ravel()
            b = oi[idx].astype(np.float64).ravel()
            if not np.isfinite(a).all():
                nan_inf_f += 1
            if not np.isfinite(b).all():
                nan_inf_i += 1
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            cos = float(np.dot(a, b) / denom) if denom > 0 else 1.0
            diff = np.abs(a - b)
            cos_list[idx].append(cos)
            mae_list[idx].append(float(diff.mean()))
            mx = float(diff.max())
            if mx > maxerr_list[idx]:
                maxerr_list[idx] = mx

    rk_f.release()
    rk_i.release()

    report = []
    for idx in range(9):
        report.append({
            "index": idx,
            "name": HEAD_NAMES[idx],
            "cos_mean": float(np.mean(cos_list[idx])),
            "cos_min": float(np.min(cos_list[idx])),
            "mae_mean": float(np.mean(mae_list[idx])),
            "max_abs_err": float(maxerr_list[idx]),
        })
    return {
        "n_imgs": len(sub),
        "nan_inf_fp16": nan_inf_f,
        "nan_inf_int8": nan_inf_i,
        "tensors": report,
    }


def main():
    items, n_gt = load_dataset()
    print(f"[DATA] Loaded {len(items)} images, {n_gt} GT boxes", flush=True)

    print("[PHASE A] Running FP16 solo (NPU_CORE_0)...", flush=True)
    dets_f, stats_f = run_model(MODEL_FP16, items, "FP16")
    eval_f = evaluate_map(items, dets_f)
    print(f"  FP16 mAP50={eval_f['mAP50']:.4f} mAP50-95={eval_f['mAP50_95']:.4f} "
          f"P={eval_f['P']:.4f} R={eval_f['R']:.4f} F1={eval_f['F1']:.4f} "
          f"NPU={stats_f['npu_mean_ms']:.2f}ms (P50={stats_f['npu_p50_ms']:.2f}, P95={stats_f['npu_p95_ms']:.2f})",
          flush=True)

    print("[PHASE B] Running INT8 solo (NPU_CORE_0)...", flush=True)
    dets_i, stats_i = run_model(MODEL_INT8, items, "INT8")
    eval_i = evaluate_map(items, dets_i)
    print(f"  INT8 mAP50={eval_i['mAP50']:.4f} mAP50-95={eval_i['mAP50_95']:.4f} "
          f"P={eval_i['P']:.4f} R={eval_i['R']:.4f} F1={eval_i['F1']:.4f} "
          f"NPU={stats_i['npu_mean_ms']:.2f}ms (P50={stats_i['npu_p50_ms']:.2f}, P95={stats_i['npu_p95_ms']:.2f})",
          flush=True)

    print("[PHASE C] Per-tensor consistency (50 images, FP16 vs INT8)...", flush=True)
    cons = tensor_consistency(items, n_imgs=50)
    for t in cons["tensors"]:
        print(f"  out[{t['index']}] {t['name']:20s} cos_mean={t['cos_mean']:.5f} cos_min={t['cos_min']:.5f} "
              f"MAE={t['mae_mean']:.5f} MaxErr={t['max_abs_err']:.4f}", flush=True)

    out = {
        "n_images": len(items),
        "n_gt": n_gt,
        "fp16": {"perf": stats_f, "eval": eval_f},
        "int8": {"perf": stats_i, "eval": eval_i},
        "consistency": cons,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[SAVED] {OUT_JSON}", flush=True)
    print(f"[DELTA] d_mAP50={eval_i['mAP50'] - eval_f['mAP50']:+.4f} "
          f"d_mAP50_95={eval_i['mAP50_95'] - eval_f['mAP50_95']:+.4f} "
          f"size_drop={100.0*(1.0 - stats_i['model_size_mib']/stats_f['model_size_mib']):.1f}% "
          f"speedup={stats_f['npu_mean_ms']/stats_i['npu_mean_ms']:.2f}x", flush=True)
    print("[PER_CLASS AP50]")
    for c in range(6):
        af = eval_f["ap50_per_cls"][c]
        ai = eval_i["ap50_per_cls"][c]
        ng = eval_f["gt_counts"][c]
        print(f"  cls {c} (gt={ng:4d}): FP16={af:.4f} INT8={ai:.4f} delta={ai-af:+.4f}")


if __name__ == "__main__":
    main()
