# -*- coding: utf-8 -*-
"""生成带“计数真值”的合成车流视频（用于验证计数准确性）.

思路（全部使用真实图像素材，避免手绘图不被检测器识别）：
  1. 从真实公路视频抽取一帧作背景，用 YOLO 检测其中车辆并裁剪出车辆贴图(sprite)；
  2. 用 OpenCV inpaint 抹掉背景中的原车，得到干净道路；
  3. 让贴图沿透视路径行驶（靠近镜头=变大下移，远离=变小上移），每辆车恰好过计数线一次；
  4. 解析式记录每辆车的过线帧与方向 => synthetic_gt.json（真值），供 verify.py 对比系统计数。

运行：python make_test_video.py
输出：samples/synthetic_traffic.mp4 + samples/synthetic_gt.json
"""

from __future__ import annotations

import json
import os

import cv2
import numpy as np
import torch
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
BG_SRC = os.path.join(HERE, "samples", "Alaskan_Way_Viaduct_timelapse.webm")
OUT_VID = os.path.join(HERE, "samples", "synthetic_traffic.mp4")
OUT_GT = os.path.join(HERE, "samples", "synthetic_gt.json")

W, H, FPS, SECS = 1920, 1080, 30, 22.0
VP = (int(W * 0.52), int(H * 0.40))   # 消失点（道路远处汇聚点）
LINE_Y = int(H * 0.72)                # 计数线（水平），y 越过它即计一次
N_FRAMES = int(FPS * SECS)


def feather_alpha(shape):
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    m[2:h - 2, 2:w - 2] = 255
    return cv2.GaussianBlur(m, (5, 5), 0).astype(np.float32)[..., None] / 255.0


def get_sprites(model, frame):
    """检测并裁剪真实车辆贴图（预放大到可用尺寸），同时把背景 inpaint 干净."""
    r = model.predict(frame, device="cuda:0" if torch.cuda.is_available() else "cpu", verbose=False)[0]
    bg = frame.copy()
    hole = np.zeros((H, W), np.uint8)
    sprites = []
    order = sorted(r.boxes, key=lambda b: -float(b.conf.item()))
    for b in order:
        if int(b.cls.item()) != 2 or float(b.conf.item()) < 0.4:  # 只取 car
            continue
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        x1, y1 = max(0, x1 - 6), max(0, y1 - 6)
        x2, y2 = min(W, x2 + 6), min(H, y2 + 12)
        if x2 - x1 < 40:
            continue
        crop = frame[y1:y2, x1:x2].copy()
        ch, cw = crop.shape[:2]
        if ch < 130:  # 小目标贴图预放大，保证在视频任意缩放级别下仍可检测
            z = 130 / ch
            crop = cv2.resize(crop, (int(cw * z), int(ch * z)), interpolation=cv2.INTER_CUBIC)
            ch, cw = crop.shape[:2]
        if cw > 700:  # 大贴图先归一，避免贴回画面过大
            z = 700 / cw
            crop = cv2.resize(crop, (700, int(ch * z)), interpolation=cv2.INTER_AREA)
        sprites.append({"img": crop, "a": feather_alpha(crop.shape),
                        "anchor": (crop.shape[1] // 2, crop.shape[0] // 2),
                        "ref": 260 / crop.shape[1]})  # 归一显示宽度, 近处约 260*sc 像素
        cv2.rectangle(hole, (x1, y1), (x2, y2), 255, -1)
    bg = cv2.inpaint(bg, hole, 4, cv2.INPAINT_TELEA)
    if not sprites:  # 兜底：没有可裁车辆时用一块深色矩形
        s = np.full((140, 220, 3), 60, np.uint8)
        sprites = [{"img": s, "a": feather_alpha(s.shape), "anchor": (110, 70)}]
    return bg, sprites


def paste(canvas, spr, cx, cy, scale):
    scale = scale * spr.get("ref", 1.0)
    img = cv2.resize(spr["img"], None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    a = cv2.resize(spr["a"], (img.shape[1], img.shape[0]))
    ax, ay = int(spr["anchor"][0] * scale), int(spr["anchor"][1] * scale)
    x1, y1, x2, y2 = cx - ax, cy - ay, cx - ax + img.shape[1], cy - ay + img.shape[0]
    if y2 <= 0 or x2 <= 0 or y1 >= canvas.shape[0] or x1 >= canvas.shape[1]:
        return
    sx1, sy1, sx2, sy2 = max(0, x1), max(0, y1), min(canvas.shape[1], x2), min(canvas.shape[0], y2)
    dx1, dy1 = sx1 - x1, sy1 - y1
    crop = img[dy1:dy1 + sy2 - sy1, dx1:dx1 + sx2 - sx1]
    am = a[dy1:dy1 + sy2 - sy1, dx1:dx1 + sx2 - sx1][..., None]
    roi = canvas[sy1:sy2, sx1:sx2].astype(np.float32)
    canvas[sy1:sy2, sx1:sx2] = (roi * (1 - am) + crop.astype(np.float32) * am).astype(np.uint8)


def path_xy(i, t, lx, direction):
    """t∈[0,1] -> 车辆中心坐标与尺度. OUT=由近及远(上移缩小), IN=由远及近(下移放大)."""
    wob = (i % 2 * 2 - 1) * 40
    if direction == "OUT":
        y = H * 1.02 + (VP[1] - H * 1.02) * t
        x = lx + (VP[0] + wob - lx) * t
        sc = 1.5 + (0.22 - 1.5) * t
    else:
        y = VP[1] + (H * 1.02 - VP[1]) * t
        x = VP[0] + wob + (lx - VP[0] - wob) * t
        sc = 0.22 + (1.5 - 0.22) * t
    return int(x), int(y), float(sc)


def main():
    if not os.path.isfile(BG_SRC):
        raise SystemExit(f"缺少背景视频 {BG_SRC}。请按 README 的验证步骤下载原始 WebM。")
    model = YOLO(os.path.join(HERE, "yolo11n.pt"))
    cap = cv2.VideoCapture(BG_SRC)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 200)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("无法读取背景视频第 201 帧，请检查下载的 WebM 文件。")
    frame = cv2.resize(frame, (W, H))
    bg, sprites = get_sprites(model, frame)
    print(f"[素材] 裁出车辆贴图 {len(sprites)} 个，背景已 inpaint")

    lanes = [int(W * 0.20), int(W * 0.40), int(W * 0.68), int(W * 0.86)]
    # (sprite_idx, 起始帧, 持续帧数, 方向, 车道x)
    plans = [(0, 10, 160, "OUT", lanes[0]), (1, 70, 170, "IN", lanes[1]),
             (0, 140, 150, "IN", lanes[2]), (1, 200, 175, "OUT", lanes[3]),
             (0, 300, 165, "IN", lanes[0] + 60), (1, 380, 160, "OUT", lanes[1] + 40),
             (0, 450, 170, "IN", lanes[2] - 30), (1, 520, 165, "OUT", lanes[3] - 50)]

    gt = []
    for i, (si, f0, dur, direction, lx) in enumerate(plans):
        cross = None
        for k in range(dur + 1):
            x, y, sc = path_xy(i, k / dur, lx, direction)
            if cross is None and ((direction == "OUT" and y <= LINE_Y) or (direction == "IN" and y >= LINE_Y)):
                cross = f0 + k
        assert cross is not None, f"车辆{i}未过线，检查路径参数"
        gt.append({"id": i, "direction": direction, "cross_frame": cross,
                   "cross_time_s": round(cross / FPS, 2), "class": "car"})

    vw = cv2.VideoWriter(OUT_VID, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not vw.isOpened():
        raise SystemExit(f"无法创建合成视频 {OUT_VID}")
    for k in range(N_FRAMES):
        canvas = bg.copy()
        for i, (si, f0, dur, direction, lx) in enumerate(plans):
            if f0 <= k < f0 + dur:
                x, y, sc = path_xy(i, (k - f0) / dur, lx, direction)
                paste(canvas, sprites[si % len(sprites)], x, y, sc)
        vw.write(canvas)
    vw.release()

    meta = {"video": os.path.basename(OUT_VID), "fps": FPS, "line": [0, LINE_Y, W, LINE_Y], "events": gt,
            "gt_IN": sum(1 for g in gt if g["direction"] == "IN"),
            "gt_OUT": sum(1 for g in gt if g["direction"] == "OUT")}
    with open(OUT_GT, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[输出] 合成视频: {OUT_VID}  ({N_FRAMES} 帧 @ {FPS}fps)")
    print(f"[输出] 计数真值: {OUT_GT}  (计划过线 IN={meta['gt_IN']}, OUT={meta['gt_OUT']})")


if __name__ == "__main__":
    main()
