# -*- coding: utf-8 -*-
"""车辆自动计数核心（毕业设计功能扩展模块）.

基于开源项目 Ultralytics (https://github.com/ultralytics/ultralytics)
的 `ultralytics.solutions.ObjectCounter` 做子类化功能扩展，复用其：
    - YOLO 模型加载与 `model.track(persist=True)` 多目标跟踪（ByteTrack/BoT-SORT）
    - shapely 线段相交过线判定与方向（IN/OUT）判别
    - 跟踪历史、画框标注（SolutionAnnotator）

在原始方案之上扩展的新功能：
    1. 车辆类别过滤：仅统计 COCO 的 car / motorcycle / bus / truck
    2. 过线防抖：轨迹累计帧数达到 min_streak 才允许判定，抑制 ID 闪现误计数
    3. 过线事件流：逐条记录帧号、视频时刻、track_id、类别、方向、过线帧质心坐标
    4. 分时段流量统计：按 slot_seconds 时间桶聚合各方向/各车型流量
    5. 断面峰值同时通过量、单车平均停留时长等交通断面指标
    6. 报告导出：过线明细 CSV（UTF-8-SIG，Excel 可直接打开）+ 汇总 JSON
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime

import cv2
import torch

from ultralytics.solutions.object_counter import ObjectCounter

# COCO 数据集中的车辆类别
VEHICLE_CLASS_IDS = (2, 3, 5, 7)
CLASS_ZH = {"car": "小汽车", "motorcycle": "摩托车", "bus": "公交车", "truck": "卡车",
            "in": "正向(下/右)", "out": "反向(上/左)"}


class VehicleCounter(ObjectCounter):
    """面向 Traffic 场景的车辆过线计数器（扩展自 ObjectCounter）。

    Args:
        min_streak (int): 防抖阈值，轨迹至少积累多少帧后才允许判定过线。
        slot_seconds (float): 分时段流量统计的桶宽度（秒）。
        fps_hint (float): 视频帧率，用于把帧号换算成视频时刻（由 app 注入）。
        **kwargs: 透传给 BaseSolution / SolutionConfig 的全部参数
            （model、conf、device、tracker、region、show、verbose、line_width 等）。

    Examples:
        >>> vc = VehicleCounter(model="yolo11n.pt", region=[(0, 300), (1280, 300)])
        >>> for frame in frames:
        ...     result = vc(frame)  # result.plot_im 为标注帧
        >>> vc.export_reports("report.csv", "summary.json")
    """

    def __init__(self, min_streak: int = 3, slot_seconds: float = 60.0, fps_hint: float = 30.0, **kwargs):
        kwargs.setdefault("classes", list(VEHICLE_CLASS_IDS))  # 扩展1：只看车辆
        kwargs.setdefault("tracker", "bytetrack.yaml")         # 扩展：默认 ByteTrack
        if kwargs.get("device") == "auto":
            kwargs["device"] = 0 if torch.cuda.is_available() else "cpu"
        super().__init__(**kwargs)
        self.min_streak = int(min_streak)
        self.slot_seconds = max(float(slot_seconds), 1e-3)
        self.fps = float(fps_hint) if fps_hint > 0 else 30.0

        self.frame_idx = 0              # 已处理帧数
        self.events: list[dict] = []    # 扩展3：过线事件流
        self.slots: dict[int, dict] = {}  # 扩展4：时间桶 -> {"start_s","IN","OUT","by_class"}
        self.peak_concurrent = 0        # 扩展5：断面峰值同时通过量
        self._dwell: dict[int, list] = {}  # track_id -> [首帧, 末帧]，用于停留时长

    # ------------------------------------------------------------------ #
    # 扩展 2/3：防抖 + 事件记录（包裹父类的过线判定）
    # ------------------------------------------------------------------ #
    def count_objects(self, current_centroid, track_id, prev_position, cls):
        if prev_position is None or track_id in self.counted_ids:
            return
        # 防抖：轨迹太短（新出现/闪现的 ID）不做过线判定
        if len(self.track_history[track_id]) < self.min_streak:
            return
        in_before, out_before = self.in_count, self.out_count
        super().count_objects(current_centroid, track_id, prev_position, cls)
        if self.in_count == in_before and self.out_count == out_before:
            return
        direction = "IN" if self.in_count > in_before else "OUT"
        name = self.names[cls]
        t = self.frame_idx / self.fps
        slot = int(t // self.slot_seconds)
        rec = self.slots.setdefault(slot, {"start_s": slot * self.slot_seconds,
                                           "IN": 0, "OUT": 0, "by_class": Counter()})
        rec[direction] += 1
        rec["by_class"][name] += 1
        self.events.append({
            "frame": self.frame_idx,
            "video_time_s": round(t, 2),
            "track_id": int(track_id),
            "class": name,
            "class_zh": CLASS_ZH.get(name, name),
            "direction": direction,
            "direction_zh": CLASS_ZH["in"] if direction == "IN" else CLASS_ZH["out"],
            "cross_x": round(float(current_centroid[0]), 1),
            "cross_y": round(float(current_centroid[1]), 1),
        })

    # ------------------------------------------------------------------ #
    # 扩展 5：峰值/停留统计 + 顶部信息条
    # ------------------------------------------------------------------ #
    def process(self, im0):
        result = super().process(im0)
        self.frame_idx += 1
        now = self.frame_idx / self.fps
        info = f"t={int(now) // 60:02d}:{now % 60:04.1f}  vehicles={len(self.track_ids)}  peak={self.peak_concurrent}"
        if len(self.track_ids) > self.peak_concurrent:
            self.peak_concurrent = len(self.track_ids)
        for tid in self.track_ids:
            d = self._dwell.get(tid)
            if d is None:
                self._dwell[tid] = [self.frame_idx, self.frame_idx]
            else:
                d[1] = self.frame_idx
        h = im0.shape[0]
        fs = max(0.5, h / 1600.0)
        (tw, th), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        pad = max(6, h // 90)
        # 状态条只占左侧宽度，避免遮挡父类显示在右上角的分车型面板
        cv2.rectangle(result.plot_im, (0, 0), (tw + pad * 2, th + pad * 2), (0, 0, 0), -1)
        cv2.putText(result.plot_im, info, (pad, pad + th),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
        return result

    # ------------------------------------------------------------------ #
    # 扩展 6：报表
    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        by_class = {k: {"IN": v["IN"], "OUT": v["OUT"]} for k, v in self.classwise_count.items()}
        dwells = [(e - s + 1) / self.fps for s, e in self._dwell.values()]
        slots = [{"slot_start_s": r["start_s"], "IN": r["IN"], "OUT": r["OUT"],
                  "total": r["IN"] + r["OUT"], "by_class": dict(r["by_class"])}
                 for _, r in sorted(self.slots.items())]
        return {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "model": str(self.CFG["model"]),
            "tracker": str(self.CFG["tracker"]),
            "device": str(self.CFG["device"]),
            "conf": self.CFG["conf"],
            "min_streak": self.min_streak,
            "count_line": [list(map(int, p)) for p in self.region] if self.region else None,
            "processed_frames": self.frame_idx,
            "video_fps": round(self.fps, 3),
            "video_duration_s": round(self.frame_idx / self.fps, 1),
            "total_IN": self.in_count,
            "total_OUT": self.out_count,
            "total_crossings": self.in_count + self.out_count,
            "unique_tracks_seen": len(self._dwell),
            "peak_concurrent": self.peak_concurrent,
            "avg_dwell_s": round(sum(dwells) / len(dwells), 2) if dwells else 0.0,
            "by_class": by_class,
            "slots": slots,
        }

    def print_summary(self) -> None:
        s = self.summary()
        print("\n" + "=" * 52)
        print("  车辆过线计数报告 (Vehicle Counting Report)")
        print("=" * 52)
        print(f"模型: {s['model']}  跟踪器: {s['tracker']}  device: {s['device']}")
        print(f"计数线: {s['count_line']}")
        print(f"处理帧数: {s['processed_frames']}  视频时长: {s['video_duration_s']}s @ {s['video_fps']}fps")
        print(f"总过线: {s['total_crossings']}  (正向 IN={s['total_IN']} / 反向 OUT={s['total_OUT']})")
        print(f"见过车辆总数(唯一轨迹): {s['unique_tracks_seen']}  峰值同框: {s['peak_concurrent']}  平均停留: {s['avg_dwell_s']}s")
        print("-" * 52)
        print("分车型统计:")
        for name, c in sorted(s["by_class"].items(), key=lambda kv: -(kv[1]["IN"] + kv[1]["OUT"])):
            print(f"  {CLASS_ZH.get(name, name):<6s} IN={c['IN']:<4d} OUT={c['OUT']:<4d} 合计={c['IN'] + c['OUT']}")
        if s["slots"]:
            print("分时段流量:")
            for r in s["slots"]:
                m, sec = divmod(int(r["slot_start_s"]), 60)
                print(f"  [{m:02d}:{sec:02d}] IN={r['IN']:<4d} OUT={r['OUT']:<4d} 合计={r['total']}")
        print("=" * 52)

    def export_reports(self, csv_path: str, json_path: str | None = None) -> None:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["帧号", "视频时刻(秒)", "轨迹ID", "类别", "类别中文", "方向", "方向说明", "过线帧质心X", "过线帧质心Y"])
            for e in self.events:
                w.writerow([e["frame"], e["video_time_s"], e["track_id"], e["class"], e["class_zh"],
                            e["direction"], e["direction_zh"], e["cross_x"], e["cross_y"]])
        if json_path:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(self.summary(), f, ensure_ascii=False, indent=2)
