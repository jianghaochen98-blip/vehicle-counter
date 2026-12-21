# -*- coding: utf-8 -*-
"""计数准确性验证：用合成视频的人工真值(GT)对照系统自动计数.

运行：python verify.py
流程：读取 synthetic_gt.json 的真值过线事件 → 用同一计数线跑 VehicleCounter
     → 输出总命中率与逐事件对照表，并保存 output/verify_report.json。
"""

from __future__ import annotations

import json
import os

import cv2

from counter import VehicleCounter

HERE = os.path.dirname(os.path.abspath(__file__))
GT = os.path.join(HERE, "samples", "synthetic_gt.json")


def main():
    if not os.path.isfile(GT):
        raise SystemExit("缺少 samples/synthetic_gt.json，请先运行 python make_test_video.py。")
    with open(GT, encoding="utf-8") as gt_file:
        meta = json.load(gt_file)
    video = os.path.join(os.path.dirname(GT), meta["video"])
    if not os.path.isfile(video):
        raise SystemExit(f"缺少合成视频 {video}，请先运行 python make_test_video.py。")
    x1, y1, x2, y2 = meta["line"]
    cap = cv2.VideoCapture(video)
    try:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"无法解码合成视频 {video}，请重新生成。")
        vc = VehicleCounter(model="yolo11n.pt", conf=0.2, device="auto",
                            region=[(x1, y1), (x2, y2)], show=False, verbose=False,
                            fps_hint=meta["fps"], min_streak=3, slot_seconds=30.0)
        n = 0
        while ok:
            vc(frame)
            n += 1
            ok, frame = cap.read()
    finally:
        cap.release()

    sys_events = vc.events
    gt_events = meta["events"]
    print(f"\n处理帧数: {n}")
    print(f"真值过线:  IN={meta['gt_IN']}  OUT={meta['gt_OUT']}  合计={len(gt_events)}")
    print(f"系统计数:  IN={vc.in_count}  OUT={vc.out_count}  合计={len(sys_events)}")

    # 逐真值事件匹配：同方向 & 时间差<=1.5s 的系统事件视为命中
    used, matched = set(), 0
    rows = []
    for g in gt_events:
        hit = next((i for i, e in enumerate(sys_events)
                    if i not in used and e["direction"] == g["direction"]
                    and abs(e["video_time_s"] - g["cross_time_s"]) <= 1.5), None)
        if hit is not None:
            used.add(hit)
            matched += 1
        rows.append({"gt_id": g["id"], "gt_direction": g["direction"], "gt_time_s": g["cross_time_s"],
                     "hit": hit is not None,
                     "sys_time_s": sys_events[hit]["video_time_s"] if hit is not None else None,
                     "sys_track_id": sys_events[hit]["track_id"] if hit is not None else None})
    extra = [e for i, e in enumerate(sys_events) if i not in used]
    recall = matched / max(len(gt_events), 1)
    precision = matched / max(len(sys_events), 1)
    print(f"命中: {matched}/{len(gt_events)}  (Recall={recall:.1%})  多余计数={len(extra)} (Precision={precision:.1%})")
    print("-" * 72)
    print(f"{'GT车辆':>6} {'方向':>4} {'GT时刻':>8} {'命中':>4} {'系统时刻':>9} {'系统ID':>7}")
    for r in rows:
        t = f"{r['sys_time_s']:.2f}s" if r["sys_time_s"] is not None else "-"
        tid = str(r["sys_track_id"]) if r["sys_track_id"] is not None else "-"
        print(f"{r['gt_id']:>6d} {r['gt_direction']:>4s} {r['gt_time_s']:>7.2f}s"
              f" {'Y' if r['hit'] else 'N':>4} {t:>9} {tid:>7}")

    out = os.path.join(HERE, "output")
    os.makedirs(out, exist_ok=True)
    report = {"gt_total": len(gt_events), "gt_IN": meta["gt_IN"], "gt_OUT": meta["gt_OUT"],
              "sys_total": len(sys_events), "sys_IN": vc.in_count, "sys_OUT": vc.out_count,
              "matched": matched, "recall": round(recall, 3), "precision": round(precision, 3),
              "extra_events": extra, "rows": rows, "summary": vc.summary()}
    path = os.path.join(out, "verify_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n[输出] 验证报告: {path}")


if __name__ == "__main__":
    main()
