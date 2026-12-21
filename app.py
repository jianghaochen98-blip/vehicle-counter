# -*- coding: utf-8 -*-
"""基于 YOLO11 + ByteTrack 的车辆自动计数系统 —— 应用入口.

在原开源项目 Ultralytics 的 ObjectCounter 方案（counter.py 中子类化扩展）之上，
提供完整的可交付应用：视频文件 / 摄像头 / RTSP 流三选一输入，
实时在画面叠加计数线与 IN/OUT 计数面板，输出标注视频 + 过线明细 CSV + 汇总 JSON。

用法示例：
    python app.py --source traffic.mp4 --line 0 360 1280 360
    python app.py --source 0                     # 本机摄像头
    python app.py --source rtsp://... --no-save --show
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # 避免 torch/OpenCV 的 libiomp5 重复加载告警

import cv2

from counter import VehicleCounter

def source_label(source):
    return "stream" if "://" in source else source


def parse_args():
    p = argparse.ArgumentParser(description="车辆自动计数系统 (Ultralytics YOLO + ByteTrack)")
    p.add_argument("--source", "-s", required=True, help="视频文件 / 摄像头编号(如 0) / RTSP 流地址")
    p.add_argument("--model", "-m", default="yolo11n.pt", help="YOLO 权重 (默认 yolo11n.pt, 自动下载)")
    p.add_argument("--device", "-d", default="auto", help="auto / cpu / 0")
    p.add_argument("--line", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), default=None,
                   help="计数线两端点像素坐标, 默认取画面中部水平线")
    p.add_argument("--conf", type=float, default=0.25, help="检测置信度阈值")
    p.add_argument("--tracker", default="bytetrack.yaml", help="跟踪器配置 (bytetrack.yaml / botsort.yaml)")
    p.add_argument("--min-streak", type=int, default=3, help="防抖: 轨迹累计帧数达到该值才判定过线")
    p.add_argument("--slot-seconds", type=float, default=60.0, help="分时段流量桶宽(秒)")
    p.add_argument("--show", action="store_true", help="实时显示处理窗口 (按 q 退出)")
    p.add_argument("--save", dest="save", action="store_true", default=True, help="保存标注视频 (默认开)")
    p.add_argument("--no-save", dest="save", action="store_false", help="不保存标注视频")
    p.add_argument("--outdir", default="output", help="输出目录 (默认 ./output)")
    p.add_argument("--imgsz", type=int, default=640, help="推理输入尺寸")
    return p.parse_args()


def open_source(source: str):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        sys.exit(f"[错误] 无法打开输入源: {source_label(source)}")
    return cap


def main():
    args = parse_args()
    cap = open_source(args.source)
    ok, first = cap.read()
    if not ok:
        sys.exit("[错误] 输入源读不到画面")
    h, w = first.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    line = args.line or [0, int(h * 0.55), w, int(h * 0.55)]
    region = [(line[0], line[1]), (line[2], line[3])]

    label = source_label(args.source)
    stem = "camera" if label.isdigit() else os.path.splitext(os.path.basename(label))[0]
    tag = time.strftime("%Y%m%d_%H%M%S")
    outdir = os.path.abspath(args.outdir)
    os.makedirs(outdir, exist_ok=True)
    out_video = os.path.join(outdir, f"{stem}_{tag}_counted.mp4") if args.save else None
    csv_path = os.path.join(outdir, f"{stem}_{tag}_events.csv")
    json_path = os.path.join(outdir, f"{stem}_{tag}_summary.json")

    print(f"[配置] source={label}  分辨率={w}x{h}  fps={fps:.1f}  总帧={total or '未知'}")
    print(f"[配置] 计数线: ({line[0]},{line[1]}) -> ({line[2]},{line[3]})  tracker={args.tracker}  conf={args.conf}")

    vc = VehicleCounter(model=args.model, conf=args.conf, device=args.device, tracker=args.tracker,
                        region=region, show=args.show, verbose=False, fps_hint=fps,
                        min_streak=args.min_streak, slot_seconds=args.slot_seconds, imgsz=args.imgsz)

    writer = None
    if out_video:
        writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            cap.release()
            sys.exit(f"[错误] 无法创建标注视频: {out_video}")

    frame = first
    n = 0
    t0 = time.time()
    try:
        while ok:
            result = vc(frame)
            if writer is not None:
                writer.write(result.plot_im)
            n += 1
            if n % 100 == 0:
                sp = n / (time.time() - t0)
                print(f"  进度 {n}/{total or '?'} 帧  ({sp:.1f} FPS)  当前计数 IN={vc.in_count} OUT={vc.out_count}")
            if args.show and cv2.waitKey(1) & 0xFF == ord("q"):
                print("[提示] 用户按键退出")
                break
            ok, frame = cap.read()
    except KeyboardInterrupt:
        print("\n[提示] Ctrl+C 中断, 正在输出已完成部分的报表…")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    vc.print_summary()
    vc.export_reports(csv_path, json_path)
    print(f"[输出] 标注视频: {out_video or '(未保存)'}")
    print(f"[输出] 过线明细: {csv_path}")
    print(f"[输出] 汇总JSON: {json_path}")
    el = time.time() - t0
    print(f"[性能] 共处理 {n} 帧, 耗时 {el:.1f}s, 平均 {n / max(el, 1e-6):.1f} FPS")


if __name__ == "__main__":
    main()
