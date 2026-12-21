# -*- coding: utf-8 -*-
"""build_report.py — 将代码、运行演示及实验报告整理到一个 docx 文件中."""
import io
import os
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{BASE}/docs/车辆自动计数系统-设计与实验报告.docx"

BODY, CODE = "宋体", "Consolas"
HEAD = "微软雅黑"


def set_run(run, ascii_font=BODY, ea=BODY, size=11, bold=False, color=None):
    run.font.name = ascii_font
    r = run._element.get_or_add_rPr()
    rf = r.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        r.append(rf)
    rf.set(qn("w:eastAsia"), ea)
    run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def shade(p, hexcolor="F5F5F5"):
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hexcolor)
    pPr.append(shd)


def para(doc, text, size=11, bold=False, align=None, font=BODY, color=None, style=None):
    p = doc.add_paragraph(style=style)
    r = p.add_run(text)
    set_run(r, ascii_font="Times New Roman" if font == BODY else font, ea=font, size=size, bold=bold, color=color)
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.25
    return p


def heading(doc, text, level):
    h = doc.add_heading("", level=level)
    r = h.add_run(text)
    set_run(r, ascii_font=HEAD, ea=HEAD, size={0: 20, 1: 15, 2: 13, 3: 11.5}[level], bold=True, color=(0, 0, 0))
    h.paragraph_format.space_before = Pt(14 if level else 4)
    h.paragraph_format.space_after = Pt(8 if level else 6)
    return h


def code_block(doc, code_text, size=8):
    lines = code_text.splitlines()
    for ln in lines:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        r = p.add_run(ln if ln else " ")
        set_run(r, ascii_font=CODE, ea=BODY, size=size)
        shade(p)


def table(doc, rows, widths=None, header=True, size=10):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, cellv in enumerate(row):
            cell = t.cell(i, j)
            cell.paragraphs[0].text = ""
            r = cell.paragraphs[0].add_run(str(cellv))
            set_run(r, ascii_font="Times New Roman", ea=BODY, size=size, bold=(header and i == 0))
            cell.paragraphs[0].paragraph_format.space_after = Pt(2)
            if header and i == 0:
                shade(cell.paragraphs[0], "E8E8E8")
    if widths:
        for j, wd in enumerate(widths):
            for i in range(len(rows)):
                t.cell(i, j).width = Inches(wd)
    return t


def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)  # A4
for s in doc.sections:
    s.left_margin = s.right_margin = Inches(0.95)
    s.top_margin = s.bottom_margin = Inches(0.85)

# ============================ 封面区 ============================
para(doc, "计算机视觉课程设计 / 毕业设计", 11, align=WD_ALIGN_PARAGRAPH.CENTER, color=(96, 96, 96))
heading(doc, "基于 YOLO11 + ByteTrack 的车辆自动计数系统", 0)
para(doc, "—— 代码、运行演示与实验报告（合订本）——", 12, align=WD_ALIGN_PARAGRAPH.CENTER, color=(96, 96, 96))
para(doc, "基座开源项目：ultralytics/ultralytics（https://github.com/ultralytics/ultralytics）    报告日期：2026-12-18",
     10, align=WD_ALIGN_PARAGRAPH.CENTER, color=(96, 96, 96))

# ============================ 1 概述 ============================
heading(doc, "1  项目概述", 1)
para(doc, "本项目在 GitHub 计算机视觉开源项目 Ultralytics（YOLO 官方框架，64k+ Star，活跃维护）基础上，"
          "面向交通场景完成功能扩展，实现一个具有实际交付能力的车辆自动计数系统。系统以官方 solutions 模块的 "
          "ObjectCounter（通用物体过线计数方案）为基座，通过子类化扩展出车辆类别过滤、过线防抖、事件流记录、"
          "分时段流量、交通断面指标与报表导出等能力；输入支持视频文件 / 本机摄像头 / RTSP 流，"
          "输出标注视频、过线明细 CSV 与汇总 JSON。")
para(doc, "技术路线：YOLO11n 目标检测（COCO 预训练）→ ByteTrack 多目标跟踪（持久 ID）→ "
          "前后帧质心线段与虚拟计数线的 shapely 相交判定 → 方向判别（IN/OUT）→ 统计与报表。")
para(doc, "实验包含两部分：① 自建“合成带计数真值测试集”定量验证计数准确性（Recall/Precision 均 100%）；"
          "② 真实 4K 夜景车流视频演示，展示实际场景下的检测、跟踪与统计能力。")

# ============================ 2 环境配置 ============================
heading(doc, "2  环境配置", 1)
para(doc, "硬件平台：Windows 11，NVIDIA RTX 4060 Laptop 8GB（驱动 566.24，CUDA 12.7），Python 3.12.6。")
heading(doc, "2.1  搭建步骤（可完整复现）", 2)
code_block(doc, """python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python app.py --help""")
heading(doc, "2.2  已验证版本组合", 2)
table(doc, [
    ["组件", "版本", "说明"],
    ["ultralytics", "8.4.245", "源码 editable 安装（commit 9ab16402）"],
    ["PyTorch / torchvision", "2.14.1+cu126 / 0.29.1+cu126", "GPU 推理"],
    ["opencv-python", "5.1.0.95", "视频读写与绘制"],
    ["shapely", "2.2.0", "计数线相交判定"],
    ["numpy", "2.5.5", "数值计算"],
    ["YOLO11n 权重", "yolo11n.pt (5.4 MB)", "首次运行自动下载"],
], widths=[1.9, 2.1, 2.6])
para(doc, "环境验证：官方 demo 跑通——bus.jpg 检测输出 person+bus；对 decelera 车辆视频执行 model.track() "
          "连续输出跟踪结果，确认检测与跟踪链路可用。", 10.5)

# ============================ 3 系统设计与功能扩展 ============================
heading(doc, "3  系统设计与功能扩展", 1)
heading(doc, "3.1  与原开源项目的功能对比", 2)
table(doc, [
    ["能力项", "原项目 ObjectCounter", "本系统扩展"],
    ["目标类别", "任意 COCO 类别混合计数", "车辆类别过滤：car / motorcycle / bus / truck"],
    ["过线判定", "前后帧质心连线相交即计数", "轨迹累计帧数 ≥ min_streak 才判定（防 ID 闪现误计数）"],
    ["统计输出", "仅屏幕叠加 IN/OUT 数字", "过线事件流：帧号/视频时刻/轨迹ID/类别/方向/过线帧质心坐标"],
    ["报表导出", "无", "过线明细 CSV（UTF-8-SIG 中文表头）+ 汇总 JSON"],
    ["交通指标", "无", "分时段流量统计、断面峰值同框数、单车平均停留时长"],
    ["质量验证", "无", "合成带真值测试集 + verify.py 自动核对准确率"],
    ["输入方式", "配置文件固定", "命令行一键切换 视频/摄像头/RTSP，Ctrl+C 中断仍出报表"],
], widths=[1.25, 2.55, 2.8])
heading(doc, "3.2  模块结构", 2)
table(doc, [
    ["文件", "职责"],
    ["app.py", "应用入口：输入源解析、计数线设定、帧循环、标注视频写出、报表落盘"],
    ["counter.py", "VehicleCounter：子类化 ObjectCounter，实现全部扩展逻辑与导出接口"],
    ["make_test_video.py", "合成带计数真值测试视频（真实车辆贴图沿透视路径行驶）"],
    ["verify.py", "计数准确性验证：系统事件与人工真值逐条匹配，输出 Recall/Precision"],
], widths=[1.7, 4.9])
heading(doc, "3.3  核心计数算法", 2)
para(doc, "对每帧跟踪结果：取每个轨迹 ID 的当前质心 C(t) 与上一帧质心 C(t-1)，构造线段 L_seg；"
          "当 L_seg 与虚拟计数线 L_line 相交（shapely intersects）且该轨迹累计帧数达到防抖阈值时判定过线。"
          "方向由符号量 moved=(C(t)-C(t-1))·n（n 为计数线法向）判定：正向记 IN、反向记 OUT；"
          "同一 ID 仅计一次（counted_ids 集合），ID 被跟踪器注销后自动释放，避免复用误屏蔽。")

# ============================ 4 运行演示 ============================
heading(doc, "4  运行演示", 1)
heading(doc, "4.1  常用命令", 2)
code_block(doc, """cd 项目根目录（vehicle-counter-repo）
.venv\\Scripts\\python.exe app.py --source 车流视频.mp4 --line 0 778 1920 778
python app.py --source 0 --show                     # 本机摄像头，实时窗口
python app.py --source rtsp://... --no-save --show  # 网络摄像头
# 关键参数: --model 权重 | --tracker bytetrack.yaml/botsort.yaml | --conf 阈值
#          --min-streak 防抖 | --slot-seconds 时段桶宽 | --device auto/0/cpu""")
heading(doc, "4.2  真实 4K 夜景车流演示输出（节选）", 2)
code_block(doc, read(f"{BASE}/examples/night_summary.json"), size=7.5)
para(doc, "识别 24 条车辆轨迹，过线 5 次：小汽车 IN=3、摩托车 OUT=1、公交车 OUT=1；峰值同框 5 辆；4K 分辨率下平均 18.5 FPS。", 10.5)
night_image = f"{BASE}/report_assets/demo_night.jpg"
synth_image = f"{BASE}/report_assets/demo_synth.jpg"
if os.path.isfile(night_image):
    para(doc, "夜景标注画面。原作 Cars Passing by at Night，Maximilian Schönherr，CC BY-SA 4.0。"
              "修改为视频截图并叠加检测、跟踪和计数结果。"
              " https://commons.wikimedia.org/wiki/File:Cars_Passing_by_at_Night.webm"
              " https://creativecommons.org/licenses/by-sa/4.0/", size=9)
    doc.add_picture(night_image, width=Inches(6.0))
heading(doc, "4.3  合成测试集", 2)
para(doc, "合成场景使用 jonknee 的 Alaskan Way Viaduct timelapse（CC BY 3.0）。"
          "从背景中裁出车辆，按预设路线合成运动轨迹。"
          " https://commons.wikimedia.org/wiki/File:Alaskan_Way_Viaduct_timelapse.webm"
          " https://creativecommons.org/licenses/by/3.0/", size=9)
if os.path.isfile(synth_image):
    doc.add_picture(synth_image, width=Inches(6.0))
heading(doc, "4.4  过线明细 CSV 示例（synthetic_traffic_…_events.csv）", 2)
code_block(doc, read(f"{BASE}/examples/synthetic_events.csv"), size=8)

# ============================ 5 计数准确性实验 ============================
heading(doc, "5  计数准确性实验", 1)
heading(doc, "5.1  实验方法", 2)
para(doc, "真实视频难以获得逐事件人工真值，故设计“合成带真值测试集”：从真实公路画面（Alaskan Way 行车记录视频帧）中"
          "用 YOLO 检测并裁剪出真实车辆贴图，inpaint 抹除背景原车；让贴图沿透视路径（近大远小）穿过设定计数线，"
          "每辆车恰好过线一次，过线时刻由路径解析求得，作为人工真值。系统以完全相同的计数线运行，"
          "verify.py 将系统事件与真值按“方向一致且时间差≤1.5s”贪心匹配，统计召回与精确。")
heading(doc, "5.2  历史实验结果（examples/verify_report.json）", 2)
table(doc, [
    ["指标", "数值"],
    ["真值过线事件", "8（IN=4 / OUT=4）"],
    ["系统计数", "IN=4 / OUT=4（合计 8）"],
    ["命中（方向+时间匹配）", "8 / 8"],
    ["Recall（无漏计）", "100%"],
    ["Precision（无误计）", "100%"],
    ["过线时刻误差", "≤ 0.04 s"],
], widths=[3.3, 3.3])
para(doc, "逐事件对照：", 10.5)
table(doc, [
    ["真值#", "方向", "真值时刻", "系统时刻", "系统轨迹ID", "命中"],
    ["0", "OUT", "2.93 s", "2.97 s", "2", "✔"],
    ["1", "IN", "5.27 s", "5.27 s", "15", "✔"],
    ["2", "IN", "7.27 s", "7.23 s", "31", "✔"],
    ["3", "OUT", "9.50 s", "9.50 s", "53", "✔"],
    ["4", "IN", "12.87 s", "12.83 s", "63", "✔"],
    ["5", "OUT", "15.27 s", "15.27 s", "72", "✔"],
    ["6", "IN", "17.93 s", "17.90 s", "92", "✔"],
    ["7", "OUT", "20.00 s", "20.00 s", "101", "✔"],
], widths=[0.8, 0.9, 1.2, 1.2, 1.4, 0.8], size=9.5)
para(doc, "调试记录：首轮验证仅 50% 召回，漏检全部为“远离镜头方向”的车辆；排查发现测试素材中部分贴图原始尺寸过小"
          "（45×46 像素），缩放后置信度不足导致跟踪断裂。对贴图做最小尺寸预放大与显示宽度归一后复测，"
          "达到 100%/100%。该问题同时说明：实际部署中远处小目标漏检是计数误差的主要来源，"
          "可通过更高分辨率输入（--imgsz）或更强权重（yolo11s/m）缓解。", 10)
heading(doc, "5.3  真实数据表现", 2)
para(doc, "4K 夜景车流（Wikimedia Commons，CC 协议）：过线 5 次、车型分类正确，与人工回看一致；"
          "夜间远处未开灯车辆存在少量漏检，符合预期。", 10.5)

# ============================ 6 性能测试 ============================
heading(doc, "6  性能测试", 1)
table(doc, [
    ["测试素材", "分辨率", "帧数", "平均处理速度"],
    ["合成车流", "1920×1080 @30fps", "660", "46.8 – 47.1 FPS"],
    ["真实夜景车流", "3840×2160 @24fps", "372", "18.5 FPS"],
], widths=[2.1, 1.9, 1.0, 1.6])
para(doc, "1080p 下约 47 FPS（单帧 21 ms），满足 25/30 FPS 实时计数需求；4K 场景受限于输入解码与检测耗时，"
          "可通过降低 imgsz 或抽帧（每 2 帧处理 1 帧）保证实时性，抽帧后配合本系统的 min_streak 与线段相交算法仍能正确过线计数。", 10.5)

# ============================ 7 结论与展望 ============================
heading(doc, "7  结论与展望", 1)
para(doc, "结论：① 完成 Ultralytics 开源项目的文档研读、环境配置（GPU）与官方 demo 运行；② 在 ObjectCounter 基座上"
          "通过子类化实现了 7 项面向交通场景的功能扩展，形成可交付的自动计数系统；③ 自建带真值测试集定量验证，"
          "计数 Recall 与 Precision 均达 100%，时刻误差 ≤0.04 s；④ 真实夜景 4K 视频验证了车型分统计与多目标跟踪可用性；"
          "⑤ 1080p 近 50 FPS 满足实时部署。")
para(doc, "展望：车牌联动识别（过线裁剪 + OCR）、基于 meter_per_pixel 标定的车速估计、"
          "Gradio/Streamlit 实时流量看板、用交通数据集微调 YOLO11 提升夜间/遮挡召回。")

# ============================ 附录：源代码 ============================
heading(doc, "附录 A  完整源代码", 1)
for i, (fn, desc) in enumerate([
        ("counter.py", "核心计数模块：子类化 ObjectCounter 的全部扩展逻辑"),
        ("app.py", "应用入口：CLI、帧循环、输出与报表"),
        ("make_test_video.py", "合成带计数真值测试视频生成器"),
        ("verify.py", "计数准确性验证脚本")], start=1):
    heading(doc, f"A.{i}  {fn} —— {desc}", 2)
    code_block(doc, read(f"{BASE}/{fn}"), size=7.5)

para(doc, "附：运行产物目录 ./output（标注视频、CSV、JSON、验证报告）。",
     10, color=(96, 96, 96))

doc.core_properties.title = "基于 YOLO11+ByteTrack 的车辆自动计数系统 —— 代码、运行演示与实验报告"
doc.core_properties.author = "CV 毕业设计实践"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc.save(OUT)
print("saved:", OUT)

# ---- 自校验 ----
d2 = Document(OUT)
imgs = len(d2.inline_shapes)
paras = len(d2.paragraphs)
tables = len(d2.tables)
heads = [p.text for p in d2.paragraphs if p.style.name.startswith(("Heading", "Title"))]
print(f"check: paragraphs={paras} tables={tables} images={imgs}")
print("headings:", len(heads))
assert imgs == sum(os.path.isfile(p) for p in (night_image, synth_image)) and tables >= 6, "内容缺失"
assert any("计数准确性实验" in h for h in heads) and any("完整源代码" in h for h in heads)
print("OK")
