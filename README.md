# 车辆过线计数

用 YOLO11 检测车辆、ByteTrack 跟踪车辆，再根据轨迹是否穿过指定线段统计两个方向的车流。支持本地视频、摄像头和 RTSP 视频流，识别小汽车、摩托车、公交车和卡车。计数器扩展自 [Ultralytics ObjectCounter](https://github.com/ultralytics/ultralytics)。

## 安装

原实验使用 Python 3.12。在项目根目录创建虚拟环境并安装依赖。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Linux / macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

首次运行需要联网获取默认权重 `yolo11n.pt`。离线运行时可用 `--model` 指定已有的 YOLO11 检测权重。程序默认在可用时使用 CUDA，也可用 `--device cpu` 指定 CPU。

## 运行一次计数

将 `traffic.mp4` 换成你的视频路径。第一条命令使用默认水平计数线，位于画面高度的 55%。第二条命令展示如何在 1280 像素宽的视频上指定计数线端点。

```bash
python app.py --source traffic.mp4
python app.py --source traffic.mp4 --line 0 360 1279 360
python app.py --source 0 --show
python app.py --source "rtsp://camera.example/stream" --no-save --show
python app.py --help
```

每个轨迹 ID 达到 `--min-streak` 指定的轨迹长度后才参与过线计数，默认 3 帧。水平线以下行记为 IN，以上行记为 OUT。结束后在 `output/` 查看结果，也可以用 `--outdir` 更改目录。

| 输出 | 内容 |
| --- | --- |
| `*_counted.mp4` | 带检测框、轨迹 ID 和计数面板的视频。使用 `--no-save` 可跳过 |
| `*_events.csv` | 每次过线的帧号、时间、车辆类别、轨迹 ID、方向及该帧车辆质心坐标 |
| `*_summary.json` | 双向总数、分车型计数、分时段流量和峰值同框数 |

## 验证计数

1. 在项目根目录新建 `samples/`。从素材页下载 **Original file**，保存为 `samples/Alaskan_Way_Viaduct_timelapse.webm`。[背景视频](https://commons.wikimedia.org/wiki/File:Alaskan_Way_Viaduct_timelapse.webm)
2. 运行 `python make_test_video.py`。脚本从背景中提取车辆贴图，生成 22 秒视频 `samples/synthetic_traffic.mp4`，并把预设的过线时刻和方向写入同目录的 `synthetic_gt.json`。
3. 运行 `python verify.py`。脚本对同一视频执行计数，以方向相同且时间差不超过 1.5 秒为条件逐个匹配事件，生成 `output/verify_report.json`。

原实验在这段合成视频上匹配了全部 8 次过线（IN 4 次、OUT 4 次），额外计数为 0。这个结果只衡量该合成场景。[逐事件验证记录](examples/verify_report.json) · [过线明细示例](examples/synthetic_events.csv) · [夜景汇总示例](examples/night_summary.json)

## 生成实验报告（可选）

```bash
python -m pip install python-docx
python build_report.py
```

脚本根据仓库中的历史实验数据和当前源码生成 `docs/车辆自动计数系统-设计与实验报告.docx`。若本地备有原实验截图，可放入 `report_assets/demo_night.jpg` 和 `report_assets/demo_synth.jpg`，生成时会加入对应图片。

## 许可与素材

项目代码采用 GNU AGPL-3.0。[许可证全文](LICENSE)

- 合成视频使用 jonknee 的 *Alaskan Way Viaduct timelapse* 作为背景和车辆贴图来源，经裁剪、背景修补和轨迹合成。[原作](https://commons.wikimedia.org/wiki/File:Alaskan_Way_Viaduct_timelapse.webm) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
- 夜景示例数据来自对 Maximilian Schönherr 的 *Cars Passing by at Night* 的计数。原实验截图叠加了检测框和计数面板，其改编图沿用 CC BY-SA 4.0。[原作](https://commons.wikimedia.org/wiki/File:Cars_Passing_by_at_Night.webm) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
