# COCO 框与掩码评价

这组实验问两个问题。第一，作者的 COCO 线性探测权重在完整 val2017 上能否达到模型表的 **35.6 框 AP、30.3 掩码 AP**？第二，直接给开放权重输入 80 个 COCO 类名，在同一批图上能得到怎样的预测？两次评价分别使用 `yoloe-v8s-seg-coco-pe.pt` 和 `yoloe-v8s-seg.pt`。COCO-PE 已经用 COCO 训练标签适配了分类头。开放权重使用 MobileCLIP 编码按原始 category ID 排序的 80 个英文名，经 RepRTA 投影后再折叠进检测头。[作者模型表](https://github.com/THU-MIG/yoloe/tree/40cd606cabdbe2b566d6f14a6b162c89206e9a1b#downstream-transfer-on-coco) · [作者 COCO 验证入口](https://github.com/THU-MIG/yoloe/blob/40cd606cabdbe2b566d6f14a6b162c89206e9a1b/val_coco.py)

## 评价协议

使用官方 COCO val2017 的 JPEG 与原始实例标注，保留 crowd、分割多边形和面积字段。将全部 5,000 张按 ID 排序，再用 Python 的 `random.Random(42).sample` 抽取固定的 128 张。这与仓库中 YOLOv13 的 128 张报告图使用相同 ID。可以按这组 ID 从完整预测中提取两个任务的子集指标。

模型用 FP32、batch 1，长边缩放至 640，按上游验证器的单图矩形规则补边（stride 32、pad 0.5）。实际送入网络的矩形尺寸记录在每次运行的 manifest 中。检测使用逐类、多标签 NMS，置信度阈值 0.001、IoU 0.7，每张最多保留 300 个预测。框坐标保留三位小数，分数保留五位小数，与作者的 JSON 导出一致。掩码在输入尺寸上按原型和系数解码、裁剪，再去掉补边并恢复到原图尺寸，保存无损 COCO RLE。[推理与序列化脚本](../scripts/evaluate_text.py)

框与掩码分别使用 COCOeval 的 IoU 0.50 至 0.95、maxDets 1/10/100。掩码评价时移除预测框字段，让 `COCO.loadRes` 按 RLE 面积处理预测的小、中、大尺度归属。COCO 总体 AP 的范围是所有尺度。JSON 指标为 0 到 1 的小数，正文使用百分制。[CPU 复算脚本](../scripts/evaluate_coco.py)

## 从 128 张到完整 val2017

| 权重与图像 | 框 AP | 框 AP50 | 框 AP75 | 掩码 AP | 掩码 AP50 | 掩码 AP75 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 开放权重，固定 128 张 | 44.3858 | 59.2943 | 47.0779 | 40.1632 | 58.6306 | 41.8169 |
| COCO-PE，固定 128 张 | 46.4492 | 62.9556 | 49.3019 | 41.5556 | 61.0544 | 42.7706 |
| 开放权重，完整 5,000 张 | 33.1105 | 47.6359 | 36.2768 | 28.5921 | 45.1936 | 30.3241 |
| COCO-PE，完整 5,000 张 | **35.6201** | **51.5417** | **38.9306** | **30.3079** | **48.2185** | **31.9752** |
| 作者 COCO-PE，完整 5,000 张 | 35.6 | 51.5 | 38.9 | 30.3 | 48.2 | 32.0 |

最初的 128 张图上，迁移权重比开放权重高 2.06 个框 AP、1.39 个掩码 AP。对同一份迁移权重，把样本范围扩大后，两项 AP 分别比子集低 10.83 和 11.25 个百分点。作者的一位小数结果则在完整验证集上六项全部吻合。我保留固定子集，以便以较低成本检查同图对照。核对作者的模型表时，再回到完整数据集。[128 图开放权重指标](../artifacts/coco-text128/metrics.json) · [同图迁移权重指标](../artifacts/coco-transfer5000/metrics128.json) · [全量迁移权重指标与逐类 AP](../artifacts/coco-transfer5000/metrics.json)

把开放权重也评遍全部 5,000 张后，迁移权重的框 AP 高 2.51 个百分点，掩码 AP 高 1.72 个百分点。按类别配对，迁移权重在 80 类中的 76 类取得更高的框 AP。两份权重看到的图像、类别顺序、预测阈值和几何处理相同。固定子集只有 73 个带有效真值的类别，解释子集与全量之差时还要考虑类别覆盖。开放权重两次独立推理重叠的 128 张图上，28,590 个框与掩码预测的序列化记录逐字节一致。[全量开放权重指标与逐类 AP](../artifacts/coco-text5000/metrics.json) · [全量输入清单](../artifacts/coco-text5000/manifest.json)

![同一迁移权重在固定子集和完整验证集上按目标面积计算的框与掩码 AP](../artifacts/coco-transfer5000/size-ap.png)

完整验证集上，小目标的框 AP 为 18.08，掩码 AP 为 11.78。大目标的相应数字为 48.08 和 45.90。这组结果给出了分辨率或边界质量研究的起点。两个任务的 AP 同时受类别和实例难度影响，单靠这张图尚无法锁定具体误差来源。[绘图输入与校验值](../artifacts/coco-transfer5000/size-ap.json)

## 在本地复跑

从项目目录执行。环境需安装本仓库固定的作者源码。可使用已有数据副本，也可以从 COCO 取得下列两个文件并解压到同一目录。评价脚本会核对完整实例标注的 SHA-256，并保存每张实际输入图片的哈希。[验证图像](https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip) · [训练及验证标注](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip)

```bash
COCO_DIR=/absolute/path/to/coco
images="$COCO_DIR/val2017"
ann="$COCO_DIR/annotations/instances_val2017.json"

.venv/bin/python scripts/evaluate_text.py --mode transferred \
  --weights weights/yoloe-v8s-seg-coco-pe.pt --images "$images" --annotations "$ann" \
  --count 0 --output runs/coco-transfer5000
.venv/bin/python scripts/evaluate_coco.py --run runs/coco-transfer5000 \
  --annotations "$ann" --output runs/coco-transfer5000/metrics.json
.venv/bin/python scripts/evaluate_coco.py --run runs/coco-transfer5000 \
  --annotations "$ann" --count 128 --output runs/coco-transfer5000/metrics128.json

.venv/bin/python scripts/evaluate_text.py --mode text \
  --weights weights/yoloe-v8s-seg.pt --mobileclip weights/mobileclip_blt.pt \
  --images "$images" --annotations "$ann" --count 128 --output runs/coco-text128
.venv/bin/python scripts/evaluate_coco.py --run runs/coco-text128 \
  --annotations "$ann" --output runs/coco-text128/metrics.json
```

用 `--count 0` 选择全部 5,000 张，子集与全量使用同一模型设置。已按 YOLOv13 复跑说明准备数据时，可分别把 `images` 和 `ann` 指向 `../yolov13/data/coco/images/val2017` 与 `../yolov13/data/coco/annotations/instances_val2017.json`。每次 GPU 推理需指定新的输出目录。CPU 复算只读取发布的预测、manifest 和原始标注，可在另一台机器执行。

## 上游一致性检查

为检查逐图写出 RLE 和限制峰值内存是否改变结果，在 5 张固定图片上调用作者的 `SegmentationValidator`，用相同的迁移权重比较每个检测的框、分数、类别及完整 RLE。共比较 **798 个检测**，四个字段逐项相同。再将按类别分组计算的 COCOeval 与一次性计算比较，框和掩码各 12 项指标均完全一致。这个检查覆盖固定的 5 张图。[核对记录](../artifacts/coco-parity.json) · [核对脚本](../scripts/evaluate_parity.py)

```bash
.venv/bin/python scripts/evaluate_parity.py --weights weights/yoloe-v8s-seg-coco-pe.pt \
  --images "$images" --annotations "$ann" --candidate runs/coco-transfer5000 \
  --output runs/coco-transfer5000/parity.json
```

## 从发布归档重算或重绘

仓库保留固定 128 图的开放权重预测，两个全量预测文件随版本发布。下面以迁移权重为例，下载 RLE 和检测框，读取仓库内的 manifest 与指标，在 CPU 上重算并逐项比较。将 `run` 换为 `coco-text5000` 可复核开放权重的完整验证集结果。[版本与预测文件](https://github.com/H66e/YOLO-Lab/releases/tag/v0.5.0-yoloe)

```bash
run=coco-transfer5000
gh release download v0.5.0-yoloe --repo H66e/YOLO-Lab \
  --pattern "${run}-predictions.jsonl.gz" --output "artifacts/${run}/predictions.jsonl.gz"
.venv/bin/python scripts/evaluate_coco.py --run "artifacts/${run}" \
  --annotations "$ann" --verify "artifacts/${run}/metrics.json"

.venv/bin/python scripts/evaluate_coco.py --run artifacts/coco-text128 \
  --annotations "$ann" --verify artifacts/coco-text128/metrics.json
.venv/bin/python scripts/evaluate_plot.py --run artifacts/coco-transfer5000 \
  --output runs/coco-figures/size-ap.png
```

CPU 复算先校验标注和预测文件，再将预测按类别流式写入临时压缩文件，每次只对 8 类构建 COCOeval。合并各类的 precision 与 recall 张量后，使用 COCOeval 自带的汇总函数计算 AP 和 AR。图中的每根柱子读取对应 metrics 文件里的实测值，附带的 JSON 保存绘图脚本、输入数据和输出图像的 SHA-256。
