# 六类跨图提示对照协议

## 研究问题

同一张查询图，如果用训练集中另一张图里的框来描述“要找什么”，能保留多少文本提示的检测能力？增加参考样本有帮助吗？为观察给定类别和自由命名之间的差异，另测作者的免提示检查点。四种条件共用同一批查询图，先固定以下规则再运行预测。

## 数据与类别

- 查询集使用按 COCO val2017 图像 ID 排序后用 Python `random.Random(42).sample(..., 128)` 抽取的 128 张，含没有目标类的图。为兼容已有实验，评价时按抽中 ID 升序排列。
- 选择 person、car、bus、dog、bottle、chair，COCO 类别 ID 依次为 1、3、6、18、44、62。选择时只检查了标注覆盖和 RAM 标签名。六类涵盖人物、车辆、动物和室内物品，每类在 COCO128 至少有三张支持图，在固定查询集至少有五个非 crowd 实例。它们在作者词表中均有唯一英文同名项。脚本核对这些前提，映射或数据变化时停止。
- 视觉支持池为 train2017 来源的 COCO128。对每类扫描图像 ID 升序，取最先出现的三个不同图像。每张图取该类归一化面积最大的框，若并列取标签文件内靠前者。三例条件包含单例条件的第一张图。不同类别可以出现在同一支持图。核对支持与查询图像 ID、JPEG 哈希不相交。
- 保存支持图 ID、原始归一化框、图像尺寸、JPEG 和标签文件 SHA-256，以及查询图 ID、JPEG 和标注来源的 SHA-256。支持图的人工标注只用于提取框提示，查询标注仅用于评价。

## 实验条件

| 条件 | 提供的信息 | 用途 |
| --- | --- | --- |
| 文本 | 六个英文 COCO 类名，各一个文本向量，经 MobileCLIP 和 RepRTA 编码 | 目标类给定时的文本基线 |
| 视觉 1 例 | 每类一个框，用 SAVPE 编码支持图中的区域，然后在其他图像上查询 | 跨图单例提示 |
| 视觉 3 例 | 每类三个独立图像的框，分别编码，对向量取算术平均后做 L2 归一化 | 固定第一例时增加两例的影响 |
| 免提示 | 作者 PF 权重、LRPC 和完整 RAM 词表。模型推理时无六类提示，完成 NMS 和每图截断后仅保留精确同名的六类 | 全词表预测与六类人工标注的交集 |

前三种条件使用同一份官方 YOLOE-v8s-seg 权重。视觉路径把 SAVPE 向量直接交给分类头，类名只用于把输出索引映射回 COCO。免提示有专用权重、不同的候选筛选和标签空间，这行仅作为另一种运行模式的观察。精确同名投影有意遗漏同义词，不能用六类 AP 评价开放词表中其他预测的正确性。三例聚合是本次跨图对照的选择。支持样本只有一个固定划分。

## 评价和复核

所有查询按 640×640 方形 letterbox、FP32、batch 1 推理，置信度阈值 0.001，分类别 NMS IoU 0.7，每个框取最高分类分数，每图最多保留 300 框。PF 内部的 LRPC 候选阈值 0.001，头部属性沿用作者示例的 1,000。固定源码的 LRPC 按分数阈值筛选位置，上述 NMS 的 300 框上限对四种模式相同。六类 COCO bbox AP 使用原始标注及 crowd 规则，默认 maxDets=[1,10,100]。同时报告 AP50、AP75、各类别 AP、真值实例数与保留框数。八十类指标另见项目基线。保存六类未舍入的检测坐标与分数，CPU 从原始标注与已保存预测重新计算。评价结果用百分制表示，不以 AP 差值声称统计显著。

## 复跑

从本项目目录运行。先准备项目环境、官方 YOLOE-v8-S 通用与 PF 权重、MobileCLIP-B(LT) 权重。将 COCO 官方验证标注和查询图放在本地可读的位置。支持样本可以使用已有 COCO128，或按以下命令取得带检测框标签的压缩包。

```bash
.venv/bin/python scripts/fetch_assets.py model prompt-free encoder support
unzip -nq data/coco128.zip -d data
```

`COCO_ANN` 指向原始 5,000 图的 `instances_val2017.json`，`COCO_IMAGES` 指向包含 val2017 JPEG 的目录。推理写入新的运行目录，脚本自动选择 128 张查询图。默认从本项目 `weights/` 读取权重。

```bash
.venv/bin/python scripts/compare_prompts.py --annotations "$COCO_ANN" --images "$COCO_IMAGES" \
  --support data/coco128 --out runs/prompt-repeat
```

独立核对已提交的指标仅需 Python、NumPy、Pillow、pycocotools、固定版本的词表和原始验证标注。下列命令逐项检查四组归档预测的 SHA-256、框数、12 个 COCO 指标和六类 AP，再从复算结果绘图。移除 `--figure` 可跳过绘图和 Matplotlib 依赖。

```bash
.venv/bin/python scripts/compare_prompts.py --annotations "$COCO_ANN" \
  --out artifacts/prompts --replay --figure runs/prompts-class-ap.png
```
