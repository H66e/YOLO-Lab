# 六类跨图提示实验结果

在同一批 128 张 COCO val2017 图像上，给出六个英文类别名时，YOLOE-v8-S 的框 AP 为 **46.60**。改用每类一个参考框后为 **32.73**。让每类的表示再融合另外两张支持图，AP 升至 **37.61**。这些数字使用相同的六个 COCO 类别和同一组查询图，可以逐类追踪变化。[实验前登记的协议](https://github.com/H66e/YOLO-Lab/blob/c9f411b2f82b96d7a613a8e38aa1e2b90ca126de/projects/yoloe/docs/prompt-protocol.md) · [指标与逐类 AP](../artifacts/prompts/metrics.json)

| 条件 | bbox AP | AP50 | AP75 | 原始输出框 | 六类计分框 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 文本提示，六个类名 | 46.60 | 63.84 | 49.59 | 10,704 | 10,704 |
| 跨图视觉提示，每类一例 | 32.73 | 42.83 | 37.69 | 5,514 | 5,514 |
| 跨图视觉提示，每类三例 | 37.61 | 52.40 | 40.20 | 6,133 | 6,133 |
| 免提示，完整 RAM 词表 | 41.06 | 54.22 | 44.30 | 37,467 | 1,830 |

## 参考框与评价设置

将 COCO val2017 图像 ID 排序，用种子 42 抽取 128 张查询图，保留背景图。按人、汽车、公交车、狗、瓶子、椅子的顺序评价六类，对应 COCO ID 1、3、6、18、44、62。每类在 COCO128 train2017 中取 ID 最小的三张支持图，各选面积最大的框，并列时取标注中靠前者。单例用第一张，三例将三个 SAVPE 向量取均值后做 L2 归一化。支持图仅供提取提示，查询标注仅用于评价。

所有查询用 640×640 方形输入、batch 1、FP32。每个框取最高类别分数，阈值 0.001，分类别 NMS IoU 0.7，每图最多保留 300 框。使用 COCOeval bbox AP50:95、maxDets 1/10/100 和原始 crowd 标注。表内 AP 以百分制报告，JSON 保存 0–1 小数。PF 的 LRPC 候选阈值为 0.001，头部的 max_det 设置为 1,000。免提示模式先在 4,585 个标签中选出预测，再用六个唯一的精确同名标签计算上表。其余 35,637 个框未参与这项六类评价，里面既可能有其他物体，也可能有同义词。该行同时改变了检查点、候选筛选和类别空间。[运行清单、标签映射与原始框格式](../artifacts/prompts/manifest.json)

## 增加参考图改善了哪些类

![六个 COCO 类别在文本、一例视觉、三例视觉和免提示条件下的实测 AP](../artifacts/prompts/class-ap.png)

图中每个点取自一类的 COCOeval 精度张量，覆盖 IoU 0.50 至 0.95。四种模式的 AP 均由已保存的检测框在 CPU 上复算后绘制。六类非 crowd 真值数量分别为人 265、车 45、公交车 8、狗 6、瓶子 15、椅子 50。[绘图与评价代码](../scripts/compare_prompts.py) · [共享 COCOeval 汇总](../scripts/evaluate_coco.py)

三例相对一例高 **4.87 个 AP 点**。变化集中在椅子（3.16 → 21.38）和瓶子（24.99 → 39.29）。人物由 50.66 降至 47.02，公交车由 75.72 降至 66.65。第一张公交车支持图在这个划分上已经取得较高精度，加入其他图像后做向量平均，得分反而下降。一个固定的支持集能检验这次增加样本的效果；估计选取参考图本身造成的波动，还需要观察更多种参考组合。后续在另外 1,000 张查询图上轮换单例，五组融合相对各自的平均单例均有提高。[后续配对实验](prompt-banks.md)

## 从参考框到预测的核对

在 train2017 的 COCO128 图像中按规则选出 18 个带标签的框。支持图与查询图在 ID 和 JPEG SHA-256 上均无交集。先检查第一张人物支持图（ID 36），同一框走作者公开的 `YOLOEVPSegPredictor(return_vpe=True)` 与实验脚本的特征提取路径，GPU 上 512 维向量的最大绝对差为 0。参考框的归一化坐标、图像尺寸、支持图 ID、原始文件 SHA-256 和四个预测包的 SHA-256 均可查阅。[数据清单](../artifacts/prompts/manifest.json)

四个压缩包记录每张查询图的原始检测索引、原图坐标和分数，免提示路径保留了完整词表中的输出。CPU 重放逐项匹配四种条件的框数、12 个 COCO 指标和六类 AP。只有相同图像、类别范围、预处理和输出规则下的 AP 才能用于这里的配对比较。[文本预测](../artifacts/prompts/text.json.gz) · [视觉一例](../artifacts/prompts/visual-1.json.gz) · [视觉三例](../artifacts/prompts/visual-3.json.gz) · [免提示预测](../artifacts/prompts/prompt-free.json.gz)

## 复跑与 CPU 复核

从项目目录运行，`COCO_ANN` 与 `COCO_IMAGES` 分别指向官方验证标注和 val2017 JPEG 目录。`data/coco128` 为解压后的检测框支持集。[环境与数据准备](reproduce.md)

```bash
.venv/bin/python scripts/fetch_assets.py model prompt-free encoder support
.venv/bin/python -m zipfile -e data/coco128.zip data
.venv/bin/python scripts/compare_prompts.py --annotations "$COCO_ANN" --images "$COCO_IMAGES" \
  --support data/coco128 --out runs/prompt-repeat
```

只复核上表时，从四份归档预测重算框数、12 个 COCO 指标与六类 AP。此步骤读取原始验证标注和固定版本词表，可在 CPU 上完成。

```bash
.venv/bin/python scripts/compare_prompts.py --annotations "$COCO_ANN" \
  --out artifacts/prompts --replay --figure runs/prompts-class-ap.png
```
