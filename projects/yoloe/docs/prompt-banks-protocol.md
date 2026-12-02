# 跨图视觉提示 · 五组参考图配对协议

原实验在 128 张查询图上测得每类三例比固定的第一例高 4.87 个框 AP 点。椅子提高、公交车回落，使我想区分第一张图选得如何与三张图融合的效果。此次在看新预测前登记参考图、查询图和判断方式。[推理前提交的原始协议](https://github.com/H66e/YOLO-Lab/blob/bc3f9ec66db45efabc415dbb9ca45893e2eece58/projects/yoloe/docs/prompt-banks-protocol.md) · [前次结果](prompt-results.md) · [输入清单](../artifacts/prompt-banks/manifest.json)

## 参考图和查询图怎么选

从带检测框的 COCO128 train2017 图像中为人、车、公交车、狗、瓶子、椅子建立候选池。依次有 61、12、5、9、6、9 张有对应 JPEG 的支持图。同一图同一类仅取归一化面积最大的框，并列取标注文件中先出现者。候选图按数值 ID 升序排列。对 B1 至 B5 分别使用 Python 种子 101 至 105，按上述六类顺序从各自的池中无放回抽三张。同类三张的无序组合如果与此前某组完全相同就重抽，保留新组的抽取顺序。组间可以复用图像，尤其公交车只有五张可选。

沿用原来的 128 张 COCO val2017 图作先导集。将其从全部 5,000 张图中排除，对剩余 ID 升序排列，用种子 2026 随机抽取 1,000 张作确认集。抽图不使用类别标注。确认集六类的非 crowd 实例数分别为 2,310、409、87、58、196、339；保留 319 张不含六类非 crowd 实例的图像。逐一核对支持图与查询图的 ID 和 JPEG SHA-256，另核对两份查询集互不重叠。清单的 SHA-256 为 `beafd3b32f78dc1282bf79e69a7a3acf8d097ace16feea95fa3e98d1a1a691be`。[清单生成程序](../scripts/plan_prompt_banks.py)

## 对照和事前判据

每组对同一组六类参考框运行四个条件。单例 1、2、3 分别使用每类的第 1、2、3 张图。三例条件逐类对同三个 SAVPE 向量取均值后做 L2 归一化。两份查询集各加一次六类英文文本基线，共 42 份预测。所有运行共用官方开放 YOLOE-v8-S 权重、640 方形输入、FP32、batch 1、最高类别分数、置信阈值 0.001、分类别 NMS IoU 0.7 和每图最多 300 框。六类同时推理，使用 COCO 原始实例标注和标准 bbox AP（IoU 0.50–0.95，maxDets 100）。沿用原协议的类别竞争和后处理规则。[四种提示的评价设置](prompt-results.md)

主指标取每组的三例框 AP 减去该组**三次单例框 AP 的算术平均**，以 0–100 尺度的 AP 点报告。先在确认集看五组差值、中位数、范围和正向组数。事前约定，至少 4/5 组为正且中位数至少 +2.0 AP 点，才将平均单例对照下的收益称为在本轮范围内稳定。2 点是本轮用来区分微小差异的描述性标准。先导集用于和原实验衔接，逐类列出五组差值；另比较融合与同组三次单例中最高的 AP，以观察选到优质单例时的表现。该最高值使用同批查询标注事后确定。固定五组全部报告，组间共享支持和查询图，不用它们构造独立样本显著性检验。

本轮只评价六类跨图 bbox 检测。每个条件保存逐图的原图坐标、分数和类别索引，以 CPU 重新计算五组差值和逐类指标。从确认结果追溯异常类别时保留探索性解释与实测数据的区别。

## 从同一份输入重新推理

按[环境与数据准备](reproduce.md)取得开放权重、MobileCLIP、COCO val2017 和带检测框的 COCO128。以下命令从 `projects/yoloe/` 执行。`COCO_ANN` 指向官方实例标注 JSON，`COCO_IMAGES` 指向 val2017 JPEG 目录，`SUPPORT` 指向含 `images/train2017` 和 `labels/train2017` 的 COCO128 目录。第一条命令从原图和标注重新抽样，第二条核对结果与登记清单逐字节一致。

```bash
.venv/bin/python scripts/plan_prompt_banks.py --annotations "$COCO_ANN" --images "$COCO_IMAGES" \
  --support "$SUPPORT" --output runs/bank-manifest.json
cmp runs/bank-manifest.json artifacts/prompt-banks/manifest.json

.venv/bin/python scripts/prompt_bank_infer.py --manifest artifacts/prompt-banks/manifest.json \
  --manifest-sha256 beafd3b32f78dc1282bf79e69a7a3acf8d097ace16feea95fa3e98d1a1a691be \
  --images "$COCO_IMAGES" --support "$SUPPORT" --out runs/banks-repeat
.venv/bin/python scripts/prompt_bank_score.py --annotations "$COCO_ANN" \
  --manifest artifacts/prompt-banks/manifest.json --index runs/banks-repeat/inference.json \
  --predictions runs/banks-repeat --output runs/banks-repeat/metrics.json
```

每跑完一个条件即归档压缩预测、图像数、检测框数和 SHA-256。中途恢复可以对同一推理命令加 `--resume`。模型权重、输入清单、软件实现和已完成的预测通过校验后才接续。重跑产生的索引另含本次运行时间，比较实验结果时请使用其中指向的逐图预测与数值指标。

## 从发布的检测框在 CPU 上复算

只复算已发布的指标时，需要原始 COCO 验证标注、仓库里的清单和索引，以及 [Release 中的 42 份预测](https://github.com/H66e/YOLO-Lab/releases/tag/v0.5.1-yoloe-prompt-banks)。ZIP 包的 SHA-256 为 `b2d9677ccce333ba6bdbd69d2493c57a0c72ac2f686b3f0fd8dd1e8f7ef4decf`。每个 gzip 文件按查询图顺序保存 `image_id` 和原图坐标下的检测框，框记录依次为六类输出索引、置信分数、左上角 x 和 y、宽、高。索引中的词表顺序将输出索引映射回六个 COCO 类别。以下命令从项目目录下载并复算，校验每份压缩预测的 SHA-256、图像顺序、检测框数、12 项 COCO 指标、六类 AP 和全部配对差值。

```bash
mkdir -p runs/banks-release
gh release download v0.5.1-yoloe-prompt-banks --repo H66e/YOLO-Lab \
  --pattern yoloe-prompt-banks-predictions.zip --dir runs/banks-release
python3 -m zipfile -e runs/banks-release/yoloe-prompt-banks-predictions.zip runs/banks-release
.venv/bin/python scripts/prompt_bank_score.py --annotations "$COCO_ANN" \
  --manifest artifacts/prompt-banks/manifest.json --index artifacts/prompt-banks/inference.json \
  --predictions runs/banks-release --verify artifacts/prompt-banks/metrics.json \
  --figure runs/banks-release/paired-ap.png
```
