# 图表来源与复绘

项目中的五张统计图都用 Python 和 Matplotlib 读取实测数据绘制。表内列出每张图实际展示的量，复绘入口会在临时目录生成图片，再与发布的 PNG 比较 SHA-256。

| 图表 | 实际输入 | 读图时需留意 |
| --- | --- | --- |
| [COCO 尺度分组 AP](../artifacts/coco-transfer5000/size-ap.png) | [完整验证集指标](../artifacts/coco-transfer5000/metrics.json)与[固定子集指标](../artifacts/coco-transfer5000/metrics128.json) | 同一迁移权重，分别报告不同面积范围的框与掩码 AP。 |
| [各类提示效果](../artifacts/prompts/class-ap.png) | 四种条件逐图预测，经 CPU COCOeval 重放得到[逐类 AP](../artifacts/prompts/metrics.json) | 免提示一列只评价完整词表中精确同名的六类。 |
| [五组跨图视觉提示](../artifacts/prompt-banks/paired-ap.png) | [42 份预测的 COCOeval 指标](../artifacts/prompt-banks/metrics.json)，按组计算三例 AP 与三次单例 AP 均值之差 | 左图为两份查询集的逐组差值，右图为确认集每类的五个实测差值及其范围。 |
| [分类头短训练](../artifacts/probe/linear-probe.png) | 三个种子的逐批损失、同一留出集的[零步与八轮终点 AP](../artifacts/probe/summary.json) | 样本顺序随种子变化，所有模型用同一固定留出集评价。 |
| [分类头折叠时延](../artifacts/stage4/latency.png) | [逐图纳秒计时](../artifacts/stage4/timings.json)与[逐图等价性检查](../artifacts/stage4/quality.json) | 每个点是同一轮 64 张图的中位耗时，六轮配对。 |

从项目目录运行。命令使用正式归档的预测、训练和计时记录，另外需要 COCO 原始验证标注。脚本会发现缺少绘图登记的 PNG，并对五个复绘文件逐一验算。本次在记录的环境中复绘，五张 PNG 均逐字节一致。[复绘程序](../scripts/replay_figures.py) · [依赖版本](../artifacts/environment.json)

```bash
.venv/bin/python scripts/replay_figures.py --annotations data/instances_val2017.json
```
