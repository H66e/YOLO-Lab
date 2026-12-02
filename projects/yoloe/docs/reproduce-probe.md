# 96 图线性探测 · 三种子训练与复跑

在 COCO128-seg 的固定分割中，96 张训练图含 687 个实例，32 张留出图含 242 个实例、49 个类别。从同一份开放权重和 COCO 类向量出发，每次只训练三个尺度的末端分类卷积，共 **30,960** 个参数。每个种子更新 96 次。下表为 320 方形输入、阈值 0.001、多标签 NMS IoU 0.7、每图最多 300 个预测下的原图尺度 COCOeval 结果。[逐种子与冻结检查](../artifacts/probe/summary.json)

| 路线 | 留出框 AP | 留出掩码 AP |
| --- | ---: | ---: |
| 相同折叠模型，零步 | 38.394 | 30.356 |
| 8 个 epoch，种子 42 | 37.639 | 29.473 |
| 8 个 epoch，种子 43 | 37.645 | 29.478 |
| 8 个 epoch，种子 44 | 37.534 | 29.364 |
| 训练终点均值 ± 样本标准差 | 37.606 ± 0.063 | 29.438 ± 0.064 |

三个种子的训练分类损失都从第一轮的 1.25–1.29 降至最后一轮的 0.99–1.01。留出框 AP 平均下降 0.788 个百分点，掩码 AP 平均下降 0.918 个百分点。分割原型和系数分支一直冻结。类别分数参与预测筛选和排序，因此改变分类头也能影响用于计算掩码 AP 的实例集合。这次短训练没有给出替换原始权重的依据。三个种子只改变训练顺序，标准差不反映更换留出划分后的不确定性。

![三个训练种子的分类损失与32张留出图的零步及终点精度](../artifacts/probe/linear-probe.png)

左侧的每个点取该 epoch 12 个 batch 的平均分类损失，右侧的点对应三个种子的最终权重，短横线是同一初始化的零步结果。[绘图脚本](../scripts/plot_probe.py)

## 复跑与核验

训练用公开 YOLOE-v8-S-seg 开放权重。先完成项目环境和阶段二的 COCO80 文本提示实验。训练脚本核对该实验的权重和投影后类别向量的 SHA-256，避免两轮实验使用不同分类器初始化。以下命令从 `projects/yoloe/` 执行，训练脚本会创建新的输出目录。

```bash
mkdir -p data
curl -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128-seg.zip -o data/coco128-seg.zip
.venv/bin/python scripts/train_probe.py --out runs/probe-rerun
```

训练与留出均使用 320×320 方形 letterbox、同一组已折叠的 80 类初始卷积。训练不做图像增强，按原图多边形生成各实例的二值掩码，掩码下采样比为 4。原始压缩包中 250、508 两张图无标签，按背景处理。656、659 只有标签文件，没有对应图像，未纳入划分。原始照片、标注和图片 ID 通过固定归档哈希与训练/留出清单追溯。

作者的 `train_pe.py` 定义了三个尺度末端卷积的冻结边界。本实验使用上游 `v8SegmentationLoss`，冻结其余模型参数和全部 BN 统计，对比时直接取第八个 epoch 的末次更新。AdamW 学习率固定 0.001，权重衰减 0.025 应用于这六个参数张量，batch 为 8。没有使用 warmup 和 EMA。每个种子的初始化、留出集与评价几何相同，训练图的顺序随种子变化。

留出图中的类别使用 COCO ID。评价将归档的多边形恢复为原图像素坐标，掩码面积由 pycocotools 计算，框取多边形外接矩形。归档未提供独立的 crowd 标志，全按普通实例评价。框和掩码均报告 COCOeval AP50:95，按 0–100 表示。这个 32 图 COCO128-seg 留出实验单独回答小数据继续训练问题。完整 val2017 的指标使用 COCO 官方原始标注。

CPU 可使用归档预测复算四条路线，过程校验预测与派生标注的 SHA-256。

```bash
for run in zero seed42 seed43 seed44; do
  .venv/bin/python scripts/evaluate_coco.py \
    --annotations artifacts/probe/heldout-annotations.json \
    --run "artifacts/probe/$run" --verify "artifacts/probe/$run/metrics.json"
done
```

各 `seed*/training.json` 保存 96 次更新的分项损失和实际样本顺序。`seed*/classification-head.npz` 保存最后的三层权重和偏置，数组名即 `state_dict` 键名。其余参数与缓冲区在每个最终模型上按键、数据类型、形状与字节顺序核对，与相同起点逐字节一致时才写出结果。
