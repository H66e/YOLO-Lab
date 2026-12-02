# 固定词表后的分类头折叠

在移动端或服务端运行固定类别的分割时，类别向量可以预先算好。接下来要量的开销是图像在三个尺度上与这些向量的匹配。未折叠路径先做 512 维图像投影和 BN，再逐位置与 80 个类别向量计算相似度，乘上学习到的比例并加偏置。固定类别后，这些线性运算可以组合成一个输出 80 通道的 1×1 卷积。改变词表时需要重新折叠。[作者实现](https://github.com/THU-MIG/yoloe/blob/40cd606cabdbe2b566d6f14a6b162c89206e9a1b/ultralytics/nn/modules/head.py)

两个对照都使用相同的预计算 COCO80 向量和开放权重，省去了每帧文本编码。先统一折叠普通 Conv–BN，再复制模型，仅对其中一份调用作者的分类头折叠。已设置类别时，直接调用整网 `fuse()` 会同时改变公共卷积和分类头。先统一普通卷积才能单独测量类别匹配。[代码](../scripts/benchmark_prompt.py) · [推理前登记的阈值和计时边界](https://github.com/H66e/YOLO-Lab/blob/c9f411b2f82b96d7a613a8e38aa1e2b90ca126de/projects/yoloe/docs/stage4-protocol.md)

## 配对设置

将验证图像按 ID 排序，用种子 42 抽 128 张，再从排好序的样本中隔一张取一张。两个后端在同一轮按相同顺序处理这些图，各预热 12 张，再计时 64 张。单流运行，计时两端同步 CUDA，关闭 TF32。后处理使用置信度 0.25、分类别 NMS IoU 0.7 和每图 300 框上限。

同图同类的检测按框 IoU 做最优配对。事前要求框数相同、框 IoU 至少 0.999、分数绝对误差至多 0.0001、原图二值掩码 IoU 至少 0.995。两个空掩码记 IoU 为 1。通过这些检查后，还要求六轮端到端时延均下降且配对降幅中位数至少为 5%。

## 测量结果

在 RTX 5070 Ti Laptop 上，以 640 方形输入、FP32、batch 1 处理 64 张固定 JPEG。每种计时边界下，每个后端取得 6 轮、384 个样本。表内 P50 和 P95 取合并样本。最后一列先比较同一轮内两个后端的中位耗时，再取六轮降幅的中位数。[执行环境与数据哈希](../artifacts/stage4/run.json) · [逐图时延](../artifacts/stage4/timings.json)

| 计时边界 | 缓存向量 P50 / P95 | 折叠头 P50 / P95 | 配对降幅中位数 |
| --- | ---: | ---: | ---: |
| GPU 输入就绪，网络至检测头解码、掩码系数及原型 | 8.617 / 9.114 ms | 8.219 / 8.745 ms | 3.91% |
| 读取 JPEG 至原图坐标检测框、分数、类别和二值掩码回到 CPU | 11.704 / 13.211 ms | 11.334 / 12.840 ms | 3.41% |

六轮端到端测量中折叠后都更快，降幅在 1.14% 到 3.99% 之间。**配对中位降幅 3.41%，低于预登记的 5% 门槛。** 对于这张显卡和 80 类固定词表，折叠对整次分割的改善幅度有限。文本向量已在两个对照中离线算好，结果没有包含加载编码器、编码新词表或重新折叠的成本。[统计汇总](../artifacts/stage4/summary.json)

![六轮配对实验中的网络耗时和JPEG到CPU结果耗时](../artifacts/stage4/latency.png)

图中每个点为 64 张实际输入的中位数。两种后端在同一轮看到相同的图像顺序，首发后端各占三轮。测量使用常驻模型、预热文件缓存和单进程串行执行，图片绘制和落盘位于计时之外。[绘图与统计脚本](../scripts/benchmark_prompt_report.py)

## 输出等价性

64 张图上得到 527 个匹配实例，各图同类框数均相同。按类别匹配后，框与二值掩码的最小 IoU 均为 **1.0**，分数最大绝对误差为 **3.96×10⁻⁶**。两个分支的原始解码框、掩码系数和原型逐元素相同，三尺度头部输出在 sigmoid 前的最大绝对差为 6.10×10⁻⁵。64 张图全部通过预登记的数值条件。[逐图预测一致性](../artifacts/stage4/quality.json)

## 复跑与复绘

使用项目环境和 COCO val2017 图像。复用阶段二保存的 `text-pe.npy` 及同目录的 `manifest.json`，程序校验图片、权重、原始标注与嵌入的哈希。从本项目目录运行，前两个路径采用[环境与数据准备](reproduce.md)中的布局。已有 COCO 副本可直接传入对应的标注和图像目录。

```bash
.venv/bin/python scripts/benchmark_prompt.py \
  --annotations data/instances_val2017.json \
  --images data/val2017 \
  --out runs/prompt-benchmark
.venv/bin/python scripts/benchmark_prompt_report.py runs/prompt-benchmark \
  --out runs/prompt-benchmark
```

只核对已发布的时延或复绘图时，可直接运行下面的 CPU 命令。脚本核对两份原始记录的 SHA-256、每轮的图像顺序和先后顺序平衡，重新生成统计和图片。

```bash
.venv/bin/python scripts/benchmark_prompt_report.py artifacts/stage4 --out runs/prompt-replay
```
