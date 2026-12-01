# YOLOv13 复现与实验记录

[YOLO-Lab](../../README.md) · [论文](https://arxiv.org/abs/2506.17733) · [官方实现](https://github.com/iMoonLab/yolov13) · [实验笔记](docs/lab-notebook.md) · [复跑文档](docs/reproduce.md)

这个项目记录我基于官方实现复现 **YOLOv13-N** 的过程。除了验证预训练权重，我还希望弄清楚：论文中的模块在代码里如何工作，小预算训练为什么会退化，以及推理实现的改动能否在保持精度的同时减少耗时。

目前已完成完整 COCO val2017 的官方权重验证、15 组短预算训练、FullPAD 门控实验和 SDPA 推理优化，并补充了小样本训练诊断。完整 COCO 从零训练仍待完成。

## 复现路线

YOLOv13 的主要阅读线索是 **HyperACE 的超图特征聚合、FullPAD 的信息分发，以及深度可分离卷积带来的轻量化设计**。我先把这些概念对应到源码，再围绕基线、训练和推理逐步开展实验。

| 阶段 | 要回答的问题 | 已完成的工作 |
| --- | --- | --- |
| 1. 理解模型 | 论文概念对应哪些模块，实际张量如何流动？ | [源码对应笔记](docs/paper-notes.md)、结构检查、门控与梯度测试 |
| 2. 建立基线 | 官方权重在固定评价协议下能得到什么结果？ | 128 张固定子集验证，随后扩展到全部 5000 张 val2017，并独立复算预测 |
| 3. 训练对照 | 初始化和学习率如何影响小数据训练？ | 5 种设置 × 3 个种子，每组 30 epochs；补充 8 图记忆诊断 |
| 4. 消融与优化 | 模型是否依赖门控通路，注意力替换是否值得采用？ | FullPAD 配对训练与推理干预，SDPA、精度和分辨率对照 |

实验按实际问题逐步追加，原始配置、预测、曲线和负结果都保留在项目中。各阶段的判断与修正见[实验笔记](docs/lab-notebook.md)。

## 主要结果

### 完整 COCO 验证

使用同一份官方 YOLOv13-N 权重，在 **COCO val2017 全部 5000 张图像**上评价。输入 640、FP32、batch=8，指标由原始标注与 COCOeval 计算；表中 AP 均为百分制。

| 注意力实现 | AP50:95 | AP50 | AP75 |
| --- | ---: | ---: | ---: |
| [官方原实现](artifacts/round3/full-validation/manual/metrics.json) | 41.5928 | 57.8058 | 45.1939 |
| [SDPA 替换](artifacts/round3/full-validation/sdpa/metrics.json) | 41.5935 | 57.8061 | 45.1855 |

原实现的 AP 保留一位小数为 **41.6**，与官方报告一致。两种实现相差 **0.000679 个百分点**，满足预先设定的一致性标准。保存预测的 12 项 COCO 指标和 80 类 AP 均已独立复算。

![完整 COCO 验证结果](artifacts/round3/figures/full-validation.png)

此前 128 张子集上的 AP 为 50.9216%，明显高于完整集。这也说明了从子集检查推进到完整评价的必要性：子集用于快速检查流程，最终基准需要完整评价。具体设置、逐类结果和分析见[完整验证报告](docs/results-round3.md)。

### SDPA 推理优化

在保留 AAttn 的区域划分、Q/K/V、缩放和位置分支的基础上，将显式注意力运算替换为 PyTorch SDPA；先检查输出与梯度一致性，再进行完整模型比较。实现位于 [lab/attention.py](lab/attention.py)。

| 配置 | 网络前向中位耗时 |
| --- | ---: |
| 原实现 · FP32 · 640 | 4.639 ms |
| SDPA · FP32 · 640 | **4.130 ms** |

在 RTX 5070 Ti Laptop GPU 上，耗时减少 **10.98%**。计时使用 batch=1，每种配置测量 5 轮、共 250 个样本，并随机化配置顺序。计时包含前向与检测头解码，不含读图、预处理和 NMS。完整 COCO 精度验证使用上表的独立评价协议。

FP16 在这台机器上减少了 tensor memory，但没有带来更快的前向。因此当前推理入口采用 **官方权重 + SDPA / FP32 / 640**。其余配置与原始时延样本见[推理优化报告](docs/results-stage34.md)。

### 训练结果与后续问题

训练、开发、报告集分别使用 128、64、128 张图像，三组互不重叠。15 组正式训练统一使用 320 输入、30 epochs，比较随机初始化、关闭 FullPAD 及三个学习率的预训练微调。

降低学习率缓解了微调退化，但开发集上的选择仍是保留原始官方权重。lr=0.0001 的微调在报告集上得到 **38.815 ± 0.200 AP**，同分辨率的原始权重为 **38.888 AP**；± 为三个种子的样本标准差。完整训练表、消融结果和选择依据见[训练与消融报告](docs/results-stage34.md)。

随机初始化的短预算训练 AP 很低，于是我追加了 **8 图、1000 次更新**的记忆诊断。最终同图 AP50 为 **72.97%**，未达到预设的 95% 标准。训练损失虽然已经很低，仍有四个类别的 AP50 为 0；后续检查发现对应目标的有效分配权重极低。这提供了继续研究的线索，但原因还需要沿训练过程追踪和对照验证。详细记录见[训练诊断](docs/results-round3.md)。

接下来优先追踪逐目标的有效监督随训练如何变化，并在固定初始化和更新预算下比较输入分辨率。充分训练后的机制消融与完整 COCO 从零训练，也仍在待完成范围内。

## 快速使用

以下命令使用本项目已验证的 **Python 3.11 / PyTorch 2.7.1+cu128** 环境，需要兼容的 NVIDIA GPU 驱动。CPU 测试环境与完整数据准备见[环境说明](docs/reproduce.md)。

```bash
git clone --recurse-submodules https://github.com/H66e/YOLO-Lab.git
cd YOLO-Lab/projects/yolov13

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e third_party/yolov13
python -m pip check
python -m pytest -q

# 下载官方 Nano 权重
python scripts/download.py \
  https://github.com/iMoonLab/yolov13/releases/download/yolov13/yolov13n.pt \
  weights/yolov13n.pt --size 10570688

# 使用已选定的 SDPA / FP32 / 640 配置推理
python scripts/predict_optimized.py /absolute/path/to/image.jpg
```

推理结果写入新的 `runs/optimized/prediction*` 目录。项目使用固定子模块中的 `ultralytics`，依赖安装顺序按上面的命令执行。

| 想复跑的内容 | 操作说明 |
| --- | --- |
| 结构检查、官方权重与固定子集验证 | [基础复跑](docs/reproduce.md) |
| 多种子训练、门控实验与推理计时 | [阶段 3、4 复跑](docs/reproduce-stage34.md) |
| 完整 COCO 验证、8 图诊断与指标审计 | [补充实验复跑](docs/reproduce-round3.md) |

## 代码与实验产物

```text
projects/yolov13/
├── third_party/yolov13/   # 固定版本的官方实现
├── lab/                  # 注意力替换、种子传递与评价缓存
├── scripts/              # 数据准备、训练、评价、绘图和审计入口
├── configs/              # 实验配置与预先登记的判断标准
├── tests/                # 结构、数值、随机性与缓存检查
├── docs/                 # 阅读笔记、实验报告和复跑说明
└── artifacts/            # 原始预测、日志、曲线、指标与校验清单
```

项目现有 **28 项测试**。评价缓存校验实际权重、数据、标签、配置、源码和运行环境；结果文件与预测也分别检查完整性。历史产物及独立指标复算记录随代码保存，数据集、虚拟环境和本地运行目录留在 Git 之外。

训练检查点通过 Release 提供，可按清单核对 SHA-256：

- [v0.2.0-stage34](https://github.com/H66e/YOLO-Lab/releases/tag/v0.2.0-stage34)：15 组短预算训练的检查点，[校验清单](artifacts/stage34/checkpoint-manifest.json)。
- [v0.3.0-round3](https://github.com/H66e/YOLO-Lab/releases/tag/v0.3.0-round3)：8 图诊断的最终权重，[校验清单](artifacts/round3/checkpoint-manifest.json)。

## 来源与许可

论文为 *YOLOv13: Real-Time Object Detection with Hypergraph-Enhanced Adaptive Visual Perception*（Lei 等，2025）。官方实现固定在 [`7328994`](https://github.com/iMoonLab/yolov13/tree/73289949533efac82bb5f72ec19b746618656bd2)，本项目在此基础上增加实验与验证代码。

独立辅助代码沿用仓库 [MIT 许可](../../LICENSE)；上游实现及改编的 `lab/attention.py`、`lab/trainer.py` 保留 AGPL-3.0。详见 [NOTICE](../../NOTICE.md)；COCO 展示图片的来源与许可见[图片归属说明](artifacts/figures/ATTRIBUTION.md)。
