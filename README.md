# YOLOv13-Lab

从论文阅读到可复算实验的 YOLOv13 学习型复现项目。以问题、代码检查、实测结果和修正理解组织记录，基于 [iMoonLab 官方实现](https://github.com/iMoonLab/yolov13)，不声称独立重写模型。

**四个阶段已完成：代码理解、权重验证、小预算训练对照、消融与推理优化。** 这不等于完整论文指标复现：尚未完成全 COCO 从零训练、完整 5000 张 val2017 验证，也没有证明随机初始化已收敛。

## 当前结论

- 15 次正式训练（5 种配置 × 3 个 seed），每次 30 epochs。低学习率缓解微调退化，但开发集仍未超过原始官方权重，因此保留官方权重。
- 训练/开发/报告分别为 128/64/128 张，图像 ID 与 SHA-256 无交集。三种子采样与 worker 随机性经过验证；先导实验单独归档。
- **SDPA + FP32 / 640**：当前 GPU 网络前向中位耗时 **4.639 → 4.130 ms，减少 10.98%**，报告集 AP **50.922% → 50.927%**，精度基本不变。
- 9 项测试通过；44 组保存预测的 COCO 指标独立复算一致。

环境：RTX 5070 Ti Laptop GPU，Python 3.11.18，PyTorch 2.7.1+cu128。计时为 batch=1 的网络前向与解码，不含 IO、预处理和 NMS，不与论文 TensorRT 延迟直接比较。AP 来自固定子集，不与论文完整 COCO AP 直接比较。

## 四阶段安排

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| 1 | 论文理解、源码对应、环境和结构检查 | 已完成 |
| 2 | 官方权重推理、固定留出子集验证、结果复算 | 已完成 |
| 3 | 短预算训练、初始化与学习率对照、多种子统计 | 已完成，未充分收敛 |
| 4 | FullPAD 消融与干预、SDPA/精度/分辨率比较、总结 | 已完成，限定结论范围 |

## 正式训练结果

320 输入，报告集 COCO AP50:95（百分制）；± 为 3 个种子的样本标准差。

| 设置 | AP50:95 |
| --- | ---: |
| 随机初始化，lr=0.01 | 0.044 ± 0.031 |
| 随机初始化，关闭 FullPAD | 0.011 ± 0.017 |
| 预训练，lr=0.01 | 8.641 ± 3.926 |
| 预训练，lr=0.001 | 36.238 ± 1.209 |
| 预训练，lr=0.0001 | 38.815 ± 0.200 |
| 原始官方权重，不继续训练 | 38.888 |

从零训练 AP 很低，不能据此判断 FullPAD 的有效性；小数据微调也没有带来可靠提升。我们保留负结果，最终推理优化在原始官方权重上实施，不把不同分辨率的 AP 混作训练提升。

![训练曲线](artifacts/stage34/figures/training-curves.png)

## 阅读与复跑

1. [论文到代码](docs/paper-notes.md)：模块理解与检查点。
2. [实验笔记](docs/lab-notebook.md)：初步判断、实测与修正。
3. [阶段 2 基线报告](docs/results-stage2.md)：原始权重子集验证。
4. [阶段 3、4 完整报告](docs/results-stage34.md)：训练、消融、优化与局限。
5. [环境与基础验证](docs/reproduce.md) / [阶段 3、4 复跑](docs/reproduce-stage34.md)。
6. [实验检查点 Release](https://github.com/H66e/YOLOv13-Lab/releases/tag/v0.2.0-stage34) / [SHA-256 清单](artifacts/stage34/checkpoint-manifest.json)。

```bash
git clone --recurse-submodules https://github.com/H66e/YOLOv13-Lab.git
cd YOLOv13-Lab
# 按 docs/reproduce.md 安装环境、下载官方权重后：
python -m pytest -q
python scripts/predict_optimized.py /absolute/path/to/image.jpg
```

数据准备、15 次训练和指标审计的完整命令见复跑说明。`artifacts/` 保存原始预测、日志、时延样本、曲线及数据清单；数据、虚拟环境和运行目录不提交 Git。正式训练 best.pt 在 Release 中发布，下载时核对 SHA-256。

## 来源与许可

- 论文：[YOLOv13: Real-Time Object Detection with Hypergraph-Enhanced Adaptive Visual Perception](https://arxiv.org/abs/2506.17733)，Lei 等，2025。
- 上游固定 `73289949533efac82bb5f72ec19b746618656bd2`，通过子模块引用并保留 AGPL-3.0。
- 独立实验辅助代码沿用根目录 MIT；改编自上游的 `lab/attention.py`、`lab/trainer.py` 为 AGPL-3.0-only，详见 [NOTICE](NOTICE.md)。COCO 图片保留 [原许可及归属](artifacts/figures/ATTRIBUTION.md)。
- 项目使用 AI 编程助手协助实现、执行与整理；过程和结果对应实际工作，不构造研究天数、身份经历或未运行结果。
