# YOLOv13-Lab

从论文阅读到可复算基线的 YOLOv13 学习型复现项目。以问题、代码检查、实测结果和修正理解组织记录，基于 [iMoonLab 官方实现](https://github.com/iMoonLab/yolov13)，不声称独立重写模型。

**阶段 1、2 已完成；阶段 3、4 未开展。** 本次运行日期为 2026-11-30，所有提交对应实际进展。当前结果是官方预训练 Nano 权重在 **128 张 COCO val2017 固定子集**上的验证，不是完整 COCO 训练复现。

## 四阶段安排

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| 1 | 论文理解、源码对应、环境和结构检查 | 已完成 |
| 2 | 官方权重推理、留出子集验证、结果复算 | 已完成 |
| 3 | 小规模训练与公平对照 | 未开展 |
| 4 | 优化、消融与总结 | 未开展 |

## 当前实测

环境：RTX 5070 Ti Laptop GPU，Python 3.11.18，PyTorch 2.7.1+cu128，imgsz 640，FP32。数据：val2017 按 ID 排序后随机抽取 128 张，seed=42，覆盖 73 个非 crowd 类别。

| 验证项 | 结果 |
| --- | ---: |
| 结构不变量测试 | 5/5 通过 |
| COCOeval AP50:95 | **50.92%** |
| COCOeval AP50 | 67.24% |
| COCOeval AP75 | 53.79% |
| 原始预测独立复算 | 与保存指标一致 |

**这些指标不能与论文完整 5000 张 val2017 的 41.6 AP 直接比较，也不代表精度提升。** 官方权重校验、样本清单和全部预测均可追溯；未运行训练或超参数搜索。

## 阅读与复跑

1. [论文到代码](docs/paper-notes.md)：HyperACE、FullPAD、轻量模块与检查点。
2. [实验笔记](docs/lab-notebook.md)：从初步理解到检查后的修正。
3. [阶段 2 结果报告](docs/results-stage2.md)：协议、指标、误检漏检和局限。
4. [复跑说明](docs/reproduce.md)：环境、数据、验证和独立复算命令。
5. [四阶段安排](docs/roadmap.md)：本次边界与后续问题。

```bash
git clone --recurse-submodules https://github.com/H66e/YOLOv13-Lab.git
cd YOLOv13-Lab
# 按 docs/reproduce.md 安装独立环境后：
python -m pytest -q
python scripts/prepare_data.py --count 128 --seed 42
python scripts/validate.py --device 0
python scripts/recompute_metrics.py
```

首次运行还需下载官方权重，完整步骤和校验值见复跑说明。大数据、权重和虚拟环境不提交到 Git；`artifacts/` 保留小体积证据与可视化。

## 来源与许可

- 论文：[YOLOv13: Real-Time Object Detection with Hypergraph-Enhanced Adaptive Visual Perception](https://arxiv.org/abs/2506.17733)，Lei 等，2025。
- 官方源码固定为 `73289949533efac82bb5f72ec19b746618656bd2`，通过 `third_party/yolov13` 子模块引用并保留 AGPL-3.0。
- 原有根目录 MIT LICENSE 仅覆盖独立实验辅助代码，不改变上游或 COCO 照片的许可。图片归属见 [ATTRIBUTION](artifacts/figures/ATTRIBUTION.md)。
- 项目使用 AI 编程助手协助实现、执行与整理；实验和提交按真实执行记录，不构造研究天数、身份经历或未运行结果。
