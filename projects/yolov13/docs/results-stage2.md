# 阶段 2：官方 Nano 权重基线

**范围：固定 COCO val2017 的 128 张留出图像，未训练模型，未完成完整 COCO 基准复现。** 执行时间：2026-11-30 20:59（Asia/Shanghai）。

## 实验条件

官方上游 commit：`73289949533efac82bb5f72ec19b746618656bd2`。官方权重经发布方 SHA-256 校验。Python 3.11.18、PyTorch 2.7.1+cu128，RTX 5070 Ti Laptop GPU，FP32，batch 8，imgsz 640，rect=true，无 TTA。输入预处理保持上游默认。

从按 ID 排序的 5000 张 COCO val2017 中以 seed=42 抽取 128 张。共 853 条标注，842 条非 crowd，覆盖 73 个非 crowd 类别。不是 train2017 的 COCO128，也不是完整 val2017。

## 本地实测

AP/AR 均为百分制；原始 JSON 为 0–1 小数。主表使用 pycocotools 2.0.8，默认 maxDets=100 的 COCO bbox 评价。

| 指标 | 128 张子集实测 |
| --- | ---: |
| AP50:95 | **50.92** |
| AP50 | 67.24 |
| AP75 | 53.79 |
| AP small | 26.93 |
| AP medium | 51.58 |
| AP large | 73.99 |
| AR100 | 66.16 |

框架原生 AP50:95 为 49.99、AP50 为 66.00。YOLO 标签中去除了 crowd，且 AP 实现不同，所以保留两套指标而不相互替换。没有人为调节阈值来匹配论文数字。

论文完整 val2017 报告的 Nano AP50:95 为 41.6。这不是本表的对照组：本表只有 128 张、类别覆盖和难度构成不同，不能据此声称比论文提高 9.32 AP。未估计多次抽样的方差，也没有验证完整数据集。

验证器记录推理约 2.75 ms/图（batch 8）；这是当前进程的 PyTorch 运行统计，包含其预热与执行条件影响，不是严格的 batch=1 延迟基准，也不能和论文 T4 TensorRT FP16 比较。

## 结构核对

| 项目 | 实测 |
| --- | --- |
| 结构测试 | 5/5 通过 |
| 640×640 输入解码前后输出 | 原始检测图 80²、40²、20²；解码张量 1×84×8400 |
| 超边 | 两个生成器，各 4 条 |
| FullPAD | 7 个可学习门控 |
| 未融合参数量 / THOP GFLOPs | 2,494,151 / 6.542 |
| 融合后参数量 / THOP GFLOPs | 2,481,991 / 6.373 |

GFLOPs 是工具估算，未必覆盖所有函数式矩阵运算；未融合和融合结果不能混写。融合后 6.373 取一位小数是 6.4。

## 固定样本观察

以下使用固定 ID 排序中的样本，展示阈值 conf=0.25；AP 使用 conf=0.001。图像来源和许可见 [归属说明](../artifacts/figures/ATTRIBUTION.md)。

![人物、领带与酒杯](../artifacts/figures/000000021167.jpg)

图 21167 中，两个人、领带和酒杯都有输出框。这只是定性观察，不能替代 IoU 匹配评价。

![厨房场景中的误检与漏检](../artifacts/figures/000000022705.jpg)

图 22705 的手持酒杯在展示阈值下未显示，左下区域出现额外 refrigerator 预测。保留这张图是为了记录基线的局限，不只展示成功样例。

## 可追溯证据

- [原始指标与配置](../artifacts/baseline.json)
- [图像 ID 与校验清单](../artifacts/data-manifest.json)
- [数据类别统计](../artifacts/dataset-summary.json)
- [完整预测（gzip）](../artifacts/predictions.json.gz)
- [验证原始输出](../artifacts/logs/baseline-validation.txt)
- [独立复算输出](../artifacts/logs/metrics-recomputed.txt)
- [重跑方法](reproduce.md)

截至阶段 2 的结论是：固定官方代码、权重、环境与留出数据后，结构检查、GPU 推理和可复算评价已闭环。训练收敛、完整 COCO 指标、架构改进和消融结论仍未开展。

后续进展已记录在 [阶段 3、4 报告](results-stage34.md)；本页保留阶段 2 当时的实验范围和原始结果。
