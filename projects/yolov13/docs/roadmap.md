# YOLOv13 四阶段记录

| 阶段 | 研究问题 | 实验记录 |
| --- | --- | --- |
| 1. 理解结构 | HyperACE 如何聚合特征，FullPAD 又把特征送到哪些层？ | [论文与源码对应](paper-notes.md) |
| 2. 验证基线 | 从固定子集扩大到完整 val2017 后，官方权重能达到多少 AP？ | [128 图基线](results-stage2.md) · [5000 图验证](results-round3.md) |
| 3. 训练对照 | 初始化、学习率和输入分辨率怎样影响小预算训练？ | [三种子训练](results-stage34.md) · [8 图记忆诊断](results-round4-a.md) |
| 4. 消融与优化 | 关闭门控怎样影响检测？替换注意力带来的前向收益能保留多少到完整推理流程？ | [门控消融与前向计时](results-stage34.md) · [端到端计时](results-round4-a.md) |

结项结论与复跑入口汇总在[项目首页](../README.md)。实验设计和判断随证据变化的过程见[实验笔记](lab-notebook.md)。
