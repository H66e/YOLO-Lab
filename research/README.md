# 后续研究

这里用于在复现基线上建立独立研究课题，包括跨论文比较、机制分析、方法改动及工程研究。首个课题在 PanNuke 组织切片上检验了 YOLOE 参考框与 YOLOv13 HyperACE 的组合。较低学习率下，原始分割头与融合模型的三例提示宏平均 PQ 分别为 23.53 和 23.60 点。随后在 274 张新的两类核共存切片上，换用未见参考框，炎症核和上皮核的召回变化分别为 −8.10 和 +5.54 个百分点。[参考框互换实验](pannuke-fusion/switch/README.md) [实验报告与复跑入口](pannuke-fusion/README.md)

再下一轮保留了 128 张未评价的新切片，并在每次评分器拟合时留出一组参考。Logit、图内排名和困难背景三个评分方案都没有超过原分类阈值方案。记录保留了校准集上的逐步修改、18 个拟合结果及误检分解。[评分校准的负结果与反思](pannuke-fusion/calibration/README.md)

当一个问题超出单篇复现的诊断范围时，新增 `research/<id>/`。使用 [研究模板](../templates/study.md)，至少交代：研究问题、依据、可否证假设、基线源版本、控制变量、评价协议、计算预算和结果边界。

课题可引用 [YOLOv13](../projects/yolov13/README.md) 的检测基线与 [YOLOE](../projects/yoloe/README.md) 的开放词表检测、实例分割和提示对照。引用时固定 commit 或 Release 及具体协议和证据。不要复制一份可变基线后丢失来源，也不要因为两个模型名称相关就认为实验条件相同。

研究项目同样登记 `project.json`，使用 `kind: study`；`depends_on` 填已有项目 ID。自己的环境、实现、配置、运行记录和报告归属该课题。确认有两个实际使用者后，才考虑向 [shared](../shared/README.md) 提取公共代码。
