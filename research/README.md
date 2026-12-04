# 后续研究

这里用于在复现基线上建立独立研究课题。已收束的 [YOLO4Bio](pannuke-fusion/README.md) 在 PanNuke 切片上验证了 YOLOE 与 HyperACE 的融合。低学习率下，原始头与融合模型的三例提示宏平均 PQ 分别为 23.53 和 23.60。课题入口集中记录工作基线、历次对照的正负结果、阶段门槛与复跑命令。

当一个问题超出单篇复现的诊断范围时，新增 `research/<id>/`。使用 [研究模板](../templates/study.md)，至少交代：研究问题、依据、可否证假设、基线源版本、控制变量、评价协议、计算预算和结果边界。

课题可引用 [YOLOv13](../projects/yolov13/README.md) 的检测基线与 [YOLOE](../projects/yoloe/README.md) 的开放词表检测、实例分割和提示对照。引用时固定 commit 或 Release 及具体协议和证据。不要复制一份可变基线后丢失来源，也不要因为两个模型名称相关就认为实验条件相同。

研究项目同样登记 `project.json`，使用 `kind: study`；`depends_on` 填已有项目 ID。自己的环境、实现、配置、运行记录和报告归属该课题。确认有两个实际使用者后，才考虑向 [shared](../shared/README.md) 提取公共代码。
