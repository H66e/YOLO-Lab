# YOLO-Lab 路线图

| 工作线 | 当前事实 | 下一步边界 |
| --- | --- | --- |
| 仓库组织 | 从单项目调整为独立复现项目、研究课题和公共工具 | 后续项目按同一登记方式加入，依赖和证据保持独立 |
| YOLOv13 | [登记范围已结项](../projects/yolov13/README.md) | 全 COCO 从零训练和充分训练后的模块消融属于开放问题，供后续独立课题选用 |
| YOLOE | [v8-S 四阶段复现已完成](../projects/yoloe/README.md) | 已完成[五组参考图配对](../projects/yoloe/docs/prompt-banks.md)。全量开放词表预训练、LVIS 全验证集掩码 AP 和跨数据集提示效果仍待验证 |
| 后续论文 | 尚未选定 | 确定论文后新增复现项目，不挤入已有项目目录 |
| 组织切片提示分割 | [PanNuke 两类核融合试验](../research/pannuke-fusion/README.md)完成两档学习率与双种子对照 | [274 张共存切片的新参考框检验](../research/pannuke-fusion/switch/README.md)未达到双向类型选择标准，其他折仍待检验 |

参考：[YOLOv13 四阶段记录](../projects/yolov13/docs/roadmap.md) · [研究入口](../research/README.md) · [研究流程](research-workflow.md)
