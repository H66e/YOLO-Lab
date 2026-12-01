# YOLO-Lab

围绕 YOLO 与目标检测开展论文复现、对照实验和后续研究的学习型仓库。从具体问题出发，记录阅读理解、实验设计、实测结果和修正判断的过程。

## 项目导航

| 项目 | 当前状态 | 入口 |
| --- | --- | --- |
| YOLOv13 | 完整 COCO 权重验证、三种子训练轨迹与端到端评测完成；全 COCO 从零训练未完成 | [项目主页](projects/yolov13/README.md) · [最新报告](projects/yolov13/docs/results-round4-a.md) |
| YOLOE | 预留，等待明确开始指令；尚未启动复现 | [项目说明](projects/yoloe/README.md) |
| 后续研究 | 可新增论文复现，也可围绕已有基线建立独立研究课题；当前没有宣称已验证的创新结果 | [研究入口](research/README.md) |

YOLOv13 当前的完整 COCO val2017 AP 为原实现 **41.5928%**、SDPA **41.5935%**。最新端到端计时的五轮配对中位降幅为 **6.93%**；六组同图训练揭示了种子与输入几何敏感性，原主协议仍未通过。详细协议、数据范围和局限留在项目报告中。

## 仓库布局

```text
projects/
  yolov13/          # 独立依赖、固定上游、代码、配置、测试与历史证据
  yoloe/            # 仅 README 和项目登记，等待开始
research/           # 后续独立研究课题，可引用多个复现基线
  README.md
shared/             # 共享组件的提取原则，暂不放模型代码
tools/              # 项目发现、运行入口和结构校验；仅依赖 Python 标准库
tests/              # 仓库工具测试，不加载检测模型
templates/          # 新复现项目与研究课题模板
docs/               # 架构、研究流程、路线图和迁移说明
```

每个实际运行的项目拥有自己的 `.venv/`、`data/`、`weights/`、`runs/`；原始数据和大权重不纳入 Git。`artifacts/` 保存可审计证据，按项目归属组织。不同上游即使都导出 `ultralytics` 包，也使用独立环境。

## 使用入口

```bash
git clone --recurse-submodules https://github.com/H66e/YOLO-Lab.git
cd YOLO-Lab
python3 tools/lab.py list
python3 tools/lab.py show yolov13

# 先按 YOLOv13 的复跑文档创建 projects/yolov13/.venv，再执行：
python3 tools/lab.py test yolov13
python3 tools/lab.py run yolov13 predict -- /absolute/path/to/image.jpg
# 只查看实际命令和工作目录：
python3 tools/lab.py --dry-run run yolov13 validate-full -- --backend both

# 仓库自身检查不需要 PyTorch、GPU 或任何项目环境：
python3 tools/check_repository.py
python3 -m unittest discover -s tests -v
```

统一入口使用项目的 Python 和工作目录，透传原脚本参数；没有注册的训练或评价不会自动启动。`planned` 项目不能通过入口运行。已有脚本也可在项目目录内直接执行，详见 [YOLOv13 复跑文档](projects/yolov13/docs/reproduce.md)。

## 研究组织

- [仓库架构](docs/architecture.md)：目录边界、环境隔离和扩展方式。
- [研究流程](docs/research-workflow.md)：从复现到研究的四个阶段、证据和提交习惯。
- [路线图](docs/roadmap.md)：已经完成、等待开始和仍待验证的内容。
- [迁移说明](docs/migration.md)：旧路径、历史 Release、数据和缓存的处理。
- [新增复现项目](templates/reproduction.md) / [新增研究课题](templates/study.md)。

## 来源与许可

独立辅助代码与文档沿用根目录 [MIT](LICENSE)。各项目引用的上游及改编代码保留自身许可；YOLOv13 子模块和相关改编文件为 AGPL-3.0。详见 [NOTICE](NOTICE.md) 和项目内的来源说明。
