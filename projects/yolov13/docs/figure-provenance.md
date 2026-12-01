# 图表来源与复绘核对

实验图表全部由保存的测量数据经 Python / Matplotlib 绘制，没有使用图片生成模型制作实验结果。2026-12-01 对仓库全部 **8 张实验图表**重新执行绘图程序，在独立输出目录复绘后与原图比较，**8 张均逐像素一致**。核对环境为 Matplotlib 3.9.2、NumPy 1.26.4；[核对清单](../artifacts/round4-a/figure-provenance.json)保存了图片、脚本及各组证据文件的 SHA-256。

| 图表 | 绘图程序 | 主要数据来源 |
| --- | --- | --- |
| [阶段 3、4 训练曲线](../artifacts/stage34/figures/training-curves.png) | [summarize_stage34.py](../scripts/summarize_stage34.py) | 15 组 `training/*/results.csv`；阴影为三种子的样本标准差 |
| [推理配置对照](../artifacts/stage34/figures/inference-tradeoffs.png) | [summarize_stage34.py](../scripts/summarize_stage34.py) | `optimization-selection.json`、`timing.json` 及对应保存的评价指标 |
| [完整 COCO 评价](../artifacts/round3/figures/full-validation.png) | [plot_round3.py](../scripts/plot_round3.py) | 两种后端的 `full-validation/*/metrics.json` |
| [首轮 8 图训练曲线](../artifacts/round3/figures/overfit-curves.png) | [plot_round3.py](../scripts/plot_round3.py) | `overfit/results.csv` 的 1000 轮记录；虚线为预先设定的门槛 |
| [最终分配权重](../artifacts/round3/figures/assignment-weights.png) | [plot_round3.py](../scripts/plot_round3.py) | `overfit-assignment/results.json` 的 22 个目标快照 |
| [逐目标训练轨迹](../artifacts/round4-a/figures/assignment-trajectories.png) | [analyze_round4_a.py](../scripts/analyze_round4_a.py) | 六组 `assignments.jsonl.gz`，每组 1000 次真实训练前向；图示原先四个漏检类别 |
| [六组最终 AP](../artifacts/round4-a/figures/tiny-final-ap.png) | [analyze_round4_a.py](../scripts/analyze_round4_a.py) | 六组 `run.json` 的最终主协议指标；虚线为预定门槛 |
| [端到端与阶段计时](../artifacts/round4-a/figures/e2e-stages.png) | [analyze_round4_a.py](../scripts/analyze_round4_a.py) | `e2e/timing.json` 和单独同步测量的 `e2e/stages.json`；两种边界分开显示 |

轨迹图的纵轴为对数轴，显示下限截到 1e-15；原始记录保留未经绘图截断的数值。图中的门槛线、均值和标准差是注明的统计量或实验标准，不是额外生成的测量点。复绘验证数据到图像的对应关系；原始预测、指标和时间样本的真实性与一致性由各轮独立的实验审计记录支持。

另有四张 COCO val2017 检测示例，它们使用真实照片并由 `YOLO.predict` / `Results.save` 叠加预测框、类别和分数，图片来源与许可见[归属说明](../artifacts/figures/ATTRIBUTION.md)。已重新加载相同官方权重，对固定四图重新推理和保存，**四张输出的 SHA-256 及像素均与原图一致**，见[照片复跑记录](../artifacts/round4-a/photo-replay.json)。这些照片不作为统计图或精度指标。

## 复核命令

在项目目录按[数据准备步骤](reproduce-stage34.md)取得 COCO128 和固定验证子集，并准备官方 Nano 权重。阶段 3、4 绘图程序还会核对 15 个训练检查点。下载和复核命令如下。

```bash
.venv/bin/python scripts/download_checkpoints.py --stage stage34
.venv/bin/python scripts/audit_figures.py           # CPU 复绘 8 张统计图
.venv/bin/python scripts/replay_detection_figures.py  # GPU 重放 4 张检测示例
```

CPU 复绘每次在 `runs/round4-a/figure-audit/charts-*/` 新建目录，记录本次生成的图片和哈希。示例照片和本次预测的核对记录写入同级的 `photos/`。跨环境比较像素时需核对 Matplotlib、字体和渲染库版本。
