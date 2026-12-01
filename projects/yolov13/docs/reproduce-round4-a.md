# 方案 A 复跑

在 `projects/yolov13/` 中使用本项目虚拟环境执行。先按[基础文档](reproduce.md)及[阶段 3、4 文档](reproduce-stage34.md)准备官方权重、COCO128 和固定验证子集。以下步骤只复用已有图像，不下载 COCO train2017。

## 预算与保存位置

协议在 [round4-a.json](../configs/round4-a.json)，设计依据在[登记计划](round4-a-plan.md)。单机串行运行，累计 GPU 实验进程墙钟上限 14400 秒。管理目录采用 800MB 上限，并在距离上限 100MB 时停止，以预留一次 checkpoint 写入空间；另为 Git、代码与其他元数据预留 200MB。运行中不要在这些目录之外另存实验副本。

`scripts/run_round4_a.py` 为每个子进程保存开始与结束时间、命令、退出码、用时和峰值文件大小。失败运行同样计入时间。同名任务不能覆盖，存在未结算运行时也不能继续；发生主进程中断，应先检查子进程并如实结算。账本和压缩日志位于 `artifacts/round4-a/`，训练目录位于 `runs/round4-a/`。

已发布的 `artifacts/round4-a/` 是原始证据。复跑请使用单独的 Git 工作副本，复用已有数据与环境，不必复制大目录；先将该副本中已有的这一证据目录归档，并从干净的运行目录开始。不要在包含历史账本的目录中重置预算。如只需发布的权重，请在包含原始 `checkpoint-manifest.json` 的工作副本中执行 `scripts/download_checkpoints.py --stage round4-a`。

## 六组训练轨迹

样本直接取自上一轮固定的 `artifacts/round3/overfit/data-manifest.json`；脚本逐文件核对图像和标签哈希。每个种子运行 320、640 两个输入，均为 8 图、1000 次更新，最终只评价 `last.pt`。全部图像增强关闭，并断言 Albumentations 未启用。

```bash
for seed in 42 43 44; do
  for size in 320 640; do
    .venv/bin/python scripts/run_round4_a.py tiny-seed${seed}-${size} \
      .venv/bin/python scripts/trace_tiny_training.py --seed "$seed" --imgsz "$size"
  done
done
```

观察钩子挂在真实训练前向的 assigner 上，不额外前向、不修改损失、分配或 BN。每行 trace 对应一次更新之前的实际前向，`prior_updates=0` 表示首次前向。目标用图像名与图内标签序号标识。记录候选 anchor、正样本数、目标分数之和、类别最大预测分数与框内最大预测分数。最大类别分数并非该目标特有的置信度；一个图里有同类目标时尤其需要结合空间信息理解。

trace 来自训练模型的即时参数，最终验证沿用上游保存的 EMA 权重；两者不可当作同一个参数时刻。验证分别保存 `rect=True` 主协议和 `rect=False` 方形输入的预测、整体与逐类 AP。两种分辨率配对检查初始 state hash 与完整采样顺序 hash。相同步数并不代表相同计算成本。

## JPEG 到 CPU 检测结果

```bash
.venv/bin/python scripts/run_round4_a.py e2e \
  .venv/bin/python scripts/benchmark_e2e.py
```

固定官方权重、128 图、640 方形输入、FP32、batch=1、conf=0.25、IoU=0.7、max_det=300。模型常驻，OS 文件缓存预热。每个后端先与标准检测路径逐图比对，再运行五轮配对计时；同一轮图像顺序一致，后端顺序随机化。固定上游的参考调用通过 `SquarePredictor.pre_transform` 明确方形填充，其余步骤使用标准 YOLO.predict。

主边界从 JPEG 路径读取到 CPU 上的 Nx6 检测数组，包含读取解码、CPU 预处理、H2D/归一化、网络及头部解码、NMS/坐标还原、D2H，不包含绘图、保存、冷启动及公共 API 调度。主测量没有中间同步屏障。阶段诊断单独进行，在各阶段同步，因此其总和不等于主测量。吞吐为串行处理的 `1000 / 平均毫秒`，不能用中位延迟的倒数代替，也不是批量流水线吞吐。

## 训练容量探针

```bash
.venv/bin/python scripts/run_round4_a.py capacity \
  .venv/bin/python scripts/probe_training_capacity.py

# 追加的 loss-scale 对照，保留首组结果，使用独立名称
.venv/bin/python scripts/run_round4_a.py capacity-scale1024 \
  .venv/bin/python scripts/probe_training_capacity.py --init-scale 1024 --name capacity-scale1024
```

重复使用 128 张本地训练图，640 输入、FP16 AMP、manual 后端、两个加载 worker，microbatch 为 8 或 16，各预热 10 步、记录 50 步。计时包括取 batch、传输、前向、损失、反向、梯度裁剪和 SGD 更新。测量逐步记录 loss、AMP 是否跳过更新和峰值分配/保留显存。

该探针每个 microbatch 更新一次，不含 EMA、验证、checkpoint 保存或多卡通信；统一权重衰减也不同于官方分组参数配方。条件时间估算只计算 `118287 × 600 / 吞吐`，不能据此声称单卡配方等价于官方训练，也不能视为完整数据集的实际耗时。

## 核对指标与图表

八张统计图的复绘需要阶段 3、4 的检查点。数据准备和复绘命令见[图表来源与复核](figure-provenance.md)。

```bash
.venv/bin/python scripts/analyze_round4_a.py
.venv/bin/python scripts/audit_tiny_geometry.py
.venv/bin/python -m pytest -q
```

分析脚本在 CPU 上重新读取原始 YOLO 标签和保存的像素坐标预测，按验证器相同的 resize、letterbox、逆变换及裁剪处理标签，再重建 IoU 匹配并复算全部 12 组同图验证 AP。它复用固定上游的匹配与 AP 积分函数，同时核对 6000 步、132000 条目标记录、配对初始化与采样顺序，以及 seed42/320 对旧曲线的重现。这属于独立执行的预测重放，不能称为独立实现了另一套 AP 算法。几何审计另保存变换后的原图坐标标签，便于检查 IoU 边界。

轨迹中的 `target_weight≥1` 仅用于事后描述达到较强监督的时刻，不是预登记的成功门槛。成功门槛仍为 AP50≥95%、AP50:95≥70%，使用最终 checkpoint，不挑 epoch。
