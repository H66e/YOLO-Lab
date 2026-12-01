# 重跑阶段 3、4

下列命令均从 `projects/yolov13/` 项目目录执行，使用该项目的独立环境。

环境安装与官方 Nano 权重校验沿用 [前两阶段说明](reproduce.md)。当前脚本面向 Linux、Python 3.11 和单张 CUDA GPU。本次训练使用 FP32、约 2 GB GPU tensor memory；耗时取决于硬件。

## 1. 数据和模块检查

从仓库根目录、激活 `.venv` 后执行：

```bash
python scripts/prepare_data.py --count 128 --seed 42
python scripts/download.py \
  https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip \
  data/coco128.zip --size 6983030
python scripts/prepare_stage34.py
python -m pytest -q
```

第一步重建阶段 2 的固定报告子集；后面的步骤只增加训练和开发数据，不将报告图放入训练。COCO128 ZIP 内没有标签文件的图像按该归档及上游规则作为背景图处理，manifest 的 `label_sha256=null` 明确保留这一情况。

## 2. 重新训练（实际运行 15 次）

```bash
python scripts/run_training_matrix.py --rerun
python scripts/run_training_matrix.py --followup --rerun
python scripts/run_stage34_evaluations.py
```

`--rerun` 会先将对应的已发布运行证据移动到本地 `runs/repeated-evidence/<时间>/`，再生成新结果，不无声覆盖。新指标会改变 Git 工作区中的证据文件，可用 `git diff` 对照。没有 `--rerun` 时只跳过本地检查点存在且校验通过的已完成运行；若只有 Git 中的报告而没有权重，会明确报错，避免把“读到了旧报告”当成重新训练。

训练包含：从零训练、预训练初始化、从零关闭 FullPAD，各 3 个种子；再增加 0.001 与 0.0001 两个微调学习率，各 3 个种子。全部 30 epochs，320 输入。正式实验将 seed 同时传给模型初始化、采样器和 worker。epoch 内的门控状态及实际 generator seed 写入运行记录。

每次先以开发集选择 checkpoint，再以开发集平均 COCO AP 选择训练路线，最后评价报告集。不要根据报告集反复调参。`pilot-fixed-loader` 是独立性不足的先导数据，不参与最终均值/标准差。

## 3. 工程优化与门控干预

```bash
python scripts/run_optimization.py
python scripts/run_gate_intervention.py
python scripts/summarize_stage34.py
python scripts/audit_stage34.py
```

优化使用原始官方权重，而非新训练权重。5 个条件均使用相同 GPU、固定 batch=1，随机顺序测量 5 轮，每轮先预热 20 次，再计时 50 次；不在有其他 GPU 计算任务时计时。脚本输出所有时延样本，测量不含 IO、图像预处理和 NMS。

当前版本只有完整指纹和输出校验都通过的精度缓存才会复用；计时重新测量。旧版已发布记录需用 `--refresh-cache` 明确归档后重跑，详见下方缓存规则。优化选择标准在 `configs/stage34.json` 中登记，不根据报告集改变标准。

`run_gate_intervention.py` 只关闭官方已训练权重的门控；它不是重新训练消融。训练消融对应 `scratch_no_fullpad` 的三次正式运行。

## 4. 只下载权重并复算

实验权重通过 [GitHub Release](https://github.com/H66e/YOLOv13-Lab/releases/tag/v0.2.0-stage34) 发布，不放入普通 Git 历史。

```bash
python scripts/download_checkpoints.py --name pretrained_lr1e4_seed42
# 或下载全部正式实验 best.pt：
python scripts/download_checkpoints.py --name all
```

下载地址、大小和 SHA-256 均在 `artifacts/stage34/checkpoint-manifest.json`。归档预测的指标复算只需 CPU、数据标注和 `audit_stage34.py`，不必下载所有权重。检查点只是短预算实验产物，不代表充分训练或推荐部署模型。

## 5. 使用已选推理配置

```bash
python scripts/predict_optimized.py /absolute/path/to/image.jpg
```

该入口使用 SDPA、FP32、640 输入，结果保存到新的 `runs/optimized/prediction*` 目录。包装器在调用结束后恢复上游 forward，不改子模块源码。

GPU 型号、驱动和 PyTorch kernel 选择可能改变速度与细微数值；三个种子的波动也不是充分的统计显著性证据。复跑时保留新环境和原始结果，不要求跨平台逐位相同。

## 后续版本的评价缓存规则

下一轮将缓存改为实际权重、图像、标签、标注、参数、实现和环境的内容指纹，并校验预测与指标文件。旧版阶段 3、4 记录没有新完成标记，仍可审计，但不能作为新格式缓存命中。若需要在相同运行名下重新评价，给 `run_stage34_evaluations.py`、`run_optimization.py`、`run_gate_intervention.py` 增加 `--refresh-cache`；旧目录会先移入 `evaluations/archive/`。已经验证的同条件缓存可正常命中，不会再次推理。
