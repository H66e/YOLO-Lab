# 如何重跑前两个阶段

从 `projects/yolov13/` 项目目录执行。需要 Python 3.11、git；GPU 推理需要与 CUDA 12.8 兼容的驱动。实测环境见 [environment.json](../artifacts/environment.json)，完整依赖见 [requirements-lock.txt](../requirements-lock.txt)。不要另外安装 PyPI 的 `ultralytics` 替换固定子模块。

## 环境

```bash
git clone --recurse-submodules https://github.com/H66e/YOLO-Lab.git
cd YOLO-Lab/projects/yolov13
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e third_party/yolov13
python -m pip check
python scripts/environment.py
python -m pytest -q
```

`requirements-lock.txt` 包含 `+cu128` 版本，先装指定 PyTorch 后再装 lock，避免从普通 PyPI 寻找 CUDA 专用轮子。若使用国内镜像，PyTorch 可选择 `https://mirror.nju.edu.cn/pytorch/whl/cu128`，普通依赖可选择 `https://pypi.tuna.tsinghua.edu.cn/simple`。CPU 仅运行结构测试时安装官方 CPU 轮子，再装 `requirements.txt`，不要装 GPU lock。

本次未装外部 FlashAttention，运行的是固定上游 `AAttn.forward` 的显式矩阵乘法/softmax 路径。上游启动日志虽提到 SDPA，但该函数实际没有调用 SDPA；这里按代码路径说明，不将日志文案当成实现依据。

## 权重、数据与基线

```bash
python scripts/download.py \
  https://github.com/iMoonLab/yolov13/releases/download/yolov13/yolov13n.pt \
  weights/yolov13n.pt --size 10570688
python scripts/prepare_data.py --count 128 --seed 42
python scripts/inspect_model.py
python scripts/validate.py --device 0
python scripts/recompute_metrics.py
```

权重 SHA-256 必须是 `6653035017b0f111f80ec11ed914874ea85699b104aeac1e46e517d16889d6b7`，验证脚本会强制核对。来源为作者 GitHub release 的 digest。

数据脚本从 COCO 官方 S3 ZIP 中读取目标文件，校验 ZIP CRC，再保存 SHA-256。它保留原始验证集标注、固定 128 张图、YOLO 检测框标签和清单。固定抽样先于预测，重复运行使用相同 seed 和 ID 排序，得到同一子集。数据约几十 MB，模型约 10 MB；CUDA 环境本身另占数 GB。

`data/coco/subset.yaml` 的 `train` 是上游配置校验要求的占位字段，**不能用于训练**；它只用于本阶段的权重验证。后续训练使用独立的 `data/stage34/dataset.yaml`。

每次验证创建新的 `runs/baseline*` 目录，精选证据输出到 `artifacts/`。重新运行会更新 artifacts，因此若需保留本次基线，先使用新分支或复制该目录。

## 评价协议

- 官方 YOLOv13-N 权重；640 输入、batch 8、FP32、rect=true、无 TTA。
- AP 预测阈值 conf=0.001，NMS IoU=0.7，每图最多保留 300 框。
- COCOeval 使用原始 bbox/crowd 标注、固定图像 ID，默认 maxDets=[1,10,100]。它与 NMS 前后最多 300 框的设置并不矛盾。
- 框架 AP 另行保存：YOLO 标签不包括 crowd，且 AP 插值实现与 COCOeval 有差别。因此主报告以 COCOeval 为准，两套数值不能混用。
- 展示图采用 conf=0.25，不使用这个较高阈值计算 AP。展示前四个固定 ID，不按效果挑选。
- `predictions.json.gz` 保存用于 COCOeval 的完整预测，可在 CPU 上独立复算。

## 文件用途

| 路径 | 用途 |
| --- | --- |
| `artifacts/data-manifest.json` | 抽样规则、图像 ID、来源与校验值 |
| `artifacts/model-inspection.json` | 640 输入形状、参数量、超边与门控 |
| `artifacts/baseline.json` | 配置、原始小数指标、速度和边界 |
| `artifacts/predictions.json.gz` | 可复算的原始预测 |
| `artifacts/logs/` | 测试与正式评价输出，不含安装排障 |
| `artifacts/figures/` | 固定样本的预测可视化 |

阶段 1、2 当时未运行训练、架构改动或超参数搜索；后续训练与优化见 [阶段 3、4 复跑说明](reproduce-stage34.md)。完整 5000 张验证已在补充轮完成，使用独立配置和数据清单；请按 [补充轮复跑说明](reproduce-round3.md) 执行，保留原 128 张基线。
