# YOLOE 环境、数据与单图预测

以下命令从全新 checkout 开始。两个项目的上游都导出名为 `ultralytics` 的 Python 包，因此 YOLOE 有自己的环境。实验使用 Python 3.11、PyTorch 2.7.1+cu128 和 RTX 5070 Ti Laptop 12 GB。[实际环境清单](../artifacts/environment.json)

```bash
git clone --recurse-submodules https://github.com/H66e/YOLO-Lab.git
cd YOLO-Lab/projects/yoloe
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install setuptools==79.0.1 wheel==0.45.1
python -m pip install --no-build-isolation --no-deps -e third_party/yoloe -e third_party/yoloe/third_party/CLIP \
  -e third_party/yoloe/third_party/ml-mobileclip -e third_party/yoloe/third_party/lvis-api
python -m pip check
python -m pytest -q
```

## 一张图上按名称查找实例

```bash
python scripts/fetch_assets.py model encoder
python scripts/predict.py third_party/yoloe/ultralytics/assets/bus.jpg \
  --names person bus --output runs/example.jpg
```

模型与文本编码器共约 630 MB。可替换输入图片或英文类名列表，将检测框、类别分数和实例掩码叠加到输出图片。CPU 可指定 `--device cpu`。脚本逐文件核对发布权重 SHA-256，再交给作者实现加载。[资源清单和下载代码](../scripts/fetch_assets.py) · [作者权重](https://huggingface.co/jameslahm/yoloe/tree/b584da188a198a2e6aa0e013d3fef6d55b212603) · [Apple 文本编码器](https://huggingface.co/apple/MobileCLIP-B-LT)

## 准备完整评价数据

如本机已有 COCO，直接将原始 JPEG 目录和标注文件传给各评价脚本即可。本次 LVIS 与 COCO 共用同一套 val2017 图像。全新机器可执行以下命令，下载脚本以 SHA-256 核对各权重、图像压缩包和选取的标注文件。

```bash
python scripts/fetch_assets.py val-images val-annotations lvis transfer prompt-free support train
python -m zipfile -e data/val2017.zip data
python -m zipfile -e data/coco128.zip data
```

图像位于 `data/val2017`，COCO 实例标注为 `data/instances_val2017.json`，LVIS 标注为 `data/lvis_minival.json`。视觉提示读取解压后的 `data/coco128`，小预算训练直接读取带多边形标签的 `data/coco128-seg.zip`。二者的标签格式不同。LVIS 使用 GLIP 发布的补充文件名版本，核对过全部 4,809 个图像 ID 与作者的 minival 清单。[LVIS 标注来源](https://huggingface.co/GLIPModel/GLIP/blob/66ee3ae9a3b8cee0cf78f10ef5fc9a3725db02a1/lvis_v1_minival_inserted_image_name.json) · [作者图像清单](https://github.com/THU-MIG/yoloe/blob/40cd606cabdbe2b566d6f14a6b162c89206e9a1b/tools/lvis/minival.txt)

## 重跑 LVIS 开放文本检测

从项目目录运行。给输出目录一个新名字，每次完整结束后才发布该目录下的原始预测和清单。

```bash
python scripts/lvis_text.py --images data/val2017 --output runs/lvis-reproduction
python scripts/score_lvis.py --run runs/lvis-reproduction --output runs/lvis-reproduction/metrics.json
```

推理使用 1,203 个英文类别名。文本编码器每次处理 32 个类名，使词表准备适配本机显存。GPU 上对完整 4,809 图生成候选框，CPU 按类取全局前 10,000 个预测，再应用 LVIS 评价规则。内存有限时逐类运行同一 LVIS API，最后拼接 precision/recall 张量计算整体指标。脚本还在最初 8 张真实图像上，用每类上限 20 同一次性参考计算比较，核对排位和评价分组。另有合成测试专门检查同分时的稳定排序与未标注类别的截断顺序。[推理](../scripts/lvis_text.py) · [Fixed AP 复算](../scripts/score_lvis.py)

## 在 CPU 上复算发布的 LVIS 结果

归档预测逐图保存原图坐标和作者精度下的分数。使用与发布版对应的项目 checkout，从公开 Release 下载约 59 MB 的文件，与仓库中的清单放在一起。此路径只需原始标注和评价依赖，无需验证图像、模型或 GPU。

若只做 CPU 指标复算，可在项目目录单独创建下面的小环境。已经按本文开头安装完整环境的读者可以直接使用现有 Python。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install setuptools==79.0.1 wheel==0.45.1 numpy==1.26.4 pycocotools==2.0.8 \
  matplotlib==3.9.2 opencv-python-headless==4.9.0.80
python -m pip install --no-build-isolation --no-deps -e third_party/yoloe/third_party/lvis-api
```

取得已归档预测并复算。

```bash
python scripts/fetch_assets.py lvis
gh release download v0.5.0-yoloe --repo H66e/YOLO-Lab \
  --pattern lvis-text4809-predictions.jsonl.gz \
  --output artifacts/lvis-text4809/predictions.jsonl.gz
python scripts/score_lvis.py --verify artifacts/lvis-text4809/metrics.json
```

核验包括压缩预测和标注的 SHA-256、4,809 条图像记录的顺序、候选框总数、全部总体/频率指标及逐类 AP。[归档指标](../artifacts/lvis-text4809/metrics.json) · [运行清单](../artifacts/lvis-text4809/manifest.json)
