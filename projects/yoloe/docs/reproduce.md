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

## 仅在 CPU 上复算指标

若只需要从已发布的检测框和掩码复算 AP，可从项目目录创建下面的轻量环境。完整环境可以直接执行同样的复算命令。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install setuptools==79.0.1 wheel==0.45.1 numpy==1.26.4 pycocotools==2.0.8 \
  matplotlib==3.9.2 opencv-python-headless==4.9.0.80
.venv/bin/python -m pip install --no-build-isolation --no-deps -e third_party/yoloe/third_party/lvis-api
```

[COCO 框与掩码](coco-evaluation.md) · [LVIS Fixed AP](lvis.md) · [五组参考图的 42 份预测](prompt-banks-protocol.md)

## 一张图上按名称查找实例

```bash
.venv/bin/python scripts/fetch_assets.py model encoder
.venv/bin/python scripts/predict.py third_party/yoloe/ultralytics/assets/bus.jpg \
  --names person bus --output runs/example.jpg
```

模型与文本编码器共约 630 MB。可替换输入图片或英文类名列表，将检测框、类别分数和实例掩码叠加到输出图片。CPU 可指定 `--device cpu`。脚本逐文件核对发布权重 SHA-256，再交给作者实现加载。[资源清单和下载代码](../scripts/fetch_assets.py) · [作者权重](https://huggingface.co/jameslahm/yoloe/tree/b584da188a198a2e6aa0e013d3fef6d55b212603) · [Apple 文本编码器](https://huggingface.co/apple/MobileCLIP-B-LT)

## 准备完整评价数据

如本机已有 COCO，直接将原始 JPEG 目录和标注文件传给各评价脚本即可。本次 LVIS 与 COCO 共用同一套 val2017 图像。全新机器可执行以下命令，下载脚本以 SHA-256 核对各权重、图像压缩包和选取的标注文件。

```bash
.venv/bin/python scripts/fetch_assets.py val-images val-annotations lvis transfer prompt-free support train
.venv/bin/python -m zipfile -e data/val2017.zip data
.venv/bin/python -m zipfile -e data/coco128.zip data
```

图像位于 `data/val2017`，COCO 实例标注为 `data/instances_val2017.json`，LVIS 标注为 `data/lvis_minival.json`。视觉提示读取解压后的 `data/coco128`，小预算训练直接读取带多边形标签的 `data/coco128-seg.zip`。二者的标签格式不同。LVIS 使用 GLIP 发布的补充文件名版本，核对过全部 4,809 个图像 ID 与作者的 minival 清单。[LVIS 标注来源](https://huggingface.co/GLIPModel/GLIP/blob/66ee3ae9a3b8cee0cf78f10ef5fc9a3725db02a1/lvis_v1_minival_inserted_image_name.json) · [作者图像清单](https://github.com/THU-MIG/yoloe/blob/40cd606cabdbe2b566d6f14a6b162c89206e9a1b/tools/lvis/minival.txt)
