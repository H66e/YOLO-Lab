# 1,203 类文本提示的 LVIS Fixed AP

开放词表的首个问题是，模型能否仅凭英文名称识别长尾类别。使用作者开放权重 `yoloe-v8s-seg.pt`、1,203 个类名和完整 minival 清单，实测 **27.9376 框 Fixed AP**。按一位小数报告为 **27.9**，与作者 YOLOE-v8-S 文本行一致。稀有、常见、高频类别由 LVIS 的训练集频率定义。[作者基准](https://github.com/THU-MIG/yoloe/tree/40cd606cabdbe2b566d6f14a6b162c89206e9a1b#zero-shot-detection-evaluation) · [实测指标](../artifacts/lvis-text4809/metrics.json)

| 百分制 | 总体 AP | 稀有 APr | 常见 APc | 高频 APf |
| --- | ---: | ---: | ---: | ---: |
| 作者公开值 | 27.9 | 22.3 | 27.8 | 29.0 |
| 本机实测 | 27.9376 | 22.2839 | 27.8854 | 29.0012 |

常见类别 AP 保留一位小数后为 27.9，与作者表格相差 0.1 点。作者公布值只保留一位小数，原始逐框预测未用于本次对齐，现有证据无法把差异归因到某一环节。[固定版本的验证入口](https://github.com/THU-MIG/yoloe/blob/40cd606cabdbe2b566d6f14a6b162c89206e9a1b/val.py)

## 分母和计分规则

- **图像与类别。** 作者清单与标注均有 4,809 个相同的图像 ID，包含 50,672 个标注。1,203 个类名都参加推理，其中 804 类在本次评价中有可计分的正例，其余类别的逐类 AP 记为空值。
- **预测输出。** FP32、640 方形输入、batch 1、置信度 0.001、逐类多标签 NMS IoU 0.7，每图保留最多 1,000 框。全套图像共得到 4,776,378 个候选框。坐标按作者格式保留三位小数，分数保留五位小数。
- **Fixed AP。** 先跨图像按类别稳定排序，每类最多保留 10,000 框，余下 4,393,925 框。随后由 LVIS API 处理每张图中哪些类确认存在、哪些明确不存在、哪些没有穷尽标注。先在图像上过滤未知类别再截全局排名，会改变计分边界。
- **实现复核。** 为适应 16 GB 级主机内存，复算按类别分开调用固定的 LVIS API，最后拼接官方 precision/recall 张量。在前 8 张实际图的 33 个有标注类别上，将每类上限收紧到 20，和一次性评分比较，所有汇总指标的最大绝对误差为 0。完整预测另行在 CPU 上重放，逐类和汇总指标一致。

[原始推理清单](../artifacts/lvis-text4809/manifest.json) · [逐类指标与核对记录](../artifacts/lvis-text4809/metrics.json) · [完整预测下载](https://github.com/H66e/YOLO-Lab/releases/tag/v0.5.0-yoloe)

## 重新推理或复算归档

按[环境与数据准备](reproduce.md)安装依赖后，从项目目录执行。重新推理使用开放权重、MobileCLIP 和 val2017 图像，文本编码器每次处理 32 个类名。输出目录取一个新名字。

```bash
.venv/bin/python scripts/fetch_assets.py model encoder lvis
.venv/bin/python scripts/lvis_text.py --images data/val2017 --output runs/lvis-reproduction
.venv/bin/python scripts/score_lvis.py --run runs/lvis-reproduction --output runs/lvis-reproduction/metrics.json
```

只核验已发布的结果时，准备原始标注和约 59 MB 的压缩预测即可。已有预测可直接执行最后一条命令。评分器先核对文件哈希和图像顺序，再比较汇总指标及逐类 AP。

```bash
.venv/bin/python scripts/fetch_assets.py lvis
gh release download v0.5.0-yoloe --repo H66e/YOLO-Lab \
  --pattern lvis-text4809-predictions.jsonl.gz --output artifacts/lvis-text4809/predictions.jsonl.gz
.venv/bin/python scripts/score_lvis.py --verify artifacts/lvis-text4809/metrics.json
```
