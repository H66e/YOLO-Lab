# YOLOv13-N 复现

在 COCO val2017 全部 5000 张图像上，官方 Nano 权重取得 **41.59 AP**，按一位小数报告为 **41.6**，与作者公布的结果一致。四阶段复现已结项，覆盖官方权重验证、小预算训练、门控消融与推理评测。完整 COCO 从零训练及充分训练后的模块收益仍待验证。[论文](https://arxiv.org/abs/2506.17733) · [固定上游版本](https://github.com/iMoonLab/yolov13/tree/73289949533efac82bb5f72ec19b746618656bd2)

## 从结构到实验

YOLOv13-N 用 HyperACE 聚合三种尺度的特征，再通过 FullPAD 门控将增强信息送回检测网络。Nano 实例中有两个超边生成器，各生成 4 条超边，7 个门控学习各通路的残差系数。在随机初始化时门控为零，加载官方权重后部分系数为负，因此消融实验同时检查了门控的初始状态、训练过程和关闭已训练门控后的结果。[源码阅读](docs/paper-notes.md) · [模型结构实测](artifacts/model-inspection.json)

## 实验结论

| 问题 | 实测结果 | 报告与复跑 |
| --- | --- | --- |
| 替换注意力实现会影响检测精度吗？ | 同一份官方权重，输入 640、FP32、batch=8。显式注意力为 41.5928 AP，PyTorch SDPA 为 41.5935 AP。 | [完整 COCO 验证](docs/results-round3.md) · [复跑](docs/reproduce-round3.md) |
| 小预算训练能解释 FullPAD 的贡献吗？ | 15 组短训练中，随机初始化的基线精度过低，难以估计模块收益。在已训练的官方权重上关闭门控，128 图报告集 AP 从 50.92 降至 21.40，说明这份权重依赖该通路。 | [训练与消融](docs/results-stage34.md) · [复跑](docs/reproduce-stage34.md) |
| 模型能记住 8 张训练图吗？ | 每组 1000 次更新。原评价协议下六组均未达标。评价输入与训练逐像素一致时，640 输入有 2/3 个种子达标，320 为 0/3。 | [逐目标轨迹与通过标准](docs/results-round4-a.md) · [复跑](docs/reproduce-round4-a.md) |
| SDPA 能缩短整次检测的耗时吗？ | RTX 5070 Ti Laptop，640 方形输入、FP32、batch=1，模型和文件缓存已预热。从读取 JPEG 到检测框回到 CPU，五轮中 SDPA 均更快，配对降幅中位数为 **6.93%**。 | [端到端计时与阶段分解](docs/results-round4-a.md) · [原始计时](artifacts/round4-a/e2e/timing.json) |

最初在固定的 128 张图上测得 50.92 AP，扩到完整验证集后是 41.59 AP。因此我用同一子集比较门控等改动的影响，用完整验证集核对论文基准。[四阶段记录](docs/roadmap.md) · [实验笔记](docs/lab-notebook.md)

在 128 张训练图上，我把随机初始化和官方权重微调都跑了三个种子。降低学习率减轻了微调退化。学习率为 0.0001 时，在 320 输入的报告集上得到 38.815 ± 0.200 AP，同条件下原始权重为 38.888 AP，开发集也支持继续使用官方权重。± 表示三个种子的样本标准差。[逐种子结果](artifacts/stage34/training-results.csv)

## 运行与核对

按[环境与官方权重准备说明](docs/reproduce.md)安装依赖并下载权重。在项目目录可运行单图预测。

```bash
.venv/bin/python scripts/predict_optimized.py /absolute/path/to/image.jpg
```

若要独立核对最初的 128 图结果，准备好固定子集标注后，可在 CPU 上直接用归档预测重算 COCO AP。

```bash
.venv/bin/python scripts/recompute_metrics.py
```

8 张统计图均可从保存数据重新绘制，4 张 COCO 示例可用官方权重重新预测并叠加检测框。脚本、输入文件与核对结果见[图表来源](docs/figure-provenance.md)。15 组短训练及 8 图诊断的最终发布文件可在 [GitHub Releases](https://github.com/H66e/YOLO-Lab/releases) 中按阶段下载。代码与 COCO 照片的许可分别见[第三方声明](../../NOTICE.md)和[图片归属](artifacts/figures/ATTRIBUTION.md)。
