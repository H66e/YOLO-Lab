# YOLOv13-N 目标检测复现

在 COCO val2017 全部 5,000 张图像上，YOLOv13-N 官方权重取得 **41.59 AP**，保留一位小数后与论文报告的 **41.6 AP** 一致。在同一份权重上，将区域注意力改用 PyTorch SDPA 后得到 **41.59 AP**。在一台 RTX 5070 Ti Laptop 上，从读取 JPEG 到检测框回到 CPU，五轮配对测量的耗时降幅中位数为 **6.93%**。[论文](https://arxiv.org/abs/2506.17733) · [作者实现与官方基准](https://github.com/iMoonLab/yolov13/tree/73289949533efac82bb5f72ec19b746618656bd2)

这次复现选用 Nano 模型，在一张 12 GB 显卡上完成。四个阶段依次检查网络结构、验证官方权重、对照小预算训练、评估门控与推理优化。完整 COCO 从零训练仍待完成。下面分别给出每个结论使用的数据、对照和适用范围。[实验笔记](docs/lab-notebook.md) · [四阶段记录](docs/roadmap.md)

## 快速开始

从头安装并在上游自带的公交车照片上运行一次检测。下列命令使用实测的 Python 3.11 和 CUDA 12.8 版 PyTorch，需要兼容的 NVIDIA 驱动。已有本仓库的读者可在仓库根目录执行 `git submodule update --init --recursive`，然后进入 `projects/yolov13`。

```bash
git clone --recurse-submodules https://github.com/H66e/YOLO-Lab.git
cd YOLO-Lab/projects/yolov13
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e third_party/yolov13

python scripts/download.py \
  https://github.com/iMoonLab/yolov13/releases/download/yolov13/yolov13n.pt \
  weights/yolov13n.pt --size 10570688
python scripts/predict_optimized.py third_party/yolov13/ultralytics/assets/bus.jpg
```

带框图保存在 `runs/optimized/prediction*` 下。把最后一个参数换成本地图片路径即可检测自己的图像。该入口使用 SDPA、FP32 和 0.25 置信度阈值。下文的精度验证和计时各有独立脚本，以便固定输入形状、阈值和计时范围。[预测脚本](scripts/predict_optimized.py) · [环境、权重校验与数据准备](docs/reproduce.md)

## 阶段一 · 从论文结构到 Nano 实例

普通卷积从局部邻域聚合特征。YOLOv13 的 HyperACE 先把三个尺度的特征对齐，再学习哪些空间位置应该共同参与一条超边。`AdaHyperedgeGen` 利用当前输入的全局均值与最大值调节超边原型，为每条超边分配各位置的权重。`AdaHGConv` 按这些权重将节点特征汇聚到超边，再把结果传回各位置，与局部分支的特征结合。[论文与源码对应](docs/paper-notes.md)

我用一次 640×640 前向和门控测试，核对了超边数量、门控行为和检测头输出。[结构实测](artifacts/model-inspection.json) · [结构测试与计算量](docs/results-stage2.md)

| 检查点 | Nano 实例中的观测 |
| --- | --- |
| 超边数量 | 模型缩放后有两个超边生成器，各生成 4 条超边。 |
| 增强特征的去向 | 7 个 FullPAD 门控按 `y = x + γh` 将增强特征送回网络。随机初始化时 γ 为零，官方权重中可见正、负两种系数。 |
| 检测头输出 | 单张 640×640 输入产生 80×80、40×40、20×20 三层特征。解码输出为 `1×84×8400`，每个位置对应 4 个框坐标和 80 个类别分数。 |

门控初始为零时，主路径仍能传递特征。训练期间始终将门控固定为零，可以观察网络缺少这部分输入时能学到什么。在已训练权重上临时将门控置零，则可以检验这份权重对这些通路的依赖。阶段四分别报告这两个对照。

## 阶段二 · 官方权重能否复现论文精度

先从按 ID 排序的 val2017 中，以种子 42 固定抽取 128 张图，检查标签转换、检测框和 COCOeval 能否对上。这一步得到 **50.92 AP**。扩大到全部 5,000 张后得到 **41.59 AP**，相差 9.33 个百分点。因此后续用固定子集做配对实验，用完整验证集回答论文精度问题。[128 图基线与抽样清单](docs/results-stage2.md) · [全量验证报告](docs/results-round3.md)

两种实现都用同一份官方权重，输入 640、batch 8、FP32、矩形批处理，关闭测试时增强。收集预测时设置置信度阈值 0.001、NMS IoU 0.7，每图最多保留 300 个检测。下表使用原始 COCO 标注和 COCOeval bbox 每图最多 100 个检测的评价设置。AP 指 IoU 从 0.50 到 0.95 的平均精度，按百分制表示。[原实现指标](artifacts/round3/full-validation/manual/metrics.json) · [SDPA 指标](artifacts/round3/full-validation/sdpa/metrics.json)

| 注意力实现 | AP | AP50 | AP75 | 小目标 AP | 中目标 AP | 大目标 AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 上游显式注意力 | 41.5928 | 57.8058 | 45.1939 | 20.6545 | 45.6363 | 60.2182 |
| PyTorch SDPA | 41.5935 | 57.8061 | 45.1855 | 20.6457 | 45.6435 | 60.2090 |

两种实现的 AP 差约 0.0007 个百分点，落在事先设定的 0.2 个百分点容限内。小目标与大目标的 AP 相差约 40 个百分点。在固定样例 22705 中，0.25 展示阈值下没有显示手中酒杯的框，左下方还多出一个冰箱预测。该样例保留了具体的漏检与误检，整体频率仍应从验证集统计。[固定样例 22705](artifacts/figures/000000022705.jpg) · [照片归属](artifacts/figures/ATTRIBUTION.md)

## 阶段三 · 小预算训练究竟学到了什么

训练用 COCO128 中的 128 张 train2017 图像，共 929 个框。从 val2017 另取 64 张作开发集，沿用阶段二的 128 张作报告集。三个划分的图像 ID 和图像哈希均无交集。开发集用于选检查点和比较训练方案，报告集在阶段二已经看过。官方预训练权重已接触过 train2017，这里的微调属于同域继续训练。[数据划分与训练协议](docs/results-stage34.md)

每个配置使用种子 42、43、44，各训练 30 个 epoch，固定输入 320、batch 16、SGD、FP32。先导实验中不同种子的微调曲线完全重合。检查后发现数据加载器沿用了固定的随机数生成器。将实验种子传给采样器和加载进程后，统一重跑了下面的 15 次训练。表中为 COCO AP 的均值 ± 三个种子的样本标准差。[逐种子结果](artifacts/stage34/training-results.csv) · [先导记录](artifacts/stage34/pilot-fixed-loader/README.md)

| 初始化与训练设置 | 开发集 AP | 报告集 AP |
| --- | ---: | ---: |
| 随机初始化，学习率 0.01 | 0.072 ± 0.046 | 0.044 ± 0.031 |
| 随机初始化，学习率 0.01，7 个门控固定为零 | 0.049 ± 0.040 | 0.011 ± 0.017 |
| 官方权重，学习率 0.01 | 7.439 ± 3.043 | 8.641 ± 3.926 |
| 官方权重，学习率 0.001 | 30.284 ± 0.293 | 36.238 ± 1.209 |
| 官方权重，学习率 0.0001 | 32.014 ± 0.018 | 38.815 ± 0.200 |
| 官方权重直接评价，同为 320 输入 | **32.436** | **38.888** |

对预训练模型，将学习率从 0.01 降到 0.0001，大幅减轻了精度退化。最小学习率的开发集均值仍低于原始权重，因此后续推理实验保留官方权重。从零训练的两组 AP 都接近零。要理解训练为何停在这里，我把问题缩小到模型能否记住少量图像。[训练曲线](artifacts/stage34/figures/training-curves.png) · [汇总数据](artifacts/stage34/training-summary.json)

### 用 8 张图检查训练链路

固定 8 张图、22 个标注，随机初始化，关闭增强，用 AdamW 更新 1,000 次，仅评价最终检查点。通过条件预先定为同图 **AP50 ≥ 95 且 AP50:95 ≥ 70**。第一组 320 输入实验中，框回归损失从 2.68846 降至 0.00781，但汽车、背包、滑雪板和泰迪熊四类的 AP50 仍为零。其中背包在输入中只有 8.6×11.5 像素，最终分配到了两个正样本位置，目标权重之和仅为 2.26×10⁻¹²。[逐目标检查](docs/results-round3.md)

为检验分辨率和输入几何的影响，每个种子配对运行 320 与 640 两种分辨率，保持初始权重和样本顺序一致。原矩形评价协议下，这一批图实际进入网络的尺寸分别为 352×352 和 672×672，六组全部未达标。对同一批检查点，将评价输入逐像素对齐到训练时的方形输入，320 组仍为 **0/3**，640 组为 **2/3**。这里的 AP 由框架在训练图上计算，衡量模型记住这批样本的能力。[六组测量与几何对照](docs/results-round4-a.md)

![四个漏检类别在 1,000 次更新中的目标权重轨迹](artifacts/round4-a/figures/assignment-trajectories.png)

图中每条线来自真实训练前向，颜色区分分辨率，线型区分种子。背包在 320 下的三个种子中都未学会，640 下仍有一个种子失败。轨迹说明为什么只看总损失容易漏掉个别目标。分辨率也会改变特征网格和计算量，单独量化分配策略的贡献仍需受控实验。[逐步记录与审计](artifacts/round4-a/audit.json)

## 阶段四 · 门控消融与推理优化

**FullPAD 对现有权重有多重要？** 在阶段三的从零训练中，正常门控与固定零门控的三组配对差值有正有负，两组的检测能力都很弱。换一个可回答的问题，在官方已训练权重上将 7 个门控同时置零，保持 HyperACE 计算和其余设置不变。640 输入下，128 图报告集的 AP 从 **50.922 降至 21.397**。这说明该检查点依赖门控传回的特征。要估计 FullPAD 对充分训练模型的增益，还需要在同一训练配方下分别训练两个版本至收敛。[配对消融与推理干预](docs/results-stage34.md)

**一次检测实际能省多少时间？** 改动集中在区域注意力 `AAttn`。保留区域划分、Q/K/V 投影、缩放和位置分支，将显式矩阵乘法与 softmax 换成 PyTorch 的缩放点积注意力（SDPA）。先在 CPU 双精度下核对输出、输入梯度和参数梯度，再用完整验证集核对精度。以下计时来自 RTX 5070 Ti Laptop、PyTorch 2.7.1+cu128，FP32、640 输入、batch 1。[实现](lab/attention.py) · [前向计时](artifacts/stage34/timing.json)

| 测量范围 | 上游显式注意力 | PyTorch SDPA |
| --- | ---: | ---: |
| 网络前向与检测头解码，中位耗时 | 4.639 ms | 4.130 ms |
| JPEG 读取至检测结果回到 CPU，P50 | 7.707 ms | 7.212 ms |
| 同一端到端流程，P95 | 8.779 ms | 8.446 ms |
| 同一端到端流程，串行吞吐 | 129.11 图/秒 | 137.43 图/秒 |

端到端测试使用固定的 128 张 JPEG、640 方形输入、置信度阈值 0.25。两种后端分别与相同输入几何的参考检测流程逐图核对，256 次比较的框数、类别、坐标和分数均一致。模型常驻且文件缓存预热，测量覆盖读图解码、预处理、传入 GPU、网络与检测头、NMS、坐标恢复和结果回传。每轮两个后端看到相同的图像顺序，五轮共得到每个后端 640 个样本。表中 P50/P95 来自合并样本，**6.93%** 来自五轮配对中位耗时降幅的中位数，五轮均有下降。[检测结果核对](artifacts/round4-a/e2e/quality.json) · [逐图耗时](artifacts/round4-a/e2e/timing.json) · [统计与协议](artifacts/round4-a/e2e/summary.json)

![五轮端到端时延和各处理环节的耗时](artifacts/round4-a/figures/e2e-stages.png)

前向中位耗时减少 **10.98%**。单独插入同步做分段测量时，JPEG 读取与解码在两种后端都约需 1.9 ms，这部分开销保留在整次检测中。图中的分段测量用于定位耗时，端到端结果取自全程连续计时。冷启动、视频流和并发服务需要各自测量。[分段数据](artifacts/round4-a/e2e/stages.json) · [端到端评测报告](docs/results-round4-a.md)

## 如何复核结果

在已激活的项目环境中运行下面两条命令，可以准备固定子集，然后用 CPU 和仓库归档的预测重算阶段二的 **50.92 AP**。脚本会校验标注与预测的 SHA-256。此路径无需重新运行模型。

```bash
python scripts/prepare_data.py --count 128 --seed 42
python scripts/recompute_metrics.py
```

| 想复核的结果 | 入口 |
| --- | --- |
| 完整 val2017 上两种注意力的 AP | [准备 5,000 张图、运行评价与重算指标](docs/reproduce-round3.md) |
| 15 组短训练、FullPAD 消融和前向延迟 | [训练及计时命令](docs/reproduce-stage34.md) · [逐次训练结果](artifacts/stage34/training-results.csv) |
| 8 图训练轨迹、输入几何与端到端时延 | [配对实验与重放命令](docs/reproduce-round4-a.md) · [最终权重校验清单](artifacts/round4-a/checkpoint-manifest.json) |
| 统计图、带框样例与模型文件 | [8 张图表的绘图脚本和数据、4 张照片的重放记录](docs/figure-provenance.md) · [分阶段检查点下载](https://github.com/H66e/YOLO-Lab/releases) · [第三方声明](../../NOTICE.md) |

**仍待验证的是完整训练配方。** 本机在 640 输入下用已有图像测得约 106–111 图/秒，按 118,287 张训练图、600 个 epoch 线性换算约 177–185 小时。这个估算使用短时容量测试，尚未计入全量数据读取、EMA、定期验证和检查点保存的实际开销。论文级从零训练及充分训练后的门控收益，仍需用完整训练曲线和同预算配对消融来回答。[容量测量](artifacts/round4-a/capacity-scale1024/results.json) · [实验边界](docs/results-round4-a.md)
