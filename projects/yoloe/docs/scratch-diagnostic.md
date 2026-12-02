# 八图随机初始化训练诊断

## 追加实验协议

线性探测中，训练分类损失下降，三次训练终点的留出框和掩码 AP 均低于零步。这使我想先检查一个更小的问题：在完全相同的训练图上，让检测器从随机权重学习，能否同时学会分类、定位和掩码？这里在训练前固定以下判据和预算。[线性探测](reproduce-probe.md)

- 使用同一 COCO128-seg 归档及原有 96 图训练划分。将其中至少有一个有效实例的图像 ID 升序排列，用种子 42 随机抽 8 张，按 ID 排序成一个固定 batch。三次运行共用这些图像与标签。
- 从作者 YOLOE-v8-S-seg YAML 建模，分别用 42、43、44 初始化检测器，保留作者的偏置和结构初始化。80 个 COCO 类名经固定的 Apple MobileCLIP-B(LT) 编成原始文本向量。MobileCLIP 冻结，RepRTA 在训练前向中接收原始向量并学习，训练涉及的骨干、颈部、检测与分割分支一起更新。SAVPE 在文本提示模式下没有前向输入。
- 320 方形输入，batch 8、AdamW、学习率 0.001、weight decay 0.01，关闭增强、AMP、EMA、warmup 与学习率调度。每个种子恰好更新 200 次，采用上游分割损失和训练态 BN。记录每一步四项损失，并校验骨干、RepRTA 与掩码原型参数的初始、最终哈希和梯度。
- 在第 0 和第 200 步，用同样的 8 张图、相同输入几何及评估态 BN 做 COCOeval bbox 和 segm AP。验收条件预先设为每个种子同时达到同图框 AP ≥ 70、掩码 AP ≥ 60（百分制），报告三个种子的全部结果和通过数。指标用于检查在这个预算下记忆标注的能力，不能据此推断验证集精度或论文级预训练收敛。

## 实测结果

固定的 8 张图共 55 个标注、15 个出现类别。表中 AP 按百分制报告，终点统一取第 200 次更新后的模型。三个种子只改变随机初始化，每一步看到的整批图像和顺序均相同。[汇总、图像 ID 与校验值](../artifacts/scratch/summary.json)

| 检测器种子 | 零步框 AP | 零步掩码 AP | 终点框 AP | 终点掩码 AP | 达到双阈值 |
| --- | ---: | ---: | ---: | ---: | --- |
| 42 | 0.00 | 0.00 | 27.67 | 22.67 | 否 |
| 43 | 0.00 | 0.00 | 49.05 | 36.28 | 否 |
| 44 | 0.00 | 0.00 | 44.85 | 32.80 | 否 |
| 终点均值 ± 样本标准差 | | | 40.52 ± 11.33 | 30.58 ± 7.07 | 0/3 |

以种子 42 为例，训练分割损失从 27.5602 降到 0.0018，终点的大目标掩码 AP 为 45.35，小目标掩码 AP 为 0。三个种子的小目标掩码 AP 均低于 0.56。模型学到了部分框和掩码，但即便在同一组训练图上，200 次更新也未让任一种子达到预设的记忆标准。总损失和按目标尺度的评价反映了不同现象，这个对照本身还无法确定是输入分辨率、匹配过程还是其他因素限制了小目标。[种子 42 训练轨迹](../artifacts/scratch/seed42/trajectory.json) · [同图终点评价](../artifacts/scratch/seed42/final/metrics.json)

从代码路径检查，每个种子的初始整网哈希各不相同。第一步中骨干首层、RepRTA、分割原型网络都收到非零有限梯度，三处参数的终点哈希均已改变。SAVPE 未被文本输入调用，首步无梯度，三个种子都保留了该分支的初始参数。每次评价重新计算当前 RepRTA 的文本投影，原始文本向量在三次运行间固定。[训练脚本](../scripts/scratch_diagnostic.py) · [种子 43 轨迹](../artifacts/scratch/seed43/trajectory.json) · [种子 44 轨迹](../artifacts/scratch/seed44/trajectory.json)

## 复跑与 CPU 复核

按项目说明安装环境后，只需取得固定文本编码器和 COCO128-seg 归档。检测与实例分割模型直接从固定 YAML 建立。下面命令在新目录重新执行全部 600 次更新，记录逐步损失、数据清单、六组预测与指标。

```bash
.venv/bin/python scripts/fetch_assets.py train encoder
.venv/bin/python scripts/scratch_diagnostic.py --out runs/scratch-repeat
```

三个种子独立初始化并各自评价零步。每次都在相同 8 张图上得到空预测，逐字节核对过三份预测压缩包、运行清单和指标。归档以种子 42 的零步目录保存这份共同输出，每个种子仍有各自的初始化哈希、训练轨迹和终点预测。重新训练会为每个种子分别写出零步结果。[原始三次记录](https://github.com/H66e/YOLO-Lab/tree/v0.5.0-yoloe/projects/yoloe/artifacts/scratch) · [三次训练的汇总](../artifacts/scratch/summary.json)

下面在 CPU 上复核归档的共同零步与三个终点。分割标注来自训练归档的原始多边形，按原图坐标与预测匹配，按掩码面积计算尺度指标。

```bash
for run in artifacts/scratch/seed42/zero artifacts/scratch/seed{42,43,44}/final; do
  .venv/bin/python scripts/evaluate_coco.py --annotations artifacts/scratch/annotations.json \
    --run "$run" --verify "$run/metrics.json"
done
```
