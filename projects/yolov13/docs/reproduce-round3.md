# 完整 COCO 验证与 8 图诊断复跑

下列命令均从 `projects/yolov13/` 项目目录执行，使用该项目的独立环境。

先完成[环境准备](reproduce.md)及[阶段 3、4 数据准备](reproduce-stage34.md)。本轮协议见 [round3-plan.md](round3-plan.md)。训练和完整验证串行使用 GPU；结果属于 checkpoint 验证与训练诊断，没有完整 COCO 从零训练。

## 全部 5000 张验证图

```bash
python scripts/download.py https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip data/val2017-full.zip --size 815585330 --workers 16
python scripts/prepare_full_validation.py
python scripts/validate_full.py --backend both --refresh-cache
# 再执行一次：两个后端均应验证缓存后直接返回，不再次推理。
python scripts/validate_full.py --backend both
python scripts/audit_round3.py
python scripts/plot_round3.py
```

数据准备核对压缩包 SHA-256，再核对 5000 张图的 CRC，保存图像和标签 SHA-256。独立配置在 `data/round3-full/`，不会把先前子集改成完整数据集。完整标注沿用 `data/coco/annotations/instances_val2017.json`。压缩包预期 SHA-256 为 `4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05`。

`--refresh-cache` 仅在输入不同、缓存损坏或未完成时归档旧结果并重新评价。同条件完整缓存会命中；要强制重复推理，请先将对应结果目录移到本地归档位置。跨机器运行的环境指纹一般不同，需要明确刷新。完整预测通过原始 COCO 标注及 `COCOeval` 计算，不使用转换后 YOLO 标签代替正式 COCO 指标。

## 8 图记忆诊断

```bash
# 仓库已带原始结果；先归档，避免覆盖已发布证据。
mkdir -p runs/round3-published-evidence
mv artifacts/round3/overfit artifacts/round3/overfit-geometry artifacts/round3/overfit-bn artifacts/round3/overfit-assignment runs/round3-published-evidence/
# 若本地已有上次训练运行目录，先归档（仅在目录存在时执行）：
# mv runs/round3-overfit runs/round3-overfit-before-rerun
python scripts/overfit_diagnostic.py
python scripts/probe_overfit_preprocessing.py
python scripts/probe_overfit_bn.py
python scripts/probe_overfit_assignment.py
python scripts/plot_round3.py
```

重新运行前，还应归档已有 `runs/round3-overfit/`，因为诊断脚本通过固定路径读取本次 `scratch8/weights/last.pt`。仅需要重复事后检查时，先执行 `python scripts/download_checkpoints.py --stage round3` 下载本轮 Release 的最终权重；脚本按清单核对 SHA-256 并放回原路径，再只归档相应检查的结果目录。

首轮是预登记实验；几何、BN、分配快照是观察到失败后才追加的检查。最后权重固定，不挑 best epoch。8 张图同时用于训练和评价，所以所有 AP 都是同图记忆指标，不能放入泛化对比表。原始诊断未通过，事后检查也不能回写成成功。

## 缓存与测试

```bash
python -m pytest -q
```

缓存指纹包含实际权重、图像、标签、标注、类别映射、有效配置、源码、依赖版本、CUDA/GPU/驱动及数值开关。新评价开始前清理上游按文件大小判断的标签缓存和图像 `.npy` 缓存，确保实际读取的内容与指纹一致。完成标记最后写入；结果文件及解压后预测均验证哈希。

测试覆盖同名同大小但内容变化、输入条件变化、输出篡改、未完成和旧格式记录、显式刷新归档，以及采样种子和注意力实现不变量。缓存是避免误复用的工程机制，不替代从预测独立复算指标。
