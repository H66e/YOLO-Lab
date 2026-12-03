# Codex 任务交接文档：YOLOv13 × YOLOE PanNuke 核分割全阶段方案

**项目**：YOLOv13 × YOLOE PanNuke 核分割——提示条件化融合重构  
**分支**：`codex/pannuke-prompt-fusion`  
**工作目录**：`/home/hejin/yolo/research/pannuke-fusion/`  
**交接日期**：2026-12-03

---

## 0. 诊断：为什么必须重构

原架构类型分类 AUROC 只有 55.3%（随机水平 50%），根本原因是**提示盲（prompt-blind）**：

```
backbone(frozen) → neck(frozen) → Fusion(HyperACE) → YOLOE head
                                                   ├─ cv2  → box
                                                   ├─ cv3 → 512d 特征
                                                   ├─ cv4 = BNContrastiveHead(cv3(x), cls_pe)  ← 分类在这里
                                                   └─ proto → mask
cls_pe 由 SAVPE(neck特征, 视觉提示) 生成 —— 用的是原始 neck 特征，不是 Fusion 输出
```

三个致命问题：

1. **提示盲**：SAVPE 编码提示、cv4 做对比打分时，提示从未流经 Fusion。Fusion 无论学到什么都无法"针对这个提示"改变特征。
2. **梯度断裂**：head 可训练分支（cv2/cv3/cv4/cv5/proto）80K vs 2.97M 参数，信噪比失衡。
3. **评估错位**：几何覆盖率 88.7% 说明检测够用，瓶颈在类型区分，但没有任何模块直接作用于类型区分路径。

**重构目标**：让融合模块成为提示条件化（prompt-conditioned）的特征调制器，直接插在"提示 → 类型分数"的因果链上。

---

## 1. 新架构：PromptFusion（两个注入点）

```
neck 特征 P3,P4,P5 (frozen)
   │
   ├──────────────────────────────┐
   ▼                              │
 reduce: 1×1 → 32ch/层            │  SAVPE(neck特征, 视觉提示)
 HyperACE: 多尺度上下文 C (32ch)  │      │
   ▼                              ▼
 FiLM: p ──MLP──► γ(p), β(p)      prompt embedding p (B,Q,512)
   C' = γ(p) ⊙ C + β(p)   ◄──── 注入点①（neck 级，宏观调制）
   ▼
 expand: 1×1 → 各层通道
 gated residual: x'ᵢ = xᵢ + gᵢ · upsample(expand(C'))   (零初始化门控)
   │
   ▼
 YOLOE head (cv2/cv3/cv4/cv5/proto 可训练)
   cv3 输出 512d 特征 f_i
   ▼
 PromptChannelBias: f_i' = f_i + λ·MLP(p)   ◄ 注入点②（特征级，直接作用于类型路径）
   ▼
 cv4 = BNContrastiveHead(f_i', cls_pe)   ← 类型分数
```

**注入点① FiLM**（`promptfusion.py: FiLM`）：
- `C' = γ(p) ⊙ C + β(p)`，γ,β 均由 2 层 MLP(512→128→32) 生成
- 零初始化：gamma 末层 weight=0, bias=1；beta 末层全零 → 起点为恒等
- 多提示时对 Q 维均值池化

**注入点② PromptChannelBias**（`promptfusion.py: PromptChannelBias`）：
- `f' = f + λ·MLP(p)`，MLP(512→256→512)，λ=Parameter(zeros(1))
- 零初始化投影层 → 起点为恒等
- 轻量（<10K 参数），直接作用于 cv3→cv4 路径

**零初始化纪律**：所有新分支严格零初始化，`fit()` 中 `assert error == 0` 冒烟检查强制验证。

---

## 2. Stage A：代码重构（✅ 已完成）

### 2.1 已完成内容

| 文件 | 操作 | 要点 |
|------|------|------|
| `promptfusion.py` | 新建 | FiLM / PromptChannelBias / PromptFusion 完整实现 |
| `model.py` | 修改 | `adapter()` 改用 PromptFusion；Identity 修复（不再用 nn.Identity()，改为带 `prompts=None` 签名的子类） |
| `experiment.py` | 修改 | 三处 `fusion()` 调用全部传入 prompts（smoke/训练/推理） |

### 2.2 关键代码变更

**训练循环（L139）**——特征必须在 fusion 之前展开，使 FiLM batch 维对齐：
```python
# 每个 key 对应 2 种细胞类型，故 B×2
features_doubled = [x.repeat_interleave(2, dim=0) for x in cohort.features_for(keys)]
levels = fusion(features_doubled, prompts)   # prompts: (B×2, 1, 512)
```

**推理（L173）**——推理不用 FiLM，head 本身已有完整 prompts 矩阵：
```python
levels = fusion(cohort.features_for(keys), None)
decoded, (_, _, proto) = head(levels, cohort.prompts[None].expand(len(keys), -1, -1))
```

### 2.3 验证

```bash
cd /home/hejin/yolo/research/pannuke-fusion
.venv/bin/python experiment.py smoke
# 预期：assert error == 0 通过，2 epoch 无 NaN，evidence/smoke.json 写入
```

---

## 3. Stage B：注入点②最小版（待实施，~2 天）

**目标**：只加 PromptChannelBias（注入点②），不加 FiLM，40 epoch 训练，验证提示直接作用于类型特征是否有效。

### 3.1 训练协议修改（`experiment.py`）

**40 epochs + cosine warmup**

在 `fit()` 顶部添加常量：
```python
EPOCHS = 40
WARMUP_EPOCHS = 5
```

将 `for epoch in range(1, (2 if smoke else 10) + 1)` 改为：
```python
for epoch in range(1, (2 if smoke else EPOCHS) + 1):
```

在 optimizer 定义之后添加 scheduler：
```python
steps_per_epoch = max(1, len(ids) // 8)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=[learning_rate * 0.5, learning_rate * 5.0],
    steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS,
    pct_start=WARMUP_EPOCHS / EPOCHS,
    anneal_strategy="cos",
)
```

在每个 `optimizer.step()` 后添加 `scheduler.step()`。

**分学习率**

将 optimizer 定义改为：
```python
head_params = [p for p in head.parameters() if p.requires_grad]
new_params  = [p for p in fusion.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW([
    {"params": head_params, "lr": learning_rate * 0.5},   # head: 保守
    {"params": new_params,  "lr": learning_rate * 5.0},   # 新模块: 激进
], weight_decay=0.01)
```

**20% 提示丢弃（prompt dropout）**

训练循环中，以 20% 概率关闭 FiLM 调制（Stage C 才有 FiLM，这里是关闭 bias）：
```python
p_for_fusion = prompts if (rng.random() > 0.2) else None
levels = fusion(features_doubled, p_for_fusion)
```

### 3.2 PromptChannelBias hook 注入（`model.py` 或 `experiment.py`）

在 `fit()` 的 `adapter()` 调用之后，为 head 的 cv3 注册 forward hook：

```python
from promptfusion import PromptChannelBias

prompt_bias = PromptChannelBias(embed=512).cuda()
_hook_prompts = [None]  # mutable container，训练循环内设置

def _cv3_hook(module, input, output):
    p = _hook_prompts[0]
    return prompt_bias(output, p) if p is not None else output

hook_handle = head.cv3.register_forward_hook(_cv3_hook)
```

训练循环中：
```python
_hook_prompts[0] = prompts  # 设置当前 batch 的 prompts
levels = fusion(features_doubled, None)   # Stage B: FiLM 关闭
# head(levels, prompts) 内部 cv3 会触发 hook
_hook_prompts[0] = None
```

推理时类似，用 `cohort.prompts[None].expand(len(keys), -1, -1)`。

`prompt_bias` 的参数需加入 optimizer（放入 new_params 组）：
```python
new_params = list(fusion.parameters()) + list(prompt_bias.parameters())
```

训练结束时 checkpoint 一并保存：
```python
torch.save(dict(head=head.state_dict(),
               fusion=fusion.state_dict(),
               prompt_bias=prompt_bias.state_dict()), path)
```

### 3.3 Stage B 实验组

| 组 | fusion | bias hook | 目的 |
|----|--------|-----------|------|
| `head` | Identity | 无 | baseline，原生 YOLOE 上限 |
| `head+bias` | Identity | PromptChannelBias | 验证注入点②单独效果 |
| `hyperace+bias` | HyperACE（FiLM 关闭） | PromptChannelBias | 验证 neck 增强+②叠加 |

每组 seed={17, 31}，共 6 次训练。

**通过标准**：`head+bias` vs `head` within-tile AUROC 提升 ≥ 1 个百分点且 95% CI 不含 0 → 进入 Stage C。若 < 1 点 → 瓶颈在 cv3 特征本身，提前触发 Stage D。

### 3.4 新增 within-tile AUROC 指标（`score.py`）

这是 Stage B/C/D/E 的**主要验证指标**。在 `score.py` 添加：

```python
from sklearn.metrics import roc_auc_score

def within_tile_type_auroc(predictions_gz, fold_ids, cohort_rows):
    """
    候选级类型 AUROC：
    1. 读取 predictions_gz 中每个 tile 的检测结果
    2. 与 GT 做 IoU50 配对（只保留匹配的候选）
    3. 炎症候选 label=0，上皮候选 label=1
    4. 用对应的类型置信度作为 score
    5. 全 tile 汇总后计算 AUROC
    返回 dict: {auroc, n_matched, n_gt_inflammatory, n_gt_epithelial}
    """
    labels, scores = [], []
    for tile_id in fold_ids:
        # ... 读取该 tile 的 gt 和 predictions
        # ... IoU50 配对
        # ... 收集 label 和 score
    return {"auroc": roc_auc_score(labels, scores), "n_matched": len(labels)}
```

---

## 4. Stage C：注入点①完整版（Stage B 通过后，~2-3 天）

**目标**：加入 FiLM（注入点①），与 Stage B 对比，验证 neck 级提示调制的增量价值。

### 4.1 四组完整对比

| 组 | fusion | bias hook | 参数量 | 目的 |
|----|--------|-----------|--------|------|
| `head` | Identity | 无 | 0 | baseline |
| `film` | FiLM only（无 HyperACE，reduce 直连 conv） | 无 | ~40K | 提示条件化本身的价值 |
| `hyperace+film` | HyperACE + FiLM（`enable_film=True`） | 无 | ~80K+40K | v13 上下文 + 提示调制 |
| `hyperace+film+bias` | HyperACE + FiLM | PromptChannelBias | ~80K+40K+10K | ①+② 完整版 |

每组 seed={17, 31}，共 8 次训练。

### 4.2 `adapter()` 修改

在 `model.py` 的 `adapter()` 中增加 `film` arm：

```python
def adapter(arm, model, enable_film=True):
    if arm == "head":
        class Identity(nn.Module):
            def forward(self, x, prompts=None):
                return x
        return Identity().cuda()
    if arm == "film":
        # FiLM only，不用 HyperACE
        from promptfusion import FilmOnlyFusion
        channels = [layer[0].conv.in_channels for layer in model.model[-1].savpe.cv1]
        return FilmOnlyFusion(channels, enable_film=enable_film).cuda().eval()
    # hyperace / hyperace+film
    from promptfusion import PromptFusion
    channels = [layer[0].conv.in_channels for layer in model.model[-1].savpe.cv1]
    return PromptFusion(arm.replace("+film", ""), channels, enable_film=enable_film).cuda().eval()
```

在 `promptfusion.py` 中添加 `FilmOnlyFusion`（用简单 conv 替代 HyperACE，参数量约等于 FiLM）：

```python
class FilmOnlyFusion(nn.Module):
    """FiLM-only fusion，用 3×3 conv 替代 HyperACE，参数量匹配。"""
    def __init__(self, channels, width=32, prompt_dim=512, enable_film=True):
        super().__init__()
        self.reduce = nn.ModuleList(nn.Conv2d(c, width, 1) for c in channels)
        self.expand = nn.ModuleList(nn.Conv2d(width, c, 1) for c in channels)
        self.gates  = nn.Parameter(torch.zeros(len(channels)))
        self.context = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 1)
        )
        self.film = FiLM(embed=prompt_dim, width=width) if enable_film else None
        # zero-init expand and gates
        for proj in self.expand:
            nn.init.zeros_(proj.weight); nn.init.zeros_(proj.bias)

    def forward(self, features, prompts=None):
        # 取 P4 作为代表尺度（中间层）做 context
        mid = self.reduce[1](features[1])
        ctx = self.context(mid)
        if self.film is not None and prompts is not None:
            ctx = self.film(ctx, prompts)
        return [
            x + gate * proj(F.interpolate(ctx, size=x.shape[-2:], mode="nearest"))
            for x, gate, proj in zip(features, self.gates, self.expand)
        ]
```

### 4.3 判定标准

- `film` vs `head`：AUROC 提升 ≥ 3 点且 95% CI 不含 0 → FiLM 有效，继续
- `hyperace+film` vs `film`：AUROC 提升 ≥ 1 点 → HyperACE 在提示调制下有真实增量
- `hyperace+film+bias` vs `hyperace+film`：提升 ≥ 1 点 → ② 在 ① 基础上仍有价值

---

## 5. Stage D：解冻 neck（视 B/C 结果）

**触发条件**：Stage B 中 `head+bias` AUROC 提升 < 1 点（瓶颈在冻结的 neck，cv3 特征本身质量不够），或 Stage C 所有组 AUROC 均 < 60%。

**策略**：分层解冻，不动 backbone。

```python
# 只解冻 neck 的最后一层（closest to head）和 SAVPE
neck = model.model[-2]  # 确认 neck 的层索引
last_neck_layer = list(neck.children())[-1]
last_neck_layer.requires_grad_(True)
model.model[-1].savpe.requires_grad_(True)

# 解冻层用极小 lr
unfrozen_params = (list(last_neck_layer.parameters()) +
                   list(model.model[-1].savpe.parameters()))
optimizer = torch.optim.AdamW([
    {"params": head_params,     "lr": 5e-6},   # head: 防止灾难遗忘
    {"params": new_params,      "lr": 5e-5},   # 新模块
    {"params": unfrozen_params, "lr": 5e-6},   # 解冻层：与 head 同级
], weight_decay=0.01)
```

**注意事项**：
- backbone 保持全程冻结（PanNuke 8K 图 vs COCO 预训练，完全解冻必过拟合）
- 解冻后需重新跑冒烟测试（`assert error == 0` 在解冻前测，不要在解冻后测）
- 早停指标改为 within-tile AUROC（不是 val loss）

---

## 6. Stage E：论文数据（Stages B/C/D 均通过后）

**目标**：fold-3 全量测试，输出论文级指标表。

### 6.1 执行前检查

```python
# 在 main() 中已有的 guard：
if args.stage == "test":
    for root in (EVIDENCE, EVIDENCE / "lower-lr"):
        for a, s in tasks:
            if not (root / "calibration" / (tag(a,s)+".json")).is_file():
                raise ValueError("Calibrate both learning rates and every comparator before opening fold 3")
```

这个 guard 已经存在，只需确认所有 arm 都完成了 calibration。

### 6.2 指标表格式

论文需报告（每组 arm × seed 均值 ± 95% CI）：

| 指标 | 计算 | 位置 |
|------|------|------|
| Within-tile Type AUROC | 候选级，IoU50 配对后 | `score.py: within_tile_type_auroc()` |
| PQ（Panoptic Quality） | 整体 | `score.py` 现有 |
| F1（Detection） | 整体 | `score.py` 现有 |
| PQ_inflammatory | 炎症子类 | 需分类计算 |
| PQ_epithelial | 上皮子类 | 需分类计算 |

### 6.3 校准说明

根据之前实验，校准（calibration）无法改善类型分类（AUROC 不变）。Stage E 直接使用原始分数，删除 calibration 分支对最终指标的影响分析。

---

## 7. 训练协议汇总

| 参数 | 值 | 说明 |
|------|-----|------|
| Epochs | 40（smoke: 2） | 原 10 epoch head 无法收敛 |
| Warmup | 前 5 epoch 线性 | 防止新模块初期震荡 |
| LR schedule | cosine annealing | OneCycleLR |
| head LR | base × 0.5 | 保守，防漂移 |
| 新模块 LR | base × 5.0 | 激进，快速建立信号 |
| Prompt dropout | 20% | 防止 head 依赖调制分支 |
| Batch size | 8 tiles | 每 tile × 2 类型 = 16 实例 |
| Weight decay | 0.01 | AdamW 默认 |
| Seeds | {17, 31} | 配对对比 |

---

## 8. 风险与对策

| 风险 | 对策 |
|------|------|
| FiLM 多提示时 mean pooling 丢失单类信号 | 训练时按类别单提示传入（train_batch 已实现），推理用 Q=12 矩阵 |
| 单参考提示方差大（炎症 36% vs 上皮 74% own-prompt win rate） | 推理固定 3-shot；后续可扩充每 bank 参考框数量 |
| 解冻后灾难遗忘 | 分层解冻 + lr 差 10×-100× + 早停于 within-tile AUROC |
| 40 epoch 时间 | 特征预缓存已存在，head-only 训练粗估单卡 30 分钟内 |
| PromptChannelBias hook 与多 GPU 不兼容 | 单卡训练（PanNuke 数据量不需要多卡） |

---

## 9. 文件索引

| 文件 | 状态 | 内容 |
|------|------|------|
| `promptfusion.py` | ✅ 已写入 | FiLM / PromptChannelBias / PromptFusion 完整实现 |
| `model.py` | ✅ 已修改 | adapter() 改用 PromptFusion；Identity 修复 |
| `experiment.py` | ✅ 已修改 | 三处 fusion() 调用修复；训练协议待扩展 |
| `prepare.py` | 未改 | DATA / EVIDENCE / ROOT 路径常量 |
| `score.py` | 待修改 | 需添加 within_tile_type_auroc() |
| `REFACTOR_PLAN.md` | ✅ 存档 | 完整架构方案原始版本 |

---

## 10. 执行顺序

```
1. python experiment.py smoke              # Stage A 验证
2. 实施 Stage B（3.1-3.4 节）
3. python experiment.py fit --arm head     # baseline 40 epoch
4. python experiment.py fit --arm head+bias
5. python experiment.py fit --arm hyperace+bias
6. 评估 within-tile AUROC → 决策 Stage C or Stage D
7. （若通过）实施 Stage C（4.1-4.3 节），重跑 4 个 arm
8. （若需要）实施 Stage D（5 节），解冻 neck
9. 所有 arm 完成 calibration 后 → Stage E：fold-3 测试
10. 整理论文指标表
```
