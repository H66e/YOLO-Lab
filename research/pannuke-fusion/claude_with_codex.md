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

## 4. Stage C：FiLM 完整测试（📋 Codex 执行指令）

### 4.0 执行背景

**Codex 跳过了此阶段**：Stage B 完成后直接跳到 Stage D，导致注入点①（FiLM 在 neck 级）从未被测试。

**为何必须执行 Stage C**：
- Stage B 只测了注入点②（PromptChannelBias），结果 +0.19pp（无显著效果）
- 注入点①与②作用机制完全不同：FiLM 在 neck 级作用，影响所有下游分支；PromptChannelBias 只在 cv3→cv4 路径作用
- 原 5 阶段计划的逻辑：Stage D（neck 解冻）的前置条件是 Stage C 失败，而非 Stage B 失败

---

### 4.1 实验设计

**目标**：训练 4 个 arm，评估 FiLM 在 neck 级的效果。

| arm | fusion | bias hook | 参数量 | 目的 |
|----|--------|-----------|--------|------|
| `head` | Identity | 无 | 0 | baseline（与 Stage B 对比） |
| `film` | FilmOnlyFusion（P4 卷积 + FiLM） | 无 | ~40K | 纯 FiLM 价值 |
| `hyperace+film` | PromptFusion(hyperace, enable_film=True) | 无 | ~220K | HyperACE + FiLM |
| `hyperace+film+bias` | 同上 | PromptChannelBias | ~230K | 两注入点叠加 |

每组 seeds={17, 31} × banks={1, 2, 3}，共 8 个模型（4 arms × 2 seeds）。

---

### 4.2 代码修改清单

#### 修改 1：扩展 `experiment.py` 的 ARMS 列表

**文件**：`experiment.py:27`

**当前**：
```python
ARMS = ("head", "conv", "hyperace")
```

**改为**：
```python
ARMS = ("head", "conv", "hyperace", "film", "hyperace+film", "hyperace+film+bias")
```

---

#### 修改 2：更新 `model.py` 的 `adapter()` 函数

**文件**：`model.py:91-99`

**当前**：
```python
def adapter(arm, model, enable_film=False):
    if arm == "head":
        class Identity(nn.Module):
            def forward(self, x, prompts=None):
                return x
        return Identity().cuda()
    from promptfusion import PromptFusion
    channels = [layer[0].conv.in_channels for layer in model.model[-1].savpe.cv1]
    return PromptFusion(arm, channels, enable_film=enable_film).cuda().eval()
```

**改为**：
```python
def adapter(arm, model, enable_film=False):
    if arm == "head":
        class Identity(nn.Module):
            def forward(self, x, prompts=None):
                return x
        return Identity().cuda()
    
    from promptfusion import PromptFusion, FilmOnlyFusion
    channels = [layer[0].conv.in_channels for layer in model.model[-1].savpe.cv1]
    
    # Stage C: "film" arm uses FilmOnlyFusion (P4-only + FiLM)
    if arm == "film":
        return FilmOnlyFusion(channels).cuda().eval()
    
    # Stage C: determine enable_film from arm name
    base_arm = arm.replace("+film", "").replace("+bias", "")
    should_enable_film = "+film" in arm
    
    return PromptFusion(base_arm, channels, enable_film=should_enable_film).cuda().eval()
```

**说明**：
- `film` arm → 使用 `FilmOnlyFusion`（已在 `promptfusion.py:152-171` 实现）
- `hyperace+film` / `hyperace+film+bias` → `enable_film=True`
- 旧 arms（conv/hyperace）→ `enable_film=False`，兼容 Stage B

---

#### 修改 3：修改 `experiment.py` 的 `fit()` 函数判定 enable_film

**文件**：`experiment.py:111-116`

**当前**：
```python
def fit(arm, seed, cohort, learning_rate, evidence, runs, smoke=False, *, enable_film=False):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = open_model()
    head = model.model[-1]
    fusion = adapter(arm, model, enable_film=enable_film)
```

**改为**：
```python
def fit(arm, seed, cohort, learning_rate, evidence, runs, smoke=False, *, enable_film=False):
    # Stage C: determine enable_film from arm name (ignore passed-in param)
    enable_film = arm in ("film", "hyperace+film", "hyperace+film+bias")
    
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = open_model()
    head = model.model[-1]
    fusion = adapter(arm, model, enable_film=enable_film)
```

**说明**：`enable_film` 不再由外部传入，根据 arm 名称自动判定。

---

#### 修改 4：添加 PromptChannelBias 支持（仅 `hyperace+film+bias` arm）

**文件**：`experiment.py:126-131`（在 `optimizer` 定义处）

**当前**：
```python
optimizer = torch.optim.AdamW([p for group in (head, fusion) for p in group.parameters() if p.requires_grad],
                              lr=learning_rate, weight_decay=0.01)
loss_fn = v8SegmentationLoss(model)
head.training = True
```

**改为**：
```python
# Stage C: inject PromptChannelBias for hyperace+film+bias arm
if arm == "hyperace+film+bias":
    from promptfusion import PromptChannelBias
    bias = PromptChannelBias().cuda()
    optimizer = torch.optim.AdamW(
        [p for group in (head, fusion, bias) for p in group.parameters() if p.requires_grad],
        lr=learning_rate, weight_decay=0.01
    )
else:
    bias = None
    optimizer = torch.optim.AdamW(
        [p for group in (head, fusion) for p in group.parameters() if p.requires_grad],
        lr=learning_rate, weight_decay=0.01
    )

loss_fn = v8SegmentationLoss(model)
head.training = True
```

---

#### 修改 5：在训练循环中使用 condition_bias hook

**文件**：`experiment.py:146-147`（loss 计算前）

**当前**：
```python
optimizer.zero_grad(set_to_none=True)
loss, parts = loss_fn(head(levels, prompts), batch)
```

**改为**：
```python
optimizer.zero_grad(set_to_none=True)
# Hook PromptChannelBias on cv3 towers for hyperace+film+bias arm
if bias is not None:
    from promptfusion import condition_bias
    with condition_bias(head, bias, prompts):
        loss, parts = loss_fn(head(levels, prompts), batch)
else:
    loss, parts = loss_fn(head(levels, prompts), batch)
```

**说明**：`condition_bias()` 是上下文管理器（`promptfusion.py:174-188`），自动 hook cv3 towers。

---

#### 修改 6：保存 checkpoint 时包含 bias

**文件**：`experiment.py:162`

**当前**：
```python
torch.save(dict(head=head.state_dict(), fusion=fusion.state_dict()), path)
```

**改为**：
```python
state = dict(head=head.state_dict(), fusion=fusion.state_dict())
if bias is not None:
    state["bias"] = bias.state_dict()
torch.save(state, path)
```

---

#### 修改 7：test 阶段加载 bias（如果存在）

**文件**：`experiment.py:248-256`

**当前**：
```python
model = open_model()
fusion = adapter(arm, model)
saved = json.loads(cal.read_text())
if (saved["checkpoint_sha256"] != file_hash(runs / (name+".pt"))
        or saved["split_sha256"] != file_hash(EVIDENCE / "split.json")):
    raise ValueError("Inputs changed after calibration")
state = torch.load(runs / (name+".pt"), map_location="cuda", weights_only=True)
model.model[-1].load_state_dict(state["head"])
fusion.load_state_dict(state["fusion"])
threshold = saved["threshold"]
```

**改为**：
```python
model = open_model()
fusion = adapter(arm, model)
saved = json.loads(cal.read_text())
if (saved["checkpoint_sha256"] != file_hash(runs / (name+".pt"))
        or saved["split_sha256"] != file_hash(EVIDENCE / "split.json")):
    raise ValueError("Inputs changed after calibration")
state = torch.load(runs / (name+".pt"), map_location="cuda", weights_only=True)
model.model[-1].load_state_dict(state["head"])
fusion.load_state_dict(state["fusion"])

# Load bias if checkpoint contains it
if "bias" in state:
    from promptfusion import PromptChannelBias
    bias = PromptChannelBias().cuda()
    bias.load_state_dict(state["bias"])
else:
    bias = None

threshold = saved["threshold"]
```

---

### 4.3 训练命令

**工作目录**：`/home/hejin/yolo/research/pannuke-fusion/`

**激活环境**（如果需要）：
```bash
source /home/hejin/yolo/projects/yoloe/.venv/bin/activate
```

**训练 4 arms × 2 seeds = 8 模型**：
```bash
for arm in head film hyperace+film hyperace+film+bias; do
    for seed in 17 31; do
        python experiment.py fit --arm "$arm" --seed "$seed" --lower-lr
    done
done
```

**训练参数**（已硬编码在 `experiment.py` 中）：
- Learning rate: 0.0001（`--lower-lr` flag）
- Epochs: 40
- Batch size: 8 tiles（每 tile × 2 类型 = 16 prompts）
- Scheduler: OneCycleLR with 5-epoch warmup
- LR multipliers：head × 0.5，新模块 × 5.0
- Prompt dropout: 20%（训练时整批禁用调制的概率）
- Seeds: 17, 31
- Banks: 1, 2, 3

**输出位置**：
- 训练日志：`evidence/prompt-conditioning/stage-c/training/{arm}-{seed}.json`
- Checkpoints：`runs/lower-lr/{arm}-{seed}.pt`
- Validation predictions：`evidence/prompt-conditioning/stage-c/validation/{arm}-{seed}.jsonl.gz`

---

### 4.4 评估协议

**主指标**：within_tile_probability_margin AUROC（炎症 vs 上皮，同 tile 内配对）

**运行评估**（使用现有 `score.py`）：
```bash
python -c "
import json
from pathlib import Path
from score import within_tile_auroc, bootstrap_paired_contrast

evidence = Path('evidence/prompt-conditioning/stage-c')
arms = ['head', 'film', 'hyperace+film', 'hyperace+film+bias']
seeds = [17, 31]
banks = [1, 2, 3]

results = {
    'images': 128,
    'fold': 2,
    'reused_development_images': True,
    'source_sha256': 'be910c58a84daac7777f67712ccc4f72e23c9e4b06e74ac0cc6cc7dbd1f4e08d',
    'auc_order': ['within_tile_probability_margin', 'within_tile_logit_margin'],
    'seeds': seeds,
    'banks': banks,
    'estimates': {}
}

for arm in arms:
    auc_groups = []
    for seed in seeds:
        seed_groups = []
        for bank in banks:
            # 读取 validation/{arm}-{seed}.jsonl.gz，按 bank 过滤
            # 调用 within_tile_auroc() 计算 AUROC
            # seed_groups.append([prob_auroc, logit_auroc])
            pass  # 实际实现见 Stage B 的评估脚本
        auc_groups.append(seed_groups)
    
    # 计算平均（6 个 seed×bank 组合）
    results['estimates'][arm] = {
        'auc_groups': auc_groups,
        'auc': [mean_prob, mean_logit],
        'f1': [f1_inflammatory, f1_epithelial],
        'pq': [pq_inflammatory, pq_epithelial]
    }

# 对比
results['contrasts'] = {
    'film_minus_head': bootstrap_paired_contrast(...),
    'hyperace+film_minus_head': bootstrap_paired_contrast(...),
    'hyperace+film+bias_minus_hyperace+film': bootstrap_paired_contrast(...)
}

(evidence / 'results.json').write_text(json.dumps(results, indent=2))
"
```

---

### 4.5 成功标准与决策路径

**Stage C 通过条件**（满足任一）：
1. **film vs head**：probability_margin AUROC 提升 ≥3pp，CI95 下界 > 0
2. **hyperace+film vs head**：probability_margin AUROC 提升 ≥3pp，CI95 下界 > 0

**决策树**：
```
IF film 或 hyperace+film 达到 ≥3pp 提升
  ├─ THEN: Stage C 通过
  │   ├─ 若最优 arm AUROC < 0.60 → 触发 Stage D（neck 解冻）
  │   └─ 若最优 arm AUROC ≥ 0.60 → 跳过 Stage D，直接进 Stage E
  │
ELSE IF 所有 FiLM arms 提升 < 3pp
  ├─ 诊断路径 1：neck 冻结是根本瓶颈 → 执行 Stage D
  └─ 诊断路径 2：提示编码质量不足 → 重审 SAVPE（超出 5 阶段范围）
```

**参考 Stage B 结果**：
- Stage B head: probability_margin=0.617, logit_margin=0.724
- Stage B head+bias: probability_margin=0.619, logit_margin=0.725（+0.2pp，无显著效果）
- Stage C 目标：film 或 hyperace+film 应显著高于 0.619（至少 0.65+）

---

### 4.6 注意事项

1. **确保 FilmOnlyFusion 已实现**：`promptfusion.py:152-171` 已包含完整实现
2. **condition_bias 上下文管理器**：`promptfusion.py:174-188` 已实现
3. **推理时 FiLM 行为**：`fusion(features, None)` 禁用 FiLM，匹配训练时 20% dropout 行为
4. **checkpoint 兼容性**：bias 参数可选，兼容有/无 bias 的两种情况
5. **Stage D baseline 回归问题**：Stage D 的 head+bias (auc=0.570) 比 Stage B (auc=0.619) 低 5pp，但优先完成 Stage C，之后再调查回归原因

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
