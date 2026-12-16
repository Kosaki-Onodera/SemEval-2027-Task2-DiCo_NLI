# DiCo-NLI 阶段实验汇总与待决策问题

整理日期：2026-11-18  
范围：English track，Track 1/2/3 合并设置，最终目标为隐藏 Test 上的单模型提交。

## 1. 一句话结论

目前有两个有效的 DeBERTa-v3-large 单模型候选：

- `DiCoNLI-DeBERTaV3L-BC`：CE-only，Weighted F1 优先；
- `DiCoNLI-DeBERTaV3L-JPC-BC`：CE + reversal pair consistency，方向一致性优先。

两者互不支配。CE-only 的 Weighted F1 更高；JPC-BC 的 SoftCons 和 HardCons 更高。后续 SCL、辅助 gate、硬二阶段路由、`NEGATIVE_OTHER` 过采样和外部 NLI 权重初始化均未稳定超过这两个候选。

当前真正的问题不是缺少更多 loss，而是：

1. `NEGATIVE_OTHER` 是异质兜底类，单样本 precision/F1 仍偏低；
2. Dev 只有 660 条实例、277 个可逆 source pair，很多实验差异只对应 1-4 个 pair；
3. 多次在同一个 Dev 上选择 checkpoint、bias 和 loss 权重，存在明显的开发集过拟合风险；
4. 用户已排除推理期模型集成，因此 E32 的高 F1 结果不能作为最终方案；
5. 需要决定是否投入“单模型权重合并”或“多教师蒸馏到单学生模型”这一类新实验。

## 2. 数据、标签和评估

| Split | 实例数 | 可逆 source pairs | NEGATIVE_OTHER |
|---|---:|---:|---:|
| Train | 3,042 | 1,282 | 478 |
| Dev | 660 | 277 | 106 |

标签分布：

| Split | BACKWARD | EQUIVALENCE | FORWARD | NEGATIVE_OTHER |
|---|---:|---:|---:|---:|
| Train | 881 | 802 | 881 | 478 |
| Dev | 190 | 174 | 190 | 106 |

方向反转规则：

```text
Rev(FORWARD_ENTAILMENT) = BACKWARD_ENTAILMENT
Rev(BACKWARD_ENTAILMENT) = FORWARD_ENTAILMENT
Rev(EQUIVALENCE) = EQUIVALENCE
```

`NEGATIVE_OTHER` 不进入 SoftCons/HardCons。Weighted F1 在 660 个实例上计算，SoftCons/HardCons 在 277 个可逆 source pair 上计算。

因此：

```text
SoftCons / HardCons 变化 1 个 pair ≈ 0.003610
```

0.001-0.004 的差异通常只对应 1 个 pair，不能直接解释为稳定的方法收益。

## 3. 当前有效单模型

### 3.1 F1 优先候选

```text
Model: microsoft/deberta-v3-large
Training: full-parameter CE-only
Seed: 42
Epoch: 4
NEGATIVE_OTHER bias: -1.2，已写入 classifier.bias
```

| Metric | Value |
|---|---:|
| Weighted F1 | **0.846721** |
| SoftCons | 0.891697 |
| HardCons | 0.855596 |
| Accuracy | 0.846970 |

`NEGATIVE_OTHER` 错误情况：

```text
真实数量：106
正确识别：77
漏判为方向标签：29
错误的 NEGATIVE 预测：53
NEGATIVE precision：0.592308
NEGATIVE recall：0.726415
NEGATIVE F1：0.652542
NEGATIVE predicted：130
```

### 3.2 一致性优先候选

```text
Model: microsoft/deberta-v3-large
Training: full-parameter joint CE + reversal pair consistency
Pair consistency weight: 0.05
NEGATIVE mass penalty: 0
Seed: 42
Epoch: 5
NEGATIVE_OTHER bias: +0.3，已写入 classifier.bias
```

| Metric | Value |
|---|---:|
| Weighted F1 | 0.845535 |
| SoftCons | **0.902527** |
| HardCons | **0.859206** |

相对 CE-only：

```text
Weighted F1: -0.001186
SoftCons:    +0.010830，约 3 个 pair
HardCons:    +0.003610，约 1 个 pair
```

因此 JPC-BC 的一致性优势真实存在，但幅度较小，尚缺少多 seed 显著性检验。

### 3.3 Pair-loss 严格归因：JPC 未校准结果

为排除 checkpoint 轮次、NEGATIVE bias 和数据加载顺序的影响，额外补做了：

```text
CE:  epoch 5, bias 0, pair weight 0
JPC: epoch 5, bias 0, pair weight 0.05
```

两组均使用完全相同的 reversal-pair grouped dataloader，R-Drop 和 SCL
均为 0。JPC 原始导出中已写入 `NEGATIVE_OTHER bias=+0.3`，评测前将该
bias 减回 0。

| Metric | CE epoch5 bias0 | JPC epoch5 bias0 | JPC - CE |
|---|---:|---:|---:|
| Weighted F1 | **0.850925** | 0.843568 | **-0.007358** |
| SoftCons | 0.859206 | **0.902527** | **+0.043321** |
| HardCons | 0.837545 | **0.859206** | **+0.021661** |
| NEGATIVE F1 | **0.687500** | 0.654378 | -0.033122 |
| NEGATIVE precision | **0.652542** | 0.639640 | -0.012903 |
| NEGATIVE recall | **0.726415** | 0.669811 | -0.056604 |
| NEGATIVE predicted | 118 | 111 | -7 |

在 277 个可逆 pair 上，pair loss 约增加 12 个 SoftCons pair 和
6 个 HardCons pair，同时降低约 0.00736 Weighted F1。该结果是目前最
直接的 pair-loss 因果归因证据。

### 3.4 Pair-loss 权重敏感性

固定 `seed=42`、`epoch=5`、`bias=0`、相同 reversal-pair dataloader，
只改变 `lambda_pair`：

| lambda | Weighted F1 | SoftCons | HardCons | NEG F1 | N precision | N recall | N predicted |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | **0.850925** | 0.859206 | 0.837545 | **0.687500** | 0.652542 | **0.726415** | 118 |
| 0.02 | 0.848480 | 0.891697 | 0.855596 | 0.676056 | **0.672897** | 0.679245 | 107 |
| 0.05 | 0.843568 | **0.902527** | **0.859206** | 0.654378 | 0.639640 | 0.669811 | 111 |
| 0.10 | 0.844617 | 0.891697 | 0.851986 | 0.669683 | 0.643478 | 0.698113 | 115 |

结论：

- `0.02` 是新的平衡候选：相较 `0`，F1 只降低约 0.00245，但
  SoftCons/HardCons 分别提高约 0.03249/0.01805；
- `0.05` 是 SoftCons/HardCons 的峰值点，但 F1 和 NEGATIVE F1 更低；
- `0.10` 被 `0.02` 在三项官方指标上全面支配；
- 曲线在 `0.05 -> 0.10` 非单调，且 `0.02` 与 `0.05` 的一致性差
  只有 3/1 个 pair，因此单 seed 下不能断言 `0.05` 是稳定最优；
- 下一步应补 `lambda=0.02, seed=43`，而不是继续细扫权重。

与当前正式 CE-only 候选相比，`lambda=0.02` 在 SoftCons/HardCons
完全相同时，将 Weighted F1 从 0.846721 提高到 0.848480，是当前
新的单 seed 平衡候选。不过三 seed 复验后，结论必须收缩：

| Seed | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|
| 42 | **0.848480** | **0.891697** | **0.855596** |
| 43 | 0.829447 | 0.862816 | 0.823105 |
| 44 | 0.846785 | 0.880866 | 0.855596 |

三 seed 均值和样本标准差：

| Metric | Mean | Sample SD |
|---|---:|---:|
| Weighted F1 | 0.841571 | 0.010533 |
| SoftCons | 0.878460 | 0.014590 |
| HardCons | 0.844765 | 0.018759 |

因此 seed42 的 `0.848480` 属于偏乐观结果。seed 波动已经大于部分
pair-weight 点之间的差异，不能把 seed42 单点提升解释为稳定最优。
下一步应优先尝试三个 `lambda=0.02` checkpoint 的 Model Soup，或补齐
相同 seed 下的 CE 对照，而不是继续调权重。

#### 严格成对三 seed 归因结果

补齐 pair-grouped CE seed 42/43/44 后，`JPC(0.02) - CE(0)` 的成对差值为：

| Seed | Delta F1 | Delta SoftCons | Delta HardCons | Delta NEG F1 |
|---:|---:|---:|---:|---:|
| 42 | -0.002446 | +0.032491 | +0.018051 | -0.011444 |
| 43 | -0.010357 | **-0.028881** | **-0.021661** | -0.043180 |
| 44 | -0.005366 | +0.018051 | +0.021661 | -0.048983 |

三 seed 平均：

```text
Weighted F1: -0.006056
SoftCons:    +0.007220
HardCons:    +0.006017
NEG F1:      -0.034536
```

因此 pair loss 在三个 seed 上都降低 F1；一致性只在两个 seed 上提高，
seed43 上甚至同步下降。当前证据不支持“lambda=0.02 是稳定最优”的结论。
Pair-loss 与训练随机性存在显著交互，论文应将其报告为不稳定性/负结果，
并停止基于 seed42 继续细分权重。

#### 完整 3-seed × 4-weight 消融

| lambda | F1 mean | Soft mean | Hard mean | NEG F1 mean |
|---:|---:|---:|---:|---:|
| 0.00 | **0.847627** | 0.871239 | 0.838748 | **0.690362** |
| 0.02 | 0.841571 | 0.878460 | **0.844765** | 0.655826 |
| 0.05 | 0.839945 | **0.883273** | 0.841155 | 0.671713 |
| 0.10 | 0.835139 | 0.879663 | 0.835138 | 0.663217 |

平均成对差值：

```text
lambda=0.02: Delta F1 -0.006056, Delta Soft +0.007220, Delta Hard +0.006017
lambda=0.05: Delta F1 -0.007682, Delta Soft +0.012034, Delta Hard +0.002407
lambda=0.10: Delta F1 -0.012488, Delta Soft +0.008424, Delta Hard -0.003610
```

最终结论：

- 稳定 F1/NEG F1：`lambda=0`；
- 三 seed 平均最平衡：`lambda=0.02`；
- SoftCons 最高：`lambda=0.05`；
- `lambda=0.10` 过强，不建议作为主候选；
- 各 seed 上 pair-loss 差值方向不一致，论文必须报告该随机性，
  不再继续扫描邻近权重。

## 4. 关键实验结果

| 实验 | 方法 | Weighted F1 | SoftCons | HardCons | 判断 |
|---|---|---:|---:|---:|---|
| E14 | ModernBERT-large，CE，bias -0.6 | 0.8417 | 0.8700 | 0.8448 | 已被 v3-large 全面超过 |
| E23 | DeBERTa-v3-large CE-only，bias -1.2 | **0.846721** | 0.891697 | 0.855596 | F1 优先主候选 |
| E26 | DeBERTa-v3-large joint CE + pair consistency | 0.845535 | **0.902527** | **0.859206** | 一致性优先主候选 |
| E37 | CE vs JPC 严格归因，均为 epoch5/bias0 | 0.850925 vs 0.843568 | 0.859206 vs **0.902527** | 0.837545 vs **0.859206** | Pair loss 提升一致性但降低 F1 |
| E38 | Pair weight 0/0.02/0.05/0.10 | **0.850925** / 0.848480 / 0.843568 / 0.844617 | 0.859206 / 0.891697 / **0.902527** / 0.891697 | 0.837545 / 0.855596 / **0.859206** / 0.851986 | `0.02` 为当前平衡候选 |
| E29 | Pair-aware SCL | 0.846297 | 0.895307 | **0.862816** | 只有 1-2 个样本量级变化，不足以证明有效 |
| E30 | Gate + relation 两阶段 | 0.839220 | 0.895307 | 0.841155 | N 类 F1 升至 0.6937，但级联误判导致整体下降 |
| E32 | CE + JPC 概率集成 | **0.856711** | 0.873646 | 0.851986 | F1 最高，但不是单模型；用户已排除 |
| E33 | Auxiliary gate + margin pair | 0.842277 | 0.895307 | **0.859206** | 未提高 F1，已拒绝 |
| E35 | NEGATIVE_OTHER 目标占比 20% 过采样 | 0.836785 | 0.884477 | 0.837545 | 三项全部下降，已拒绝 |

其他已排除路线：

- `DeBERTa-v2-xxlarge + LoRA`：最佳只有约 0.70 F1，参数规模没有转化为任务适配性；
- `R-Drop`：F1 和两项目一致性均明显下降；
- `m1.2 warm-start + pair consistency`：续训损伤已经学到的分类边界；
- `m1.2 warm-start + pair-only`：F1 0.833267，未超过原 checkpoint；
- `SCL-only -> frozen encoder`：F1 0.798316；
- `CE + pair + ordinary SCL`：F1 0.818871；
- 普通多 seed 集成：没有超过 seed 42 单模型；
- 外部 NLI 权重初始化，2e-5：F1 0.843190、HardCons 0.833935，仍低于 CE-only；
- 外部 NLI 权重初始化，低学习率：F1 0.802932，明显欠拟合。

## 5. E32 集成结果如何理解

CE-only 与 JPC-BC 的 0.5/0.5 概率集成结果：

| System | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| CE-only | 0.846721 | **0.891697** | **0.855596** |
| CE + JPC ensemble | **0.856711** | 0.873646 | 0.851986 |

样本级变化：

```text
改变预测：25 条
错误 -> 正确：13 条
正确 -> 错误：7 条
其余 5 条改变后仍错误
正确数净增：6 条
```

5000 次 row-level paired bootstrap：

```text
F1 difference mean = +0.009990
95% interval = [-0.002932, +0.023328]
P(difference > 0) = 0.9344
```

结论：

- 两个模型的错误确实不完全重合，说明存在可蒸馏的互补信息；
- 但 660 条 Dev 下置信区间仍跨过 0；
- 集成提高 F1，同时降低 SoftCons；
- 用户已排除推理期集成，因此该结果只能用于证明“两个 teacher 有互补性”，不能用于最终提交。

## 6. 无效捷径与报告限制

曾利用 `pair_id` 组大小推断 `NEGATIVE_OTHER`，在 Dev 上得到：

```text
Weighted F1 = 0.933125
SoftCons = 1.000000
HardCons = 0.920578
```

该结果无效，原因是它依赖数据构造结构，而不是根据 `text1/text2` 的语义进行判断。隐藏 Test 也不保证提供同样结构。

不得用于正式提交，也不得在论文中把它作为模型能力结果。论文可以将其作为负面方法学记录。

## 7. 文献给出的方向

1. LREC 2026 的 PhrasIS/DiCo 方向相关工作发现：DeBERTa-v3 encoder 是现有强基线，主要错误集中在介词、近义/上下位关系和世界知识，而不是单纯类别不平衡。
2. EMNLP Findings 2022 的 *Language Models Are Poor Learners of Directional Inference* 指出：常规 NLI 高分不能证明模型真的学会方向性，数据伪相关会显著抬高结果。
3. PairSCL/MultiSCL 证明 pair-level contrastive 可以提升 NLI，但需要 pair-level joint representation、训练期增强和足够大的有效 batch。当前小型队列 SCL 与该设置差距较大。
4. ACL Findings 2024 的 NLI 鲁棒蒸馏将多个 teacher 的软预测蒸馏到一个 student；推理时仍只有一个模型。该方向与 CE-only/JPC-BC 的互补错误最匹配。
5. NLI 标注歧义研究说明 `NEGATIVE_OTHER` 内部可能包含多种判断边界，但当前数据每个实例只有一个标签，不能直接套用需要多标注的 Bayesian label distribution 方法。
6. ICML 2022 的 Model Soups 表明，同一预训练模型微调得到的多个 checkpoint 可在权重空间平均，形成一个普通单模型，不增加推理成本。

## 8. 推荐下一轮优先级

### 方案 A：CE-only 与 JPC-BC 做 Model Soup

这是当前成本最低、最符合“单模型”约束的实验：

```text
theta(alpha) = alpha * theta_JPC + (1 - alpha) * theta_CE
alpha = 0, 0.25, 0.5, 0.75, 1
```

每个 alpha 都得到一个普通模型。合并后重新扫描一次 `NEGATIVE_OTHER` bias，比较三项指标的 Pareto 前沿。

优点：

- 不需要重新训练；
- 推理时只加载一个模型；
- 两个 checkpoint 来自同一预训练底座和同一模型结构；
- 有可能将 F1 和方向一致性之间的折中推到更优位置。

风险：

- 两个 best_model 已经写入不同的 classifier bias，合并前必须恢复未校准的 bias，或在合并后重新校准；
- model soup 是合理实验，不保证一定超过现有两个单模型；
- Dev 很小，alpha 和 bias 不宜做过细网格。

### 方案 B：多教师软标签蒸馏到单一 DeBERTa-v3-large

训练时使用 CE-only 和 JPC-BC 两个 teacher，推理时只保存 student：

```text
p_teacher = 0.5 * p_CE + 0.5 * p_JPC

L = CE(y, p_student)
  + lambda * T^2 * KL(p_teacher || p_student)
```

更严谨的版本需要 out-of-fold teacher 预测，避免 teacher 在它训练过的样本上提供过度自信软标签。

优点：

- 可明确利用两个模型的互补错误；
- 最终仍是单模型；
- 有 NLI 鲁棒蒸馏文献支持。

风险：

- 需要重新训练；
- 若直接在同训练集自蒸馏，可能复制 teacher 过拟合；
- 需要额外时间做 OOF teacher 或多 seed 验证。

### 方案 C：先做 NEGATIVE 错误分类，再做定向数据增强

不建议继续做泛化 SCL。应先检查当前模型的具体错误，按以下类型统计：

- 介词现象；
- 近义/上下位关系；
- 否定、反义和矛盾；
- 量词、单复数和范围差异；
- 明显无关；
- 标注边界本身模糊。

只有某一现象占主导时，才针对它做小规模、可人工核验的增强。反事实增强文献也明确提示：未经严格过滤的增强可能降低鲁棒性。

## 9. 需要导师决定的问题

1. 最终目标按什么规则选模型？
   - Weighted F1 第一；
   - 三项中的最低单项最大；
   - 或明确给三项指标设权重。

2. 是否接受“训练期两个 teacher、推理期一个 student”的蒸馏方案？
   - 这满足用户要求的“不使用推理期集成”；
   - 但需要在 system description 中说明 teacher 训练方式。

3. 是否先做无训练的 Model Soup？
   - 如果接受，建议作为下一轮第一个实验；
   - 若失败，再决定是否投入蒸馏训练。

4. Dev 已经用于大量 checkpoint、bias 和 loss 搜索。后续是否要求：
   - 多 seed 均值/标准差；
   - 或 train/dev 内 K-fold；
   - 或只允许再做一个预注册实验，避免继续在 660 条 Dev 上试错。

5. 论文中是否应重点报告：
   - CE-only 与 JPC-BC 的 Pareto 权衡；
   - SCL、gate、过采样的负结果；
   - 无效 `pair_id` 捷径的排除过程；
   - 外部 NLI 预训练未提升的结果。

## 10. 当前建议

在没有更多计算预算的情况下，优先顺序建议为：

1. 先做 `CE-only + JPC-BC` 的 Model Soup 与一次性 bias 重校准；
2. 若 Model Soup 无法超过现有单模型，再考虑多教师软标签蒸馏；
3. 只有完成错误分类统计后，才做定向反事实增强；
4. 不再继续普通 SCL、pair loss 系数微调、NEGATIVE 过采样或单纯 bias 扫描。

当前最稳妥的正式单模型仍是：

```text
若 Weighted F1 第一：
DiCoNLI-DeBERTaV3L-BC

若三项指标平衡或方向一致性优先：
DiCoNLI-DeBERTaV3L-JPC-BC
```
