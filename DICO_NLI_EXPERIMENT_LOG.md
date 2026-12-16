# DiCo-NLI 实验与系统描述记录

> 用途：为 SemEval 2027 Task 2 English track 的系统描述论文保存可追溯的实验事实。
>
> 最后更新：2026-11-12
>
> 范围：数据、代码变更、训练配置、每轮结果、异常、修复、产物和待验证结论。

## 1. 记录原则

本文件只记录对论文、复现或后续决策有影响的信息，不记录普通对话细节。

每次新增实验时，应至少补充：

1. 实验日期和实验编号；
2. 使用的数据 split；
3. 基座模型和训练方式；
4. 所有影响结果的超参数；
5. 每个 epoch 的 Weighted F1、SoftCons、HardCons；
6. 遇到的环境或训练问题；
7. 最终使用的 checkpoint/adapter；
8. 与已有实验的严格对比；
9. 该结果是否属于正式实验、smoke test 或失败运行。

## 2. 当前一句话总结

English track 当前保留两个有效主候选：

- `DiCoNLI-DeBERTaV3L-BC`：CE-only 全参数微调，F1 优先；
- `DiCoNLI-DeBERTaV3L-JPC-BC`：联合 CE + reversal pair consistency，
  一致性优先。

当前 Dev 结果：

| System | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| DeBERTa-v3-large CE-only + bias -1.2 | **0.846721** | 0.891697 | 0.855596 |
| DeBERTa-v3-large JPC-BC | 0.845535 | **0.902527** | **0.859206** |

后续 SCL-only、warm-start pair-only、普通 SCL 联合训练均已失败。Pair-aware
SCL 已实现但尚待运行。早期 DeBERTa-v2-xxlarge 使用普通 LoRA，不是
QLoRA，也不是 Unsloth 的有效实验。

## 3. 数据

### 3.1 任务数据

| Split | English 实例数 | 用途 |
|---|---:|---|
| `final_data/train` | 3,042 | 训练 |
| `final_data/dev` | 660 | 独立开发验证、scorer 评分 |
| official test | 未发布 | 后续通过 CodaBench 提供 |

训练和验证文件：

```text
final_data/train/dico_nli_train_track1_participant_labeled.csv
final_data/dev/dico_nli_dev_track1_participant_labeled.csv
final_data/dev/dico_nli_dev_track1_reference.csv
```

标签分布：

| Split | BACKWARD | EQUIVALENCE | FORWARD | NEGATIVE | Total |
|---|---:|---:|---:|---:|---:|
| Train | 881 | 802 | 881 | 478 | 3,042 |
| Dev | 190 | 174 | 190 | 106 | 660 |

### 3.2 Trial 数据

Trial 数据共 797 个 English 实例，只用于 smoke test 和流程验证，不能作为正式模型质量结论。

## 4. 输入表示与标签

当前 starter kit 将两个短语编码为单段文本：

```text
text1 [SEP] text2
```

SEP 优先使用 tokenizer 自带的 `sep_token`。

模型输出四分类：

```text
BACKWARD_ENTAILMENT
FORWARD_ENTAILMENT
EQUIVALENCE
NEGATIVE_OTHER
```

方向反转规则：

```text
Rev(FORWARD_ENTAILMENT)  = BACKWARD_ENTAILMENT
Rev(BACKWARD_ENTAILMENT) = FORWARD_ENTAILMENT
Rev(EQUIVALENCE)         = EQUIVALENCE
```

`NEGATIVE_OTHER` 不参与 SoftCons 或 HardCons。

## 5. 实验总览

| ID | 模型 | 训练方式 | Split | 最佳 epoch | Weighted F1 | SoftCons | HardCons | 状态 |
|---|---|---|---|---:|---:|---:|---:|---|
| E1 | ModernBERT-base | Trial smoke | trial dev | 3 | 0.8372 | 0.8125 | 0.7411 | 非正式 |
| E2 | ModernBERT-base | 全参数微调 | final dev | 3 | **0.6925** | **0.7762** | 0.6606 | 正式开发实验 |
| E3a | DeBERTa-v2-xxlarge | FP16 LoRA，pooler 冻结 | final dev | 1 | 0.2719 | 0.1119 | 0.0686 | 失败 |
| E3b | DeBERTa-v2-xxlarge | FP32 LoRA，pooler 冻结 | final dev | 3 | 0.3402 | 0.2996 | 0.1661 | 失败/诊断 |
| E4 | DeBERTa-v2-xxlarge | FP32 LoRA，pooler 可训练 | final dev | 3 | 0.6802 | 0.7437 | **0.6751** | 有效开发实验 |
| E5 | DeBERTa-v2-xxlarge | FP32 LoRA，N 权重 1.5 | final dev | 3 | 0.4395 | 0.4404 | 0.3502 | 失败，已拒绝 |
| E6 | E4 adapter + dev logit 校准 | 不重新训练 | final dev | bias=0 | 0.6825 | 0.7437 | 0.6751 | 主候选 |
| E7 | DeBERTa-v2-xxlarge | FP32 LoRA + R-Drop 0.5 | final dev | 3 | 0.4404 | 0.4477 | 0.3394 | 失败，已拒绝 |
| E9 | E4 + pair consistency | FP32 LoRA，1 epoch | final dev | 1 | **0.7031** | 0.6859 | 0.6354 | F1 最高，存在权衡 |
| E11 | ModernBERT-large | 全参数微调 | final dev | 3 | 0.8330 | 0.8448 | 0.8231 | 3-epoch baseline |
| E13 | ModernBERT-large | 全参数微调 | final dev | 4 | 0.8369 | 0.8484 | 0.8231 | 无校准最佳 |
| E14 | ModernBERT-large epoch 4 | NEGATIVE bias -0.6 | final dev | 4 | **0.8417** | **0.8700** | **0.8448** | 当前最佳 |
| E18 | ModernBERT-large seed 42 rerun | Weighted-F1 checkpoint selection | final dev | 2 | 0.8390 | 0.8303 | 0.8087 | 历史结果，选择规则已废弃 |
| E20/E21 | ModernBERT-large balanced rerun | epoch 4 + bias -0.8 | final dev | 4 | 0.8395 | 0.8736 | 0.8448 | 有效对照 |
| E23 | DeBERTa-v3-large CE-only | bias -1.2 | final dev | selected | **0.8467** | 0.8917 | 0.8556 | F1 优先主候选 |
| E24 | v3-large m1.2 warm-start | pair consistency 1 epoch | final dev | 1 | 0.8280 | 0.8917 | 0.8448 | 失败，已拒绝 |
| E25 | v3-large m1.2 warm-start | pair-only 3 epochs | final dev | 1 | 0.8333 | 0.8881 | 0.8448 | 失败，已拒绝 |
| E26 | v3-large joint training | CE + pair consistency 5 epochs | final dev | 5 | 0.8455 | **0.9025** | **0.8592** | 一致性优先主候选 |
| E27 | v3-large two-stage | SCL-only then frozen CE+pair | final dev | - | 0.7983 | 0.8592 | 0.8159 | 失败，已拒绝 |
| E28 | v3-large one-stage | CE + pair + SCL | final dev | - | 0.8189 | 0.8628 | 0.8087 | 失败，已拒绝 |
| E29 | v3-large pair-aware SCL | CE + pair + ordinary/pair-aware SCL | final dev | - | - | - | - | 代码已实现，待运行 |

## 6. E1：ModernBERT trial smoke test

### 6.1 目的

验证训练、反向传播、预测 CSV、官方 scorer 和三项指标的完整链路。

### 6.2 数据与限制

- 数据：`trial_data`；
- train/dev/test 人为复用相同 trial 数据；
- 结果仅用于工程验证；
- test 分数与 dev 分数相同，不能视为泛化性能。

### 6.3 结果

| Epoch | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|
| 1 | 0.5617 | 0.3810 | 0.3006 |
| 2 | 0.7683 | 0.7202 | 0.6339 |
| 3 | 0.8372 | 0.8125 | 0.7411 |

论文中不应报告该组数字为正式 benchmark 结果。

## 7. E2：ModernBERT-base 全参数微调

### 7.1 配置

| 项目 | 值 |
|---|---|
| 模型 | `ModernBERT-base` |
| 训练方式 | 全参数微调 |
| 数据 | final train 3,042 / final dev 660 |
| Epochs | 3 |
| Batch size | 64 |
| Max length | 64 |
| Learning rate | `5e-5` |
| Dropout | 0.1 |
| Warmup | 1% |
| Weight decay | `1e-5` |
| Seed | 42 |
| 本地 GPU | RTX 5060 Laptop 8 GB |
| Test | 未运行 |

### 7.2 每轮结果

| Epoch | Train loss | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|---:|
| 1 | 1.3005 | 0.3784 | 0.2744 | 0.1913 |
| 2 | 1.0400 | 0.5986 | 0.8123 | 0.6426 |
| 3 | 0.6947 | **0.6925** | **0.7762** | **0.6606** |

最终 dev：

```text
Accuracy       0.6924
Macro F1       0.6757
Weighted F1    0.6925
SoftCons       0.7762
HardCons       0.6606
```

### 7.3 Epoch 3 标签指标

| Label | Precision | Recall | F1 |
|---|---:|---:|---:|
| BACKWARD_ENTAILMENT | 0.7296 | 0.7526 | 0.7409 |
| EQUIVALENCE | 0.6813 | 0.6264 | 0.6527 |
| FORWARD_ENTAILMENT | 0.7592 | 0.7632 | 0.7612 |
| NEGATIVE_OTHER | 0.5310 | 0.5660 | 0.5479 |

### 7.4 结论

- 三个 epoch 内 dev F1 持续上升；
- epoch 2 到 epoch 3 的 F1/HardCons 上升，但 SoftCons 下降；
- 该模型是当前综合 F1/SoftCons 最好的系统；
- `NEGATIVE_OTHER` 和 `EQUIVALENCE` 仍是最弱类别。

## 8. E3：DeBERTa-v2-xxlarge 早期失败实验

### 8.1 基座与训练方式

- 模型：`microsoft/deberta-v2-xxlarge`；
- 参数量：约 1.574B；
- 框架：Transformers + PEFT LoRA；
- Unsloth：未使用，因为其主接口面向受支持的 decoder LLM，不能直接加载该 encoder 分类模型；
- QLoRA：在 xxlarge 最终有效实验中未使用。

### 8.2 LoRA 配置

```text
r = 16
alpha = 32
dropout = 0.05
target_modules = query_proj,value_proj
task_type = SEQ_CLS
```

标准 LoRA 实验还训练：

```text
classifier
pooler
```

### 8.3 环境问题

#### 问题 A：Kaggle torchao 版本冲突

现象：

```text
ImportError: Found an incompatible version of torchao.
Found version 0.10.0, but only versions above 0.16.0 are supported
```

发生位置：

```text
get_peft_model()
```

原因：

- Kaggle 预装旧版可选包 `torchao 0.10.0`；
- 较新的 PEFT 在挂 LoRA 时检查 torchao；
- 该实验不需要 torchao。

处理：

```bash
pip uninstall -y torchao
```

结果：

- 模型下载没有浪费，权重继续缓存；
- 卸载后 LoRA 可以正常创建；
- 这是环境依赖问题，不是模型或数据问题。

#### 问题 B：纯 FP16 权重训练不稳定

早期配置：

```text
compute_dtype = float16
lr = 1e-4
```

结果：

| Epoch | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|
| 1 | 0.2719 | 0.1119 | 0.0686 |
| 2 | 0.1287 | 0.0000 | 0.0000 |
| 3 | 0.1287 | 0.0000 | 0.0000 |

判断：

- epoch 2 开始预测塌缩为单一类别；
- `0.1287` 与“大多数/all-forward 判断”的量级一致；
- SoftCons/HardCons 降为 0，说明没有形成方向兼容预测；
- 不是正常收敛。

处理：

- 主实验改为 FP32 权重；
- 学习率从 `1e-4` 降至 `2e-5`；
- 后续局部代码增加了 FP32 主权重 + autocast + GradScaler 的稳定 AMP 方案；
- 注意：最终 E4 产物实际使用的是纯 FP32 计算，当时 AMP 修改尚未推送到 Kaggle 代码。

#### 问题 C：随机 pooler 被冻结

加载日志显示：

```text
pooler.dense.weight MISSING
pooler.dense.bias   MISSING
classifier.weight   MISSING
classifier.bias     MISSING
```

原因是 `microsoft/deberta-v2-xxlarge` checkpoint 是 masked-LM 架构，没有任务专用 pooler/classifier。

错误状态：

- 只把 `classifier` 加入 `modules_to_save`；
- 随机初始化的 `pooler` 被 PEFT 冻结；
- 分类器长期接在随机 pooled 表示上。

中间诊断实验使用 FP32、`lr=2e-5`，但 pooler 仍冻结：

| Epoch | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|
| 1 | 0.2907 | 0.3105 | 0.1155 |
| 2 | 0.3316 | 0.3249 | 0.1661 |
| 3 | 0.3402 | 0.2996 | 0.1661 |

处理：

```python
modules_to_save=["classifier", "pooler"]
```

修复后 trainable parameters：

```text
7,085,572 / 1,574,002,184 = 0.4502%
```

参数构成近似为：

```text
query_proj LoRA   ~2.36M
value_proj LoRA   ~2.36M
pooler            ~2.36M
classifier        ~0.006M
```

## 9. E4：有效的 DeBERTa-v2-xxlarge LoRA

### 9.1 实际训练配置

| 项目 | 值 |
|---|---|
| 模型 | `microsoft/deberta-v2-xxlarge` |
| 架构 | DeBERTa-v2 encoder + sequence classification head |
| 训练方式 | PEFT LoRA，非 QLoRA |
| 主权重精度 | FP32 |
| 输入 | `text1 [SEP] text2` |
| Train | 3,042 |
| Dev | 660 |
| Epochs | 3 |
| Micro batch | 1 |
| Gradient accumulation | 16 |
| Effective batch | 16 |
| Max length | 128 |
| Learning rate | `2e-5` |
| Warmup | 3% |
| Weight decay | `1e-5` |
| Dropout | 0.1 |
| Gradient checkpointing | enabled |
| Seed | 42 |
| Deterministic | disabled |
| GPU | Kaggle Tesla T4，单卡执行 |
| LoRA r | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| LoRA targets | `query_proj,value_proj` |
| Modules to save | `classifier,pooler` |

### 9.2 每轮结果

| Epoch | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|
| 1 | 0.5006 | 0.4007 | 0.3466 |
| 2 | 0.6598 | 0.7401 | 0.6606 |
| 3 | **0.6802** | **0.7437** | **0.6751** |

### 9.3 Epoch 3 派生指标

```text
Accuracy       0.6970
Weighted F1    0.6802
SoftCons       0.7437
HardCons       0.6751
```

SoftCons 和 HardCons 的评价单位是 277 个可逆 source pairs。

### 9.4 Epoch 3 标签指标

| Label | Precision | Recall | F1 |
|---|---:|---:|---:|
| BACKWARD_ENTAILMENT | 0.7130 | 0.8368 | 0.7700 |
| EQUIVALENCE | 0.7202 | 0.6954 | 0.7076 |
| FORWARD_ENTAILMENT | 0.6833 | 0.7947 | 0.7348 |
| NEGATIVE_OTHER | 0.6042 | 0.2736 | 0.3766 |

### 9.5 Confusion matrix

| Gold \ Pred | BACKWARD | EQUIVALENCE | FORWARD | NEGATIVE |
|---|---:|---:|---:|---:|
| BACKWARD | 159 | 15 | 11 | 5 |
| EQUIVALENCE | 17 | 121 | 27 | 9 |
| FORWARD | 16 | 18 | 151 | 5 |
| NEGATIVE | 31 | 14 | 32 | 29 |

`NEGATIVE_OTHER` 的关键问题：

```text
106 个 NEGATIVE_OTHER 中只有 29 个正确
77 个被预测为 BACKWARD/EQUIVALENCE/FORWARD
recall = 27.36%
```

这说明模型学到了方向关系，但将大量相关或不完全相同短语过度解释为可逆 NLI 关系。

## 10. E2 与 E4 对比

| 模型 | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| ModernBERT-base full FT | **0.6925** | **0.7762** | 0.6606 |
| DeBERTa-v2-xxlarge LoRA | 0.6802 | 0.7437 | **0.6751** |

差值：

```text
DeBERTa Weighted F1：-0.0123
DeBERTa SoftCons：  -0.0325
DeBERTa HardCons：  +0.0144
```

当前不能声称 DeBERTa 全面优于 ModernBERT。

更准确的论文表述是：

- DeBERTa LoRA 取得更高 HardCons；
- ModernBERT 全参数微调取得更高 Weighted F1 和 SoftCons；
- 两个系统体现了不同的准确性/双向联合正确性权衡。

## 10.1 E5：NEGATIVE_OTHER 类别加权失败实验

### 实验目的

E4 的 `NEGATIVE_OTHER` 只有：

```text
precision = 0.6042
recall    = 0.2736
F1        = 0.3766
```

因此保持其他条件不变，只提高 `NEGATIVE_OTHER` 的交叉熵权重：

```text
BACKWARD         1.0
EQUIVALENCE      1.0
FORWARD          1.0
NEGATIVE_OTHER   1.5
```

### 配置

| 项目 | 值 |
|---|---|
| 代码 | commit `d13c1d8` |
| 模型 | `microsoft/deberta-v2-xxlarge` |
| 训练方式 | 标准 LoRA，FP32 |
| Micro batch | 1 |
| Gradient accumulation | 16 |
| Effective batch | 16 |
| Max length | 128 |
| Learning rate | `2e-5` |
| Epochs | 3 |
| LoRA r / alpha | 16 / 32 |
| LoRA targets | `query_proj,value_proj` |
| Modules to save | `classifier,pooler` |
| NEGATIVE loss weight | 1.5 |
| 运行方式 | Kaggle Save & Run All，1 小时 45 分 |

### 每轮结果

| Epoch | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|
| 1 | 0.4001 | 0.4116 | 0.2924 |
| 2 | 0.4289 | 0.4260 | 0.3321 |
| 3 | **0.4395** | **0.4404** | **0.3502** |

### Epoch 3 标签指标

| Label | Precision | Recall | F1 |
|---|---:|---:|---:|
| BACKWARD_ENTAILMENT | 0.4579 | 0.7158 | 0.5585 |
| EQUIVALENCE | 0.5464 | 0.5747 | 0.5602 |
| FORWARD_ENTAILMENT | 0.4693 | 0.4421 | 0.4553 |
| NEGATIVE_OTHER | 0.0000 | 0.0000 | 0.0000 |

106 个 `NEGATIVE_OTHER` 样本的预测为：

```text
NEGATIVE -> BACKWARD     38
NEGATIVE -> EQUIVALENCE  27
NEGATIVE -> FORWARD      41
NEGATIVE -> NEGATIVE      0
```

整个 dev 只有 1 条样本被预测为 `NEGATIVE_OTHER`。

### 结论

- 提高 NEGATIVE 权重没有让模型更多预测 NEGATIVE；
- 训练反而明显失稳，三个主指标均大幅下降；
- NEGATIVE F1 变为 0；
- 该结果不能用于论文主张，也不能替换 E4；
- 在缺少完整 loss 日志时，不能把原因简单归为“类别权重过大”；
- 当前应停止继续增大类别权重。

### 产物

```text
D:\下载\dico_nli_deberta_xxlarge_lora_nweight15_fp32.zip
```

大小：

```text
112,028,610 bytes
```

SHA256：

```text
9d084b367069b5ebff8ba65d1d334a845be9b060f55107a2b33087faf0807884
```

Adapter 配置与原模型一致，`classifier` 和 `pooler` 仍正确保存在 `modules_to_save` 中。

## 10.2 E6：E4 dev logit 校准

### 实验目的

不重新训练 E4，只加载其 epoch 3 adapter，对 dev logits 的
`NEGATIVE_OTHER` 分量增加偏置，研究是否能改善 N 类别，同时观察三项指标的权衡。

### 方法

- 基座：`microsoft/deberta-v2-xxlarge`
- adapter：E4 `checkpoints/epoch_3`
- 推理精度：FP16
- 输入：`text1 [SEP] text2`
- 最大长度：128
- 扫描偏置：`-2.0` 至 `4.0`
- 不使用 dev 标签训练模型，只用 dev 选择后处理偏置

校准流程保存了：

```text
dev_logits.npy
每种偏置的 prediction CSV
bias_results.csv
bias_results.json
```

### 关键候选

| NEGATIVE bias | Weighted F1 | SoftCons | HardCons | N recall | N F1 | 解释 |
|---:|---:|---:|---:|---:|---:|---|
| -2.00 | 0.6194 | **0.7581** | **0.6895** | 0.0283 | 0.0545 | 偏向方向关系 |
| -1.00 | 0.6478 | 0.7581 | 0.6895 | 0.1132 | 0.1983 | 方向一致性较好 |
| -0.50 | 0.6647 | 0.7509 | 0.6823 | 0.1887 | 0.2941 | 小幅偏向方向关系 |
| 0.00 | 0.6825 | 0.7437 | 0.6751 | 0.2830 | 0.3871 | 最均衡 |
| +0.25 | 0.6893 | 0.7292 | 0.6679 | 0.3396 | 0.4211 | 轻微偏重 F1 |
| +0.75 | **0.6953** | 0.6823 | 0.6245 | 0.4717 | 0.4673 | F1 最大 |
| +1.00 | 0.6935 | 0.6426 | 0.5884 | 0.5472 | 0.4677 | 继续偏重 N |
| +2.00 | 0.6293 | 0.4765 | 0.4440 | 0.7453 | 0.4147 | 过度预测 N |

### 结论

- 不存在同时提高三项指标的偏置；
- Weighted F1 的高点位于 `+0.75`；
- HardCons/SoftCons 的高点位于负偏置；
- 无校准 `bias=0` 仍是三项最均衡的运行；
- `+0.25` 适合作为 balanced/F1-oriented secondary run；
- `+0.75` 适合作为 maximum-F1 secondary run；
- `-1.0` 适合作为 consistency-oriented secondary run；
- `-1.0` 在所有三项上支配 `-2.0`，因此不推荐 `-2.0`；
- 不能把自动按 F1 选择的 `+0.75` 描述为总体最佳系统。

FP16 推理得到的 baseline 为：

```text
Weighted F1 = 0.6825
SoftCons    = 0.7437
HardCons    = 0.6751
```

与 E4 原始 FP32 结果 `0.6802 / 0.7437 / 0.6751` 基本一致，F1 的少量差异来自推理精度不同。

### 产物

```text
D:\下载\dico_nli_e4_bias_calibration.zip
```

大小：

```text
54,347 bytes
```

SHA256：

```text
fa364c9695c6a6add430751679c88c70249858f60b25b081e293be1606391214
```

## 10.3 E7：R-Drop 失败实验

### 配置

| 项目 | 值 |
|---|---|
| 模型 | `microsoft/deberta-v2-xxlarge` |
| 训练方式 | 标准 LoRA，FP32 |
| R-Drop alpha | 0.5 |
| NEGATIVE loss weight | 1.0 |
| Micro batch | 1 |
| Gradient accumulation | 16 |
| Max length | 128 |
| Learning rate | `2e-5` |
| Epochs | 3 |

R-Drop 对同一 batch 进行两次 dropout 前向：

```text
0.5 * (CE_1 + CE_2) + 0.5 * SymmetricKL(logits_1, logits_2)
```

### 每轮结果

| Epoch | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|
| 1 | 0.3833 | 0.3394 | 0.2671 |
| 2 | 0.4367 | 0.4332 | 0.3430 |
| 3 | **0.4404** | **0.4477** | **0.3394** |

### Epoch 3 标签指标

| Label | Precision | Recall | F1 |
|---|---:|---:|---:|
| BACKWARD_ENTAILMENT | 0.4448 | 0.6789 | 0.5375 |
| EQUIVALENCE | 0.5647 | 0.5517 | 0.5581 |
| FORWARD_ENTAILMENT | 0.4439 | 0.4579 | 0.4508 |
| NEGATIVE_OTHER | 0.7500 | 0.0283 | 0.0545 |

### 结论

- R-Drop 当前结果远低于 E4；
- NEGATIVE 只正确识别 3/106 个样本；
- 该 adapter 不应使用；
- 压缩包不含每 epoch train loss，因此不能仅凭产物判断
  R-Drop 正则化本身失败，还是训练过程另有异常；
- 在拿到完整训练日志前，不能把低分全部归因于 R-Drop 方法；
- 脚本默认 R-Drop 已恢复为 0。

### 产物

```text
D:\下载\dico_nli_deberta_xxlarge_lora_rdrop05_fp32.zip
```

大小：

```text
112,026,670 bytes
```

SHA256：

```text
35f35cb8c912fdd0704f4e86d24c870d167f9289c21bc20d8397d21c36a47995
```

## 10.4 E9：E4 + Reversal Consistency，1 epoch

### 配置

| 项目 | 值 |
|---|---|
| Stage 1 | E4 epoch 3 adapter |
| 第二阶段 epochs | 1 |
| Learning rate | `1e-5` |
| Pair consistency weight | 0.1 |
| 一致性距离 | Jensen-Shannon divergence |
| SCL | disabled |
| R-Drop | disabled |
| Compute dtype | FP32 |
| Max length | 128 |
| Batch / accumulation | 1 / 16 |
| GPU | Kaggle Tesla T4 |
| Torch | 2.11.0+cu128 |
| Transformers | 5.16.1 |

### 总体结果

| 模型 | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| E4 baseline | 0.6802 | 0.7437 | 0.6751 |
| E9 pair consistency | **0.7031** | 0.6859 | 0.6354 |

与 E4 的差值：

```text
Weighted F1：+0.0229
SoftCons：   -0.0578
HardCons：   -0.0397
```

### E9 标签指标

| Label | Precision | Recall | F1 |
|---|---:|---:|---:|
| BACKWARD_ENTAILMENT | 0.7566 | 0.7526 | 0.7546 |
| EQUIVALENCE | 0.7337 | 0.7126 | 0.7230 |
| FORWARD_ENTAILMENT | 0.7487 | 0.7684 | 0.7584 |
| NEGATIVE_OTHER | 0.4766 | 0.4811 | 0.4789 |

E9 相比 E4：

- NEGATIVE recall 从 0.2736 提升到 0.4811；
- NEGATIVE F1 从 0.3766 提升到 0.4789；
- Weighted F1 超过 E4 和 ModernBERT；
- BACKWARD recall 下降；
- 大量可逆样本被预测为 NEGATIVE，导致 SoftCons/HardCons 降低。

### 关键诊断

当前一致性项只对三个可逆类别重新归一化后计算 JSD，因此没有显式惩罚：

```text
gold 为可逆关系，但模型预测 NEGATIVE_OTHER
```

这是 E9 虽然提高 N 类识别和总 F1，却降低方向一致性的直接结构原因。

### 改进方向

下一版应在可逆类别 JSD 之外加入双向 NEGATIVE mass penalty：

```text
L_cons = JSD_rev(p1, Rev(p2))
       + lambda_n * [-log(1 - p1[N]) - log(1 - p2[N])]
```

仍只对 gold 可逆 pair 应用。

### 产物

```text
D:\下载\dico_nli_e4_pair_consistency_fp32.zip
```

大小：

```text
56,033,251 bytes
```

SHA256：

```text
83619095e47e9b3a4699e4773cac88d8c189b007b171ae486d7ac69c41514193
```

该结果目前是 Weighted F1 最高的单模型，但不是三项指标最均衡的系统。

## 11. 产物

### 11.1 当前最佳 DeBERTa adapter

Kaggle 输出目录：

```text
/kaggle/working/dico_nli_runs/deberta_v2_xxlarge_lora_track1_fp32_pooler
```

最佳 checkpoint：

```text
checkpoints/epoch_3
```

下载后的完整压缩包：

```text
D:\下载\dico_nli_deberta_xxlarge_lora_fp32_pooler.zip
```

文件大小：

```text
112,058,156 bytes
```

SHA256：

```text
17fade2c8c8d30b8abaa2a0cbd029902ba53b6211f5ec183b14d3d8a4380467f
```

已验证 adapter 配置：

```json
{
  "base_model_name_or_path": "microsoft/deberta-v2-xxlarge",
  "task_type": "SEQ_CLS",
  "r": 16,
  "lora_alpha": 32,
  "target_modules": ["query_proj", "value_proj"],
  "modules_to_save": ["classifier", "pooler"]
}
```

压缩包不包含基座模型，只包含 adapter、tokenizer、三个 epoch 的 checkpoint、dev 预测和评分。

### 11.2 ModernBERT 输出

```text
starter_kit/results/baseline_modernbert_track1
```

## 12. 代码修改记录

### 2026-10-27

- 将双句 tokenizer 输入改为 `text1 [SEP] text2`；
- 修复 Windows 下标签 `int32` 与交叉熵 `int64` 不兼容的问题；
- 使用 `LongTensor` 标签。

### 2026-10-28

- 支持任意 batch size 1–64；
- 加入 gradient accumulation；
- 加入 PEFT LoRA；
- 加入可选 4-bit QLoRA；
- 支持分类头/adapter 保存和重新加载；
- 关闭 4-bit 模式下的确定性算法约束；
- 每个 epoch 保存 LoRA checkpoint；
- 清理 English-only 仓库内容。

### 2026-10-31 至 2026-11-01

- 修复 Kaggle torchao 冲突；
- 将 DeBERTa LoRA 改为更稳定的 FP32 主权重；
- 为后续代码加入 FP16/BF16 autocast 与 GradScaler；
- 将 `pooler` 加入可训练模块；
- 当前最佳 adapter 来自 pooler 修复后的 E4。

### Git 状态

重要提交：

```text
f81fe16  English-only project snapshot
9632652  Kaggle LoRA support
3b73d60  torchao compatibility note
5823589  DeBERTa LoRA stability/Amp code
9d5eb75  make DeBERTa pooler trainable
```

注意：

- 最后两个提交在撰写本文档时尚未成功推送到 GitHub；
- 当时 GitHub HTTPS 连接被反复重置；
- 最终 Kaggle 运行使用远程代码加 Notebook 内运行时补丁；
- 复现 E4 时必须同时记录运行时 patch，不能只看远程 commit。

## 13. 已知缺口

目前仍未保存或尚待确认：

- DeBERTa 最终运行的最佳 epoch 训练日志；
- 每个 epoch 的 train loss；
- 峰值 CUDA 显存；
- 完整 Kaggle 环境包版本；
- official test prediction；
- 多随机种子实验；
- official test prediction；
- N 类别的结构性改进方法。

## 14. 下一组优先实验

### E17：ModernBERT-large 全参数一致性续训

状态：代码已实现并通过 smoke test，等待 Kaggle 结果。

这不是 LoRA 的第二阶段，而是从完整全参数 checkpoint 继续训练：

```text
base checkpoint = modernbert_large_full_5ep/checkpoints/epoch_4
model = ModernBERT-large
training = full fine-tuning
epochs = 1
learning rate = 1e-5
pair consistency weight = 0.05
NEGATIVE mass penalty weight = 0.05
```

损失：

```text
CE(A, B) + CE(B, A)
+ 0.05 * JSD(P(A,B), Rev(P(B,A)))
+ 0.05 * NEGATIVE-mass penalty
```

训练单位是同一 `reverse_pair_id` 的两条有序实例。JSD 与 N mass penalty
只作用于 gold 可逆 pair；`NEGATIVE_OTHER` 只参与 CE。

计划输出：

```text
/kaggle/working/dico_nli_runs/modernbert_large_consistency_continuation
```

本地 ModernBERT-base smoke test 已验证完整模型续训、JSD、N mass penalty
和联合反向传播。smoke test 得到：

```text
Groups = 461
Reversal pairs = 336
Singles = 125
Average CE + auxiliary loss = 1.3014
Average JSD = 0.0239
Average N mass loss = 0.1696
Peak memory = 2.90 GiB
```

### E16：Seed 43/44 NEGATIVE 偏置校准

状态：已完成。结果显示最优偏置明显依赖 seed。

本次校准的是多种子脚本实际保存的最终模型：

```text
seed 43 = final epoch 5
seed 44 = final epoch 5
```

Seed 44 在未校准结果中综合最好的 epoch 3 没有保存权重，因此不能对它进行
logit 校准。这一点限制了该 seed 的最优 checkpoint 与 bias 的联合分析。

#### 按 seed 自动选择的偏置

| Seed | Best bias | Weighted F1 | SoftCons | HardCons | N F1 |
|---:|---:|---:|---:|---:|---:|
| 43 | +0.1 | 0.8419 | 0.8664 | 0.8339 | 0.6696 |
| 44 | +0.2 | 0.8355 | 0.8412 | 0.8087 | 0.6582 |

自动选择规则是在不低于该 seed 无校准三项指标的前提下选择最高 Weighted F1。

#### 固定 bias 对比

| Seed | Bias | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|---:|
| 42 | 0.0 | 0.8369 | 0.8484 | 0.8231 |
| 43 | 0.0 | 0.8403 | 0.8664 | 0.8339 |
| 44 | 0.0 | 0.8350 | 0.8412 | 0.8087 |
| 42 | -0.6 | 0.8417 | 0.8700 | 0.8448 |
| 43 | -0.6 | 0.8351 | 0.8700 | 0.8339 |
| 44 | -0.6 | 0.8307 | 0.8448 | 0.8123 |

固定 bias `-0.6` 的跨 seed 表现：

```text
Weighted F1: 约 0.8358
SoftCons:    约 0.8616
HardCons:    约 0.8303
```

固定 bias `0.0` 的跨 seed 表现：

```text
Weighted F1: 约 0.8374
SoftCons:    约 0.8520
HardCons:    约 0.8219
```

结论：

- 逐 seed 最优 bias 分别为 -0.6、+0.1、+0.2，不稳定；
- 固定 `-0.6` 提升平均 SoftCons/HardCons，但平均 F1 略低；
- 固定 `0.0` 的平均 F1 更高，但方向一致性更低；
- 不应把 seed 42 上的 -0.6 当作三个 seed 的共同最优规则；
- 若正式系统需要一个简单、稳定、低调参风险的推理方式，无偏置 `argmax` 更稳妥；
- 若论文突出一致性，可报告固定 `-0.6`，但必须说明它是在 dev 上选择的后处理。

### E15：ModernBERT-large seed 43/44 稳定性

状态：已完成，三个 seed 的主体性能稳定。

配置与 E13 相同：

```text
model = answerdotai/ModernBERT-large
full fine-tuning
FP16 AMP + GradScaler
gradient checkpointing
micro batch = 1
gradient accumulation = 16
max length = 128
learning rate = 2e-5
epochs = 5
seeds = 43,44
```

为了控制 Kaggle 输出体积，每个 seed 只保存最终模型，不保存每个 epoch 的
完整 checkpoint。seed 42 的最佳 epoch 4 不重跑。

计划输出：

```text
/kaggle/working/dico_nli_runs/modernbert_large_full_seeds43_44/seed_43
/kaggle/working/dico_nli_runs/modernbert_large_full_seeds43_44/seed_44
```

### E15 每轮结果

Seed 43：

| Epoch | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|
| 1 | 0.7558 | 0.8484 | 0.7942 |
| 2 | 0.7958 | 0.7509 | 0.7292 |
| 3 | 0.8188 | 0.8195 | 0.7834 |
| 4 | 0.8290 | 0.8339 | 0.8051 |
| 5 | **0.8403** | **0.8664** | **0.8339** |

Seed 44：

| Epoch | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|
| 1 | 0.7814 | 0.7690 | 0.7256 |
| 2 | 0.8051 | 0.8231 | 0.7906 |
| 3 | 0.8190 | **0.8773** | **0.8412** |
| 4 | 0.8320 | 0.8231 | 0.7978 |
| 5 | **0.8333** | 0.8412 | 0.8087 |

按三项指标均衡程度选择的 checkpoint：

```text
seed 42: epoch 4
seed 43: epoch 5
seed 44: epoch 3
```

三 seed 的均值和样本标准差：

| Metric | Mean | Sample SD |
|---|---:|---:|
| Weighted F1 | 0.8321 | 0.0114 |
| SoftCons | 0.8640 | 0.0146 |
| HardCons | 0.8327 | 0.0091 |

若统一使用 epoch 5，结果同样稳定：

```text
Weighted F1 ≈ 0.8362 ± 0.0035
SoftCons    ≈ 0.8520 ± 0.0129
HardCons    ≈ 0.8219 ± 0.0128
```

结论：

- 三个 seed 的性能均稳定在 F1 0.82–0.84 区间；
- seed 44 的 SoftCons/HardCons 波动相对较大；
- seed 43 在 epoch 5 仍继续提升；
- 不能假定所有 seed 的最佳 epoch 都是同一个；
- NEGATIVE bias 需要分别在 seed 43/44 的最佳 checkpoint 上复验。

完成后分别计算三项指标的均值和标准差，并判断 `NEGATIVE bias=-0.6`
是否仍适合作为固定后处理。

### E14：ModernBERT-large epoch 4 NEGATIVE 偏置校准

状态：已完成；`NEGATIVE bias = -0.6` 为当前最佳配置。

模型只做一次 dev 推理，不重新训练：

```text
model = modernbert_large_full_5ep/checkpoints/epoch_4
NEGATIVE bias range = -1.0 to +0.2
compute dtype = FP16
max length = 128
batch size = 4
```

目标：

- N 当前 precision 低于 recall，略微过度预测 N；
- 寻找提高 N F1 的负向偏置；
- 同时观察 Weighted F1、SoftCons、HardCons；
- 若无三项共同改善的候选，则保留无校准模型。

计划输出：

```text
/kaggle/working/modernbert_large_epoch4_bias_calibration
```

### E14 实际结果

偏置扫描完成。无校准基准：

```text
Weighted F1 = 0.8369
SoftCons    = 0.8484
HardCons    = 0.8231
N F1        = 0.6553
```

最佳候选：

```text
NEGATIVE bias = -0.6
```

| Metric | Value |
|---|---:|
| Weighted F1 | 0.8417 |
| SoftCons | 0.8700 |
| HardCons | 0.8448 |
| Accuracy | 0.8394 |
| NEGATIVE precision | 0.6198 |
| NEGATIVE recall | 0.7075 |
| NEGATIVE F1 | 0.6608 |
| N predicted | 121 |

相对无校准：

```text
Weighted F1：+0.0048
SoftCons：   +0.0217
HardCons：   +0.0217
N F1：       +0.0055
```

这是一个三项官方指标同时改善的候选，应作为新的主系统配置：

```text
ModernBERT-large epoch 4
+ NEGATIVE logit bias -0.6
```

需要注意：

- 偏置是在 660 条 dev 上选择的，仍存在 dev-specific tuning 风险；
- 后续 test 推理必须固定应用 `-0.6`，不能重新使用无偏置 argmax；
- 应通过额外 seed 验证该偏置是否稳定。

### E13：ModernBERT-large 全参数 5 epochs

状态：已完成，epoch 4 为新的综合最佳模型。

该实验沿用 E11 的全部设置，只把训练轮数从 3 改为 5：

```text
model = answerdotai/ModernBERT-large
full fine-tuning
FP16 AMP + GradScaler
gradient checkpointing
micro batch = 1
gradient accumulation = 16
max length = 128
learning rate = 2e-5
epochs = 5
```

为了不覆盖 E11 的 3-epoch 输出，新输出目录为：

```text
/kaggle/working/dico_nli_runs/modernbert_large_full_5ep
```

目标是比较 epoch 4、5 是否继续改善 dev 指标，或出现明显过拟合。

### E13 每轮结果

| Epoch | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|
| 1 | 0.7708 | 0.7762 | 0.7473 |
| 2 | **0.8390** | 0.8303 | 0.8087 |
| 3 | 0.8169 | **0.8592** | 0.8195 |
| 4 | 0.8369 | 0.8484 | **0.8231** |
| 5 | 0.8350 | 0.8484 | **0.8231** |

判断：

- epoch 2 的 Weighted F1 最高，但 SoftCons/HardCons 较低；
- epoch 3 的 SoftCons 最高，但 F1 明显下降；
- epoch 4 是三项指标最均衡的 checkpoint；
- epoch 5 与 epoch 4 的 SoftCons/HardCons 相同，F1 略低；
- 因此选择 epoch 4，不选 epoch 5。

E13 epoch 4 与 E11 epoch 3 对比：

```text
Weighted F1：0.8330 -> 0.8369（+0.0039）
SoftCons：   0.8448 -> 0.8484（+0.0036）
HardCons：   0.8231 -> 0.8231（持平）
```

最佳模型：

```text
/kaggle/working/dico_nli_runs/
modernbert_large_full_5ep/checkpoints/epoch_4
```

训练在 epoch 5 已基本饱和，没有继续拉长 epoch 的明显收益。

### E13 epoch 4 标签指标

| Label | Precision | Recall | F1 |
|---|---:|---:|---:|
| BACKWARD_ENTAILMENT | 0.9081 | 0.8842 | 0.8960 |
| EQUIVALENCE | 0.8642 | 0.8046 | 0.8333 |
| FORWARD_ENTAILMENT | 0.8967 | 0.8684 | 0.8824 |
| NEGATIVE_OTHER | 0.5969 | 0.7264 | 0.6553 |

混淆矩阵：

| Gold \ Pred | BACKWARD | EQUIVALENCE | FORWARD | NEGATIVE |
|---|---:|---:|---:|---:|
| BACKWARD | 168 | 7 | 2 | 13 |
| EQUIVALENCE | 6 | 140 | 7 | 21 |
| FORWARD | 2 | 5 | 165 | 18 |
| NEGATIVE | 9 | 10 | 10 | 77 |

单实例正确数：

```text
168 + 140 + 165 + 77 = 550 / 660
Accuracy = 0.8333
```

错误结构：

- 29/106 个 NEGATIVE 被预测为可逆标签；
- 52 个可逆样本被预测为 NEGATIVE；
- 模型预测的 NEGATIVE 数量约为 77 + 52 = 129；
- 因此 N 当前略偏多预测，precision 明显低于 recall；
- 代价最小的下一步是对该 checkpoint 做 dev logit 的 NEGATIVE 偏置扫描。

### E11：ModernBERT-large 全参数微调

状态：已完成，epoch 3 为当前最佳系统。

配置：

```text
model = answerdotai/ModernBERT-large
training = full fine-tuning
precision = FP16 autocast + GradScaler
gradient checkpointing = enabled
micro batch = 1
gradient accumulation = 16
max length = 128
learning rate = 2e-5
epochs = 3
SCL / R-Drop / pair consistency = disabled
```

目的：

- 与 ModernBERT-base 全参数基线形成同训练方式的模型规模比较；
- 检查 395M encoder 是否能改善 N 类边界和 HardCons；
- 每个 epoch 保存完整 checkpoint，以 dev 三项指标选择最佳轮次。

计划输出：

```text
/kaggle/working/dico_nli_runs/modernbert_large_full
```

本地 ModernBERT-base 全参数 smoke test 已验证：

```text
no LoRA
FP16 autocast + GradScaler
gradient checkpointing
full checkpoints saved per epoch
peak CUDA memory = 2.90 GiB
```

该测试使用 trial 数据的 32-sample micro-batch，仅验证代码路径；large 模型
在 Kaggle 上默认使用 batch=1。

### E11 每轮结果

| Epoch | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|
| 1 | 0.7819 | 0.8087 | 0.7617 |
| 2 | 0.8211 | 0.8051 | 0.7834 |
| 3 | **0.8330** | **0.8448** | **0.8231** |

Epoch 3 在三个指标上同时优于前两轮，因此选择：

```text
/kaggle/working/dico_nli_runs/
modernbert_large_full/checkpoints/epoch_3
```

与 ModernBERT-base 全参数结果相比：

```text
Weighted F1：0.6925 -> 0.8330（+0.1405）
SoftCons：   0.7762 -> 0.8448（+0.0686）
HardCons：   0.6606 -> 0.8231（+0.1625）
```

这组结果表明，在当前 English track 和训练协议下，ModernBERT-large
全参数微调显著优于 ModernBERT-base、DeBERTa-v2-xxlarge LoRA 以及 E9
一致性变体。

### E11 epoch 3 标签指标

| Label | Precision | Recall | F1 |
|---|---:|---:|---:|
| BACKWARD_ENTAILMENT | 0.9037 | 0.8895 | 0.8966 |
| EQUIVALENCE | 0.8758 | 0.8103 | 0.8418 |
| FORWARD_ENTAILMENT | 0.8737 | 0.8737 | 0.8737 |
| NEGATIVE_OTHER | 0.5902 | 0.6792 | 0.6316 |

混淆矩阵：

| Gold \ Pred | BACKWARD | EQUIVALENCE | FORWARD | NEGATIVE |
|---|---:|---:|---:|---:|
| BACKWARD | 169 | 5 | 3 | 13 |
| EQUIVALENCE | 7 | 141 | 7 | 19 |
| FORWARD | 1 | 5 | 166 | 18 |
| NEGATIVE | 10 | 10 | 14 | 72 |

单实例准确数：

```text
169 + 141 + 166 + 72 = 548 / 660
Accuracy = 0.8303
```

剩余主要错误：

- 34/106 个 NEGATIVE 被误判为可逆标签；
- 50 个可逆样本被误判为 NEGATIVE；
- NEGATIVE 仍是唯一 F1 低于 0.84 的类别；
- 方向标签错误已经很少，继续提高 HardCons 的空间有限。

### E10：ModernBERT-large 两阶段复现

状态：代码已实现，等待 Kaggle 结果。

配置：

```text
base model = answerdotai/ModernBERT-large
Stage 1 = CE + class-balanced SCL, 3 epochs
Stage 2 = CE + reversal consistency, up to 2 epochs
LoRA targets = Wqkv,Wo
LoRA r / alpha = 16 / 32
micro batch = 1
gradient accumulation = 16
max length = 128
```

目的：

- 检查更大编码器是否改善 E4 的 HardCons；
- 比较 ModernBERT-large 与 ModernBERT-base 的参数效率；
- 验证 SCL 与 reversal consistency 是否跨 encoder 稳定。

计划输出：

```text
/kaggle/working/dico_nli_runs/modernbert_large_scl_balanced
/kaggle/working/dico_nli_runs/modernbert_large_pair_consistency
```

### E9：第二阶段 reversal consistency

状态：已运行 1 epoch，F1 提升但一致性下降；需加入 NEGATIVE mass penalty 后再试。

第一阶段配置见 E8。第二阶段从 E8 的最佳 adapter 继续训练：

```text
SCL = disabled
R-Drop = disabled
NEGATIVE class weight = 1.0
pair consistency weight = 0.1
learning rate = 1e-5
epochs = 1
max length = 128
```

构造方式：

- 使用训练 reference 中的 `reverse_pair_id`；
- 一个训练 item 包含同一 source pair 的两条有序实例；
- 两个方向一起前向；
- CE 作用于两个方向；
- 一致性损失只作用于 BACKWARD/EQUIVALENCE/FORWARD；
- NEGATIVE_OTHER 以单项形式参与 CE，不参与一致性项。

一致性项使用有界的 Jensen-Shannon divergence：

```text
m = 0.5 * (p(A, B) + Rev(p(B, A)))
JS = 0.5 * KL(p(A, B) || m) + 0.5 * KL(Rev(p(B, A)) || m)
```

采用 JSD 而不是无界对称 KL，是为了避免极端 logits 下概率下溢导致数值不稳定。

计划输出目录：

```text
/kaggle/working/dico_nli_runs/deberta_v2_xxlarge_pair_consistency
```

本地 ModernBERT smoke test 已完成：

```text
训练 groups = 461
reversal pairs = 336
singles = 125
pair consistency 反向传播 = 成功
```

实际 xxlarge 结果和诊断见 10.4。

### E8：动态队列 Supervised Contrastive Learning，版本 A

状态：代码已实现，等待 Kaggle 结果。

该实验在 batch=1 条件下使用 detach 的历史表示队列，为 supervised
contrastive learning 提供同类正样本和异类负样本。它不是严格的同 batch
大 batch 对比学习，而是 memory-queue SupCon。

配置：

```text
labels participating in SCL = all four labels
queue size = 512
minimum queue size = 64
per-class queue capacity = 128
initial samples per class = 32
temperature = 0.07
SCL weight = 0.05
NEGATIVE class weight = 1.0
R-Drop = disabled
```

训练配置自动记录到：

```text
training_config.json
```

表示来自 DeBERTa classifier 前的 pooled output，不使用四个 logits。

队列按类别独立维护，不再使用全局随机 FIFO。每个 epoch 开始时使用当前
模型为每类随机预填充 32 条无梯度表示，之后用对应类别的 FIFO 队列更新。
分类 CE 仍按正常随机顺序训练，不用 WeightedRandomSampler 改变标签分布。

正样本定义：

```text
same label and different pair_id
```

同一 source pair 的同类样本会从该 anchor 的正负候选中排除，避免
near-duplicate 泄漏。

计划输出目录：

```text
/kaggle/working/dico_nli_runs/deberta_v2_xxlarge_lora_track1_sclA005_balanced
```

本地 ModernBERT smoke test 已验证：

```text
每类预填充队列 = 32
SCL weight = 0.05
temperature = 0.07
平均 CE + SCL loss = 1.8770
平均 SCL loss = 6.9298
peak CUDA memory = 0.85 GiB
```

该测试只验证实现正确性，不代表 xxlarge 质量。

### E8 xxlarge 阶段性结果

2026-11-04 的 Kaggle Stage 1 在 epoch 2 得到：

| Epoch | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|
| 2 | 0.4238 | 0.4079 | 0.3177 |

对比 E4 epoch 2：

```text
E4:  0.6598 / 0.7401 / 0.6606
E8:  0.4238 / 0.4079 / 0.3177
```

判断：

- 差距过大，不能进入当前版本的 Stage 2；
- 当前 SCL 配置或代码路径存在显著问题；
- 后续先做 `SCL_WEIGHT=0` 的当前代码对照；
- 或直接以 E4 adapter 作为 Stage 1，单独验证反向一致性损失。

### E7：R-Drop 正则化

状态：已运行，结果失败，已拒绝。

配置保持 E4 不变，只加入 R-Drop：

```text
rdrop_alpha = 0.5
NEGATIVE_OTHER weight = 1.0
```

训练时对同一 batch 进行两次 dropout 前向传播，并最小化：

```text
0.5 * (CE_1 + CE_2) + alpha * SymmetricKL(logits_1, logits_2)
```

R-Drop 约束的是两个随机 dropout 子模型的一致性，不直接约束
`text1/text2` 正反向标签，因此 E7 不能替代 DiCo-NLI 的 reversal consistency。

计划输出目录：

```text
/kaggle/working/dico_nli_runs/deberta_v2_xxlarge_lora_track1_rdrop05
```

实际结果：见 10.3。默认 R-Drop alpha 已恢复为 0。

### E5：NEGATIVE_OTHER 类别加权

状态：已运行，结果失败，已拒绝。

保持 E4 其他条件不变，只改变类别权重：

```text
BACKWARD         1.0
EQUIVALENCE      1.0
FORWARD          1.0
NEGATIVE_OTHER   1.5
```

实现：

```text
--negative_class_weight 1.5
```

训练损失改为带类别权重的交叉熵；其他类别权重保持 1.0。

计划输出目录：

```text
/kaggle/working/dico_nli_runs/deberta_v2_xxlarge_lora_track1_nweight15
```

实际结果：见 10.1。不要再重复 `NEGATIVE_OTHER=1.5` 的该配置。

评价标准：

- NEGATIVE F1 是否从 0.3766 明显提升；
- Weighted F1 是否超过 E4 的 0.6802；
- SoftCons、HardCons 是否明显退化；
- 是否达到或超过 ModernBERT 的 Weighted F1 0.6925。

### 后续候选

- 将 `bias=0` 作为主系统；
- 将 `bias=+0.25` 作为平衡变体，将 `bias=+0.75` 作为 F1 最大变体；
- 将 `bias=-1.0` 作为 consistency-oriented variant；
- 保留 E6 校准产物作为误差分析材料；
- 探索单独的 reversible/negative 二阶段判定器；
- 探索 pair-level consistency 约束；
- 增加 LoRA target modules；
- 使用更多随机种子；
- 保存完整训练日志和显存统计。

### E18：ModernBERT-large seed 42 checkpoint 恢复与最佳轮保存

状态：已完成。

此前 E13 的 ModernBERT-large 每轮权重未能通过 Kaggle Quick Save
可靠保留，因此需要重新训练 seed 42 的五轮，以恢复可继续使用的全参数
checkpoint。本次只重跑 seed 42，不重复 seed 43/44：

- seed 43/44 的五轮指标已记录在 E15；
- seed 42 使用与 E13 相同的训练配置；
- 训练期间临时保存每轮完整模型；
- 训练结束后按 Dev Weighted F1 选择最佳 epoch，并依次使用
  SoftCons、HardCons 处理同分情况；
- 仅保留最佳 epoch 的 FP32 全量权重、配置和 tokenizer；
- 同时保留五轮官方评分、Dev 预测、训练配置和训练日志；
- 其余 epoch 权重在最佳模型复制和完整性检查成功后删除。

计划最终输出：

```text
/kaggle/working/modernbert_large_best_epoch_export/best_model
/kaggle/working/modernbert_large_best_epoch_export/metadata
```

该 checkpoint 可用于后续推理或继续微调，但不包含 AdamW 优化器状态，
因此不能视为训练中断后的逐位精确续跑状态。运行必须使用
Kaggle Save & Run All (Commit)，并等待版本状态变为 Completed 后检查
Output，不能使用 Quick Save。

### E18 实际结果

Kaggle 运行成功，最佳 checkpoint 已保存为：

```text
/kaggle/working/modernbert_large_best_epoch_export/best_model
```

五轮 Dev 官方指标：

| Epoch | Weighted F1 | SoftCons | HardCons |
|---:|---:|---:|---:|
| 1 | 0.770750 | 0.776173 | 0.747292 |
| 2 | **0.838968** | 0.830325 | 0.808664 |
| 3 | 0.816931 | **0.859206** | **0.819495** |
| 4 | 0.836895 | 0.848375 | 0.823105 |
| 5 | 0.834959 | 0.848375 | 0.823105 |

本次 E18 最初按 Weighted F1 优先的选择规则保留了 epoch 2：

```text
Weighted F1 = 0.838968
SoftCons    = 0.830325
HardCons    = 0.808664
```

完整 FP32 权重约 1.47 GiB，最终输出约 1.48 GiB。最佳权重文件的
SHA256 为：

```text
65d7f39a4b932bdbf26dee5345fdd3edfafd98477d6fd5dd7f4ff1f48e910cec
```

该输出需要保存为私有 Kaggle Dataset，供后续 bias 校准和一致性实验使用。
下一步需要在 epoch 2 上重新扫描 NEGATIVE_OTHER bias；旧 epoch 4 的
`bias=-0.6` 不能直接解释为当前 checkpoint 的最优值。

### E19：ModernBERT-large seed 42 epoch 2 bias 校准

状态：已完成。

在重新保存的 seed 42 epoch 2 checkpoint 上扫描
`NEGATIVE_OTHER bias = -1.5 ... +1.0`，步长 0.1。最终选择
`bias=-0.1`：

| Metric | bias=0 | bias=-0.1 | Change |
|---|---:|---:|---:|
| Weighted F1 | 0.838968 | **0.842739** | +0.003772 |
| SoftCons | 0.830325 | **0.833935** | +0.003610 |
| HardCons | 0.808664 | **0.812274** | +0.003610 |

因此，相对当前 epoch 2 的无校准结果，`bias=-0.1` 在三项官方指标上
均有小幅提升。

与旧 seed 42 epoch 4 的 `bias=-0.6` 结果对照：

| System | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| 旧 epoch 4 + bias -0.6 | 0.841689 | **0.870036** | **0.844765** |
| 新 epoch 2 + bias -0.1 | **0.842739** | 0.833935 | 0.812274 |

结论：新校准结果的 Weighted F1 比旧 epoch 4 校准结果高约 0.0011，
但 SoftCons 和 HardCons 分别低约 0.0361 和 0.0325。两种 checkpoint
之间存在明显的 F1/一致性权衡，不能把新结果描述为三项指标总体优于
旧结果。

本次 checkpoint 选择规则以 Weighted F1 为第一优先级，因此最终保存的是
epoch 2；epoch 3 具有更高的 SoftCons/HardCons，但 Weighted F1 较低。
当前重跑只保留了 epoch 2 的完整权重，其余 epoch 仅保留评分和预测。

该选择规则随后被判定为不合适：DiCo-NLI 正式结果同时报告 Weighted F1、
SoftCons 和 HardCons，不能只优化其中一个指标。E18 的 epoch 2 权重保留作
历史结果，但不再作为“综合最佳”主系统。

### E20：Seed 42 综合指标 checkpoint 重跑

状态：已完成，选择 epoch 4。

因 E18 仅保留了 Weighted F1 最大的 epoch 2，而综合指标最好的 epoch 4
完整权重已被删除，需要重新训练 seed 42 五轮。

内部 checkpoint 选择规则改为三项官方指标的等权平均：

```text
balanced_score =
    (weighted_f1 + soft_cons + hard_cons) / 3
```

排序规则：

1. `balanced_score` 越高越好；
2. 若综合分相同，比较三项指标中的最低值；
3. 若仍相同，再比较 Weighted F1。

该综合分只用于 Dev checkpoint 选择，不声称是官方新增指标。按 E18 已记录
的五轮结果，该规则会选择 epoch 4，其综合分为：

```text
(0.836895 + 0.848375 + 0.823105) / 3 = 0.836125
```

计划输出：

```text
/kaggle/working/modernbert_large_best_balanced_export/best_model
/kaggle/working/modernbert_large_best_balanced_export/metadata
```

重跑后的综合选择仍为 epoch 4。后续 bias 校准的无偏置基线为：

```text
Weighted F1 = 0.836895
SoftCons    = 0.848375
HardCons    = 0.823105
```

### E21：E20 epoch 4 综合 bias 校准

状态：已完成扫描，最终主系统固定 `bias=-0.8`。

在 `NEGATIVE_OTHER bias = -1.5 ... +1.0` 上扫描。按三项指标等权平均，
最高分出现在扫描边界：

| bias | Weighted F1 | SoftCons | HardCons | Balanced |
|---:|---:|---:|---:|---:|
| -1.5 | 0.835604 | 0.877256 | 0.848375 | **0.853745** |
| -1.4 | 0.835604 | 0.877256 | 0.848375 | **0.853745** |
| -0.9 | 0.839511 | 0.873646 | 0.844765 | 0.852641 |
| -0.8 | 0.839511 | 0.873646 | 0.844765 | 0.852641 |
| -0.6 | **0.841689** | 0.870036 | 0.844765 | 0.852163 |
| +0.7 | 0.840809 | 0.837545 | 0.815884 | 0.831413 |

其中：

- `-1.5/-1.4` 产生完全相同的评分，但 `-1.5` 位于扫描边界；
- `-0.9/-0.8` 产生完全相同的评分；
- `+0.7` 是 Weighted F1 最大的候选；
- `-0.8` 相对无校准 baseline 同时改善三项指标；
- `-1.4` 相对 baseline 会轻微降低 Weighted F1，但显著提高两项一致性。

当前推荐：

```text
主系统：bias=-0.8
一致性变体：bias=-1.4
F1 变体：bias=+0.7
```

选用 `-0.8` 而不是指标相同的 `-0.9`，是因为两者评分相同，而 `-0.8`
离零更近、对 logits 的干预更小。主系统要求三项指标均不弱于无校准结果，
同时避免把边界候选 `-1.5` 当作稳定最优值。

最终决定：正式主系统固定为 `seed=42, epoch=4, bias=-0.8`。后续重跑仍按
三项指标综合选择 checkpoint，并把该 bias 作为固定的推理后处理参数。
跨 seed 分析仍应报告偏离置在其它 seed 上并非逐 seed 最优，不能把
`-0.8` 描述成与 seed 无关的普遍最优偏差。

### E22：从综合最佳 checkpoint 启动后续实验

状态：流程已确定。

后续实验不再重新训练 E20 的五轮，而是把 E20 的 epoch 4 完整模型作为
新的初始化 checkpoint：

```text
/kaggle/input/<balanced-best-dataset>/
modernbert_large_best_balanced_export/best_model
```

支持两种后续路线：

```text
full-model consistency continuation
    BASE_MODEL_PATH=<best_model>
    script: run_modernbert_large_consistency_continuation.sh

SCL continuation
    MODEL_PATH=<best_model>
    script: run_modernbert_large_scl.sh
```

这两条路线都会从已有权重继续，只训练新增阶段，并重新初始化 AdamW。
SCL 脚本当前在此基础上训练 LoRA adapter；一致性续训脚本进行全参数训练。
bias 校准只作用于推理 logits，不修改或重新保存模型本体。

每个后续实验必须使用独立输出目录，完成后保存为独立 Kaggle Dataset，
不得覆盖 E20 的平衡基线模型。

### E23：DeBERTa-v3-large 多目标对照实验

状态：已完成，最终 CE-only checkpoint 为 epoch 4。

训练 encoder 改为：

```text
microsoft/deberta-v3-large
```

使用全参数微调，避免再次把“编码器差异”和“LoRA 与全参数微调差异”
混在一起。基础训练条件与 E20 保持一致：

```text
max_length = 128
micro batch = 1
gradient accumulation = 16
epochs = 5
learning rate = 2e-5
seed = 42
```

checkpoint 和 NEGATIVE_OTHER bias 均使用同一套多目标选择规则，不再使用
三项指标算术平均：

1. 对每个候选收集 Weighted F1、SoftCons、HardCons；
2. 删除被其他候选在三项指标上同时压制或持平的候选；
3. 在 Pareto 前沿候选上，优先选择三项中最低指标最大的候选；
4. 若最低指标相同，选择 Weighted F1 更高的候选；
5. 对 bias 仍相同的情况，选择绝对值更小的 bias。

该规则强调不依赖某一项指标的高分掩盖另一项指标的明显短板。

注意：按该规则处理 E21 的 bias 表时，主候选会从 `bias=-0.8` 变为
`bias=-0.6`，因为 `bias=-0.6` 的最低单项指标为 0.841689，而
`bias=-0.8` 的最低单项指标为 0.839511。v3-large 实验将根据它自己的
Dev 结果重新选择，不能直接沿用该偏置。

#### E23 首次运行故障与修复

首次 run 在 epoch 1 第 15 个 micro-batch 后出现：

```text
ValueError: Attempting to unscale FP16 gradients.
```

原因：`microsoft/deberta-v3-large` 的配置将参数声明为 FP16，模型因此
以 FP16 主权重加载；但全参数训练使用 AdamW + GradScaler，要求主权重和
梯度为 FP32。AMP 只应控制前向和反向计算精度，不能把 AdamW 主参数保存
为 FP16。

修复：`starter_kit/src/trainer/helpers/model.py` 在全参数微调时显式使用
`torch_dtype=torch.float32`，并在模型加载后再次调用 `.float()` 防御性
转换，训练前验证参数 dtype 必须为 FP32。

该故障不是数据错误，也不影响模型结构；unexpected masked-LM 参数和
missing pooler/classifier 是更换到序列分类头时的正常加载报告。

#### E23 最终 Dev 结果

DeBERTa-v3-large 使用综合选择的完整 checkpoint，并按最终要求采用
`NEGATIVE_OTHER bias=-1.4`。该 bias 是直接基于已保存的 Dev logits
重新后处理，不重新训练模型：

最终 CE-only 选择 epoch 4；无校准指标为：

```text
Weighted F1 = 0.847639
SoftCons    = 0.880866
HardCons    = 0.848375
```

```text
Weighted F1 = 0.846721
SoftCons    = 0.891697
HardCons    = 0.855596
NEGATIVE F1 = 0.652542
N predicted = 130
```

与当前 ModernBERT-large 主候选（epoch 4，bias=-0.8）对比：

| System | Weighted F1 | SoftCons | HardCons | N F1 |
|---|---:|---:|---:|---:|
| ModernBERT-large, bias -0.8 | 0.839511 | 0.873646 | 0.844765 | 0.663677 |
| DeBERTa-v3-large, bias -1.4 | **0.846721** | **0.891697** | **0.855596** | 0.652542 |
| Difference | **+0.007210** | **+0.018051** | **+0.010831** | -0.011135 |

因此 DeBERTa-v3-large 在 Weighted F1、SoftCons、HardCons 三项主指标上
全面优于当前 ModernBERT 候选，并应升级为新的主系统候选。

保留的警告：

- bias `-1.4` 是在 660 条 Dev 上选定的后处理，隐藏 Test 上必须固定，
  不能再根据 Test 调参；
- NEGATIVE_OTHER 的 F1 略低于 ModernBERT 候选，仍存在 precision 偏低、
  过度预测 NEGATIVE_OTHER 的问题；
- 该提升来自公开 Dev，正式结论仍需最终提交结果确认；
- 原模型 Dataset 中的旧 bias 结果不代表最终系统，最终推理必须使用
  `bias=-1.4`。

#### E23 v3-large bias 完整对比

从已保存的 `bias_results.json` 重新核对完整扫描。主要 Pareto 候选为：

| bias | Weighted F1 | SoftCons | HardCons | 最低单项 | N F1 | N predicted |
|---:|---:|---:|---:|---:|---:|---:|
| -1.4/-1.3/-1.2 | 0.846721 | **0.891697** | **0.855596** | 0.846721 | 0.652542 | 130 |
| -0.5/-0.4/-0.3 | **0.847315** | 0.884477 | 0.851986 | 0.847315 | 0.652720 | 133 |
| -0.1/0.0/+0.1 | **0.847639** | 0.880866 | 0.848375 | **0.847639** | **0.655602** | 135 |

三组之间不存在全面支配关系：

- 若严格最大化三项中的最低单项，选择 `bias=0.0`；
- 若优先方向一致性，选择 `bias=-1.4` 所在平台；
- `-1.2/-1.3/-1.4` 的官方三项指标完全相同；
- 为避免选择幅度过大的边界偏差，`-1.2` 比 `-1.4` 更保守；
- 若已经生成 `-1.4` 权重，不需要仅为这一点重建，因为其 Dev
  三项官方指标与 `-1.2` 完全相同。

当前正式选择最终确定为 `bias=-1.2`。该版本与 `-1.3`、`-1.4` 的
Dev 三项官方指标完全相同，但对 logits 的干预更小。最终
`bias=-1.2` 已合并进 `classifier.bias`，并保存为独立的完整模型
Dataset，后续推理直接使用 `argmax`，不再额外添加 bias。

### E24：DeBERTa-v3-large 一致性损失续训

状态：已运行，结果失败，已拒绝。

从 `bias=-1.2` 的完整 v3-large checkpoint 初始化，继续训练 1 个
epoch，全参数训练。辅助损失配置：

```text
pair consistency weight = 0.05
NEGATIVE mass penalty weight = 0.05
learning rate = 1e-5
```

训练后重新固定 `bias=-1.2`。Dev 结果：

| System | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| 原 v3-large + bias -1.2 | **0.846721** | **0.891697** | **0.855596** |
| 一致性续训 1 epoch | 0.827994 | 0.891697 | 0.844765 |
| 变化 | -0.018727 | 0.000000 | -0.010830 |

结论：

- SoftCons 完全不变，方向一致性约束没有产生额外收益；
- Weighted F1 和 HardCons 明显下降，续训损伤了分类正确性；
- HardCons 下降而 SoftCons 不变，说明更多反向 pair 变成“方向一致但
  两边都预测错误”，而不是模型变得方向不一致；
- 当前实验同时加入了 pair JSD 和 NEGATIVE mass penalty，不能把退化
  单独归因于一致性损失；
- 已经训练好的 v3-large checkpoint 上再全参数训练 1 epoch，可能继续
  过拟合而不是起到正则化作用；
- 当前一致性模型不得替换 m1.2 基线，也不得用于最终提交。

后续若要继续研究一致性损失，应分别做控制实验：

1. CE-only 额外训练 1 epoch，确认继续训练本身是否下降；
2. 只加入 pair consistency JSD，设置 `negative_mass_penalty_weight=0`；
3. 使用更低学习率 `2e-6` 或 `5e-6`；
4. 优先考虑 LoRA 或只训练分类头，避免全参数灾难性遗忘；
5. 按 Dev 三项指标做 early stopping，而不是固定训练完整 epoch。

### E25：m1.2 warm-start + pair-only 三 epoch

状态：已运行，结果失败，已拒绝。

从已经固化 `bias=-1.2` 的 DeBERTa-v3-large 权重继续完成全参数训练，
只保留反方向一致性损失，关闭 NEGATIVE mass penalty：

```text
epochs = 3
learning rate = 5e-6
pair consistency weight = 0.05
NEGATIVE mass penalty weight = 0.0
```

对三个 epoch 分别扫描相对额外 bias，并联合选择
`(epoch, extra_bias)`。最终 Pareto + maximin 选择：

```text
epoch = 1
extra bias = -0.6（扫描边界）
final classifier bias = -1.799574
```

最终 Dev 指标：

| System | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| m1.2 基线 | **0.846721** | **0.891697** | **0.855596** |
| m1.2 + pair-only 3 epochs | 0.833267 | 0.888087 | 0.844765 |
| 变化 | -0.013454 | -0.003610 | -0.010830 |

结论：

- 新模型被原 m1.2 基线在三项官方指标上全面支配；
- 联合重新选择 epoch 和 bias 也无法挽回退化；
- 最优候选出现在额外 bias 扫描边界，结果不稳定；
- 继续全参数训练改变了分类边界，但 pair consistency 没有提高
  Dev SoftCons；
- pair-only 二阶段全参数续训路线在当前数据与配置下失败，不得替换主系统。

后续若继续研究，不应再增加全参数训练 epoch。优先考虑：

1. 低秩 LoRA，只更新少量适配参数；
2. 冻结 backbone，仅训练分类头和轻量一致性适配器；
3. 从预训练模型开始联合训练 CE + pair consistency，而不是在已收敛
   模型上事后加损失；
4. 对 JSD 使用 margin，仅惩罚超过阈值的正反向冲突；
5. 以 Dev 三项指标 early stopping，禁止无收益的额外 epoch。

### E26：从预训练模型联合训练 CE + pair consistency

状态：已完成，结果有效，保留为一致性优先主候选。

不再从已收敛的 CE-only checkpoint 做二次续训，而是直接从
`microsoft/deberta-v3-large` 预训练权重开始联合训练：

```text
full fine-tuning
epochs = 5
learning rate = 2e-5
pair consistency weight = 0.05
NEGATIVE mass penalty weight = 0.0
seed = 42
max length = 128
micro batch = 1
gradient accumulation = 16
```

每个 epoch 保存完整权重，训练后对五个 checkpoint 分别扫描
NEGATIVE bias，并按 `(epoch, bias)` 联合 Pareto 选择。

最终选择：

```text
epoch = 5
bias = +0.3
```

| System | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| CE-only v3-large + bias -1.2 | **0.846721** | 0.891697 | 0.855596 |
| Joint CE + pair consistency | 0.845535 | **0.902527** | **0.859206** |
| Difference | -0.001186 | **+0.010830** | **+0.003610** |

结论：

- 与前一轮 warm-start 全参数续训的失败不同，从预训练开始联合优化时，
  pair consistency 产生了实际收益；
- Weighted F1 仅下降约 0.0012；
- SoftCons 提升约 1.08 个百分点；
- HardCons 提升约 0.36 个百分点；
- 新模型不被 CE-only 基线 Pareto 支配，是一个有效的
  consistency-oriented 候选；
- 若最终排名严格采用“最低单项指标最大”规则，CE-only 基线仍略占优势；
- 若任务核心强调方向一致性，联合训练模型更适合作为最终主系统。

系统名称：

```text
DiCoNLI-DeBERTaV3L-JPC-BC
```

其中 JPC 表示 Joint Pair Consistency，BC 表示 Bias Calibration。

### E27：SCL-only 预训练 + 冻结 encoder 的 CE/pair 二阶段实验

状态：已运行，结果失败，已拒绝。

按照两阶段方案进行训练：

```text
阶段 1：
    microsoft/deberta-v3-large 预训练权重
    full fine-tuning
    loss = SCL only
    CE weight = 0
    SCL weight = 1.0
    epochs = 3
    按最低平均 SCL loss 选择阶段 1 checkpoint

阶段 2：
    freeze encoder = True
    trainable = pooler + classifier
    loss = CE + 0.05 pair consistency
    NEGATIVE mass penalty = 0
    epochs = 3
    每个 epoch 扫描 bias 后联合选择
```

最终 Dev 指标：

| System | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| CE-only v3-large + bias -1.2 | **0.846721** | 0.891697 | **0.855596** |
| JPC-BC | 0.845535 | **0.902527** | 0.859206 |
| SCL-only → frozen CE+pair | 0.798316 | 0.859206 | 0.815884 |

结论：

- 该二阶段方案三项指标均明显低于现有系统；
- 最低阶段 SCL loss 不能代表下游 NLI 分类质量；
- 阶段 1 只用 SCL 会改变原预训练表示，但没有 CE 约束保持标签判别；
- 阶段 2 冻结 encoder 后，只能调整 pooler/classifier，无法修复被破坏的
  编码器表示；
- SCL 更适合作为 CE 的辅助正则项，而不是替代 CE 的独立第一阶段；
- 当前 SCL 二阶段路线不得用于最终提交。

后续若要继续 SCL，优先顺序应为：

1. 从预训练权重联合训练 `CE + SCL`；
2. 从 JPC-BC 权重使用 LoRA 训练 `CE + SCL`；
3. 最后才考虑冻结 encoder 的两阶段方案。

### E28：CE + pair consistency + SCL 单阶段联合训练

状态：已运行，结果失败，已拒绝。

从 `microsoft/deberta-v3-large` 预训练权重开始，全参数联合训练 5 个
epoch：

```text
CE weight = 1.0
pair consistency weight = 0.05
SCL weight = 0.02
NEGATIVE mass penalty weight = 0.0
learning rate = 2e-5
```

为支持联合训练，训练 dataloader 改为 ReversalPairDataset，并在该模式下
跳过按普通样本索引进行的 SCL 队列预填充；队列在训练 batch 中逐渐填充。

最终 Dev 指标：

| System | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| CE-only v3-large + bias -1.2 | **0.846721** | 0.891697 | 0.855596 |
| JPC-BC | 0.845535 | **0.902527** | **0.859206** |
| CE + pair + SCL | 0.818871 | 0.862816 | 0.808664 |

变化相对 JPC-BC：

```text
Weighted F1: -0.026664
SoftCons:    -0.039711
HardCons:    -0.050542
```

结论：

- 三项指标同时明显下降，新模型被 JPC-BC 全面支配；
- 即使 SCL 权重仅为 0.02，仍对全参数表示产生明显破坏；
- SCL 的同标签聚类目标不包含方向反转约束，与 pair consistency 的
  交换关系目标存在冲突；
- SCL 低 loss 不等价于方向一致性或 HardCons 提升；
- 当前 SCL 联合训练路线不得替换 JPC-BC 或 CE-only v3-large 主系统。

后续不建议继续全参数增加 SCL 权重。如果仍需验证 SCL，应改用 LoRA 或
冻结 encoder 的小容量适配，并设置严格停止条件：任何一项官方指标明显
低于 JPC-BC 就立即拒绝。

### E29：Pair-aware SCL 联合训练

状态：已运行，结果只有边际差异，不足以证明 SCL 有实际收益。

为解决普通 SCL 只按标签聚类、不知道反方向配对关系的问题，在
`CE + pair consistency + SCL` 的基础上增加 pair-aware contrastive loss：

```text
普通 SCL：
    同标签样本作为正样本

Pair-aware SCL：
    h_i 与 R(h_j) 作为正样本
    其中 i、j 是同一 reversal pair 的两个方向
    R 是初始化为单位矩阵的可学习线性映射
```

总损失：

```text
CE
+ 0.05 * reversal JSD
+ 0.01 * ordinary SCL
+ 0.02 * pair-aware SCL
+ 0.00 * NEGATIVE mass penalty
```

实现要点：

- pair-group dataloader 下跳过错误的普通样本索引队列预填充；
- 每个 epoch 清空 SCL 队列，出训练 batch 逐渐填充；
- 队列达到最小样本数后启用普通 SCL 和 pair-aware SCL；
- reversal projection 参数加入 optimizer；
- 每个 checkpoint 单独保存 `reversal_projection.pt`；
- 仍使用完整全参数微调、5 epochs 和逐 epoch bias 校准。

该实验用于检验显式加入反向配对正样本后，SCL 是否能与 pair consistency
兼容。只有三项官方指标不被 JPC-BC 全面支配时才保留。

#### E29 实际结果

对 5 个 epoch 分别扫描 `bias=-1.5 ... +1.0`，共得到 130 个
`(epoch, bias)` 候选，其中 9 个位于 Pareto 前沿。

按“最低单项指标最大，再比较 Weighted F1，再选择绝对值更小的 bias”
规则，最终选择：

```text
epoch = 5
bias = -1.3
```

`epoch 5 + bias=-1.4` 的三项分数与 `-1.3` 完全相同；选择 `-1.3`
是因为对 logits 的干预更小。

最终 Dev 指标：

| System | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| CE-only v3-large + bias -1.2 | **0.846721** | 0.891697 | 0.855596 |
| JPC-BC | 0.845535 | **0.902527** | 0.859206 |
| Pair-aware SCL, epoch 5, bias -1.3 | 0.846297 | 0.895307 | **0.862816** |

相对 JPC-BC：

```text
Weighted F1: +0.000762
SoftCons:    -0.007220
HardCons:    +0.003610
```

按 Dev 的 pair 数换算，相对 JPC-BC 的变化约为：

```text
SoftCons: -4 个一致性 pair
HardCons: +2 个双向正确 pair
Weighted F1: 仅约 1 个实例量级
```

结论：

- Pair-aware SCL 相对 JPC-BC 只有 1–2 个样本量级的差异；
- 这些差异不足以支持“SCL 对模型有稳定正向提升”的结论；
- 它没有被 JPC-BC 完全支配，但提升属于边际权衡，而非实质改善；
- HardCons 略高，但 SoftCons 同时下降，说明收益来自局部预测变化；
- 当前不建议把 E29 作为最终主系统，只作为 SCL 消融实验记录；
- 若论文需要宣称 SCL 有效，必须增加随机种子并进行均值、标准差或
  bootstrap 显著性检验。

### E30：共享 encoder 的 gate + relation 两阶段分类

状态：已运行；NEGATIVE_OTHER 改善，但整体指标未超过 CE-only。

模型结构：

```text
共享 DeBERTa-v3-large encoder
├── Gate head：NEGATIVE_OTHER / REVERSIBLE
└── Relation head：BACKWARD / EQUIVALENCE / FORWARD
```

最终 Dev 结果：

```text
bias = -1.5
Weighted F1 = 0.839220
SoftCons    = 0.895307
HardCons    = 0.841155
accuracy    = 0.839394
NEGATIVE precision = 0.663793
NEGATIVE recall    = 0.726415
NEGATIVE F1        = 0.693694
N predicted        = 116
```

与 CE-only 对比：

| Metric | CE-only | Two-stage | Change |
|---|---:|---:|---:|
| Weighted F1 | **0.846721** | 0.839220 | -0.007501 |
| SoftCons | 0.891697 | **0.895307** | +0.003610 |
| HardCons | **0.855596** | 0.841155 | -0.014441 |
| NEGATIVE F1 | 0.652542 | **0.693694** | +0.041152 |

结论：

- 两阶段分解明显提高了 NEGATIVE_OTHER F1；
- N 类预测数更接近真实数量；
- 但可逆样本上的方向分类错误增加，导致整体 F1 和 HardCons 下降；
- gate 的收益没有覆盖级联误判损失；
- 最终 bias 位于扫描边界 `-1.5`，两阶段概率校准仍不稳定；
- 当前模型不能替代 CE-only 或 JPC-BC 主系统。

#### E30 权重保存缺陷

两阶段模型原始 classifier 有 5 个输出：

```text
0 gate NEGATIVE_OTHER
1 gate REVERSIBLE
2 relation BACKWARD_ENTAILMENT
3 relation EQUIVALENCE
4 relation FORWARD_ENTAILMENT
```

此前最终权重导出代码使用了：

```python
classifier_bias[3] += selected_bias
```

这对普通四分类模型正确，但对两阶段模型错误。索引 3 实际是
`EQUIVALENCE` relation logit，而不是 gate NEGATIVE。

Dev 评分文件是基于组合后的四分类 logits 计算的，因此展示的评分本身
有效；但保存的两阶段权重没有正确固化 gate bias。正确做法是：

```python
classifier_bias[0] += selected_bias
```

在修复并重新导出权重之前，E30 的已保存权重不得用于推理或提交。

### E31：DeBERTa-v3-large CE-only 多 seed 集成

状态：已运行；集成结果未超过现有最优单模型，已拒绝。

保留现有 seed 42 CE-only 模型，并按完全相同配置补训 seed 43、44：

```text
model = microsoft/deberta-v3-large
full fine-tuning
CE only
epochs = 5
learning rate = 2e-5
micro batch = 1
gradient accumulation = 16
max length = 128
save each epoch = false
```

为控制 Kaggle 输出体积，seed 43/44 只保存最终 epoch 完整模型。seed 42
使用现有最佳 CE-only checkpoint。

集成方法为等权平均四个类别概率：

```text
p_ensemble = (p_seed42 + p_seed43 + p_seed44) / 3
```

seed 42 模型已经固化 `bias=-1.2`，集成前向其 NEGATIVE logit 加回
`+1.2`，恢复未校准的原始概率。三个模型平均后再统一扫描一次集成 bias。

bias 选择以 Weighted F1 为第一目标，依次使用最低单项指标、HardCons 和
较小绝对值 bias 作为 tie-break。

代码：

```text
starter_kit/run_deberta_v3_large_ce_seeds43_44.sh
starter_kit/evaluate_ensemble.py
```

实际运行后，三 seed 概率集成没有超过当前保存的 seed42 CE-only 最优模型，
因此：

- 不使用集成结果作为最终系统；
- 不继续增加 seed 数量；
- 继续使用 `DiCoNLI-DeBERTaV3L-BC`；
- 三 seed 实验仅保留为稳定性消融记录。

### E32：CE-only + JPC-BC 双模型概率集成

状态：已完成；Weighted F1 明显提升，方向一致性下降。

使用两个现有模型的原始 Dev logits：

```text
A：CE-only DeBERTa-v3-large epoch 4
B：JPC-BC DeBERTa-v3-large epoch 5
```

扫描 CE/JPC 集成权重和 NEGATIVE bias。最终选择：

```text
CE-only weight = 0.5
JPC-BC weight  = 0.5
bias           = +0.1
```

| System | Weighted F1 | SoftCons | HardCons | Accuracy |
|---|---:|---:|---:|---:|
| CE-only + bias -1.2 | 0.846721 | **0.891697** | **0.855596** | 0.846970 |
| CE + JPC ensemble | **0.856711** | 0.873646 | 0.851986 | **0.851515** |
| Difference | **+0.009990** | -0.018051 | -0.003610 | +0.004545 |

样本级变化：

```text
相对 CE-only 改变预测：25 条
从错误改为正确：13 条
从正确改为错误：7 条
其余 5 条改变后仍错误
```

对行进行 5000 次 paired bootstrap：

```text
F1 difference mean = +0.009990
95% interval = [-0.002932, +0.023328]
P(difference > 0) = 0.9344
```

结论：

- 集成对 Weighted F1 的提升明显大于普通随机波动；
- 但 Dev 样本只有 660 条，bootstrap 区间仍跨过 0；
- SoftCons 下降约 1.8 个百分点；
- HardCons 下降约 0.36 个百分点；
- 这符合用户当前“Weighted F1 第一”的系统目标；
- 若最终选择以 F1 为主，应使用双模型概率集成；
- 若强调方向一致性，则继续使用 JPC-BC。

系统名称：

```text
DiCoNLI-DeBERTaV3L-ENS-BC
```

### E33：Auxiliary Gate + Margin Pair Consistency

状态：代码已实现，待运行。

该方案分两个阶段，避免 gate 推理级联，也避免普通 pair loss 干扰已经
正确的分类：

```text
阶段 1：四分类主头 + 辅助 reversible/NEGATIVE gate 头
        gate 只在训练时提供额外监督，最终推理只使用四分类头

阶段 2：从阶段 1 最佳 F1 checkpoint 继续训练
        使用 margin pair consistency，只惩罚明显不一致的 pair
```

最终推理仍输出四个官方类别，不使用 gate 做硬路由。

模型原始输出为：

```text
0-3：四分类主头
4：gate NEGATIVE_OTHER
5：gate REVERSIBLE
```

新参数：

```text
--aux_gate_head
--aux_gate_weight 0.2
--gate_negative_class_weight 1.2
--pair_consistency_margin 0.05
```

阶段 2 的建议配置：

```text
pair consistency weight = 0.05
pair JSD margin = 0.05
learning rate = 5e-6
epochs = 2
SCL = 0
NEGATIVE mass penalty = 0
```

只有阶段 2 同时满足以下条件时才保留：

```text
Weighted F1 相比阶段 1 下降不超过 0.002
SoftCons 或 HardCons 至少一项提高
```

#### E33 实际结果

阶段 1 的辅助 gate 没有提高 Weighted F1。阶段 2 的最佳候选没有满足
“F1 下降不超过 0.002 且一致性有所提高”的条件，最终自动回退到阶段 1。

最终 Dev 指标：

```text
Weighted F1 = 0.842277
SoftCons    = 0.895307
HardCons    = 0.859206
```

与 CE-only 对比：

| Metric | CE-only | AuxGate + margin pair | Change |
|---|---:|---:|---:|
| Weighted F1 | **0.846721** | 0.842277 | -0.004444 |
| SoftCons | 0.891697 | **0.895307** | +0.003610 |
| HardCons | 0.855596 | **0.859206** | +0.003610 |

结论：

- 辅助 gate 的 NEGATIVE 二分类监督没有转化为 F1 提升；
- 两项一致性只小幅提高，但 F1 明显下降；
- 阶段 2 margin pair consistency 被自动拒绝；
- 辅助 gate 路线不能替代 CE-only 或 JPC-BC；
- 当前在单样本 F1 上最有实测收益的仍是 CE-only + JPC-BC 概率集成，
  Dev Weighted F1 为 0.856711。

### E34：Pair-aware 结构解码

状态：已运行，判定为无效结构捷径，已拒绝，禁止用于正式提交。

数据检查结果：

```text
Dev NEGATIVE_OTHER = 106
这些样本全部是 pair_id 单样本组

Dev 可逆样本 = 554
全部位于 pair_id 双向组中
```

因此输入中的 `pair_id` 可以在不使用 gold label 的情况下区分：

```text
pair_id 组大小为 1 -> NEGATIVE_OTHER
pair_id 组大小大于 1 -> REVERSIBLE
```

对于双向可逆组，只使用模型的三个方向标签概率，并联合选择：

```text
两个方向都为 EQUIVALENCE
或者第一方向 FORWARD、第二方向 BACKWARD
或者第一方向 BACKWARD、第二方向 FORWARD
```

通过比较三个联合候选的 log-probability 和进行选择。

Dev 结果：

| Input probabilities | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| CE-only pair-aware decode | 0.927393 | 1.000000 | 0.913357 |
| JPC-BC pair-aware decode | 0.927196 | 1.000000 | 0.913357 |
| CE+JPC pair-aware decode | **0.933125** | **1.000000** | **0.920578** |

该解码方式在 Dev 上把 NEGATIVE_OTHER 的 precision/recall 都提高到 1.0，
同时通过联合解码把 SoftCons 提高到 1.0。

严重问题：

- 该结果主要来自 `pair_id` 组大小，而不是文本语义分类能力；
- 任务指南明确要求模型主要依赖 `text1` 和 `text2`；
- `pair_id` 是分组结构，不应被用来反推标签；
- 依赖“singleton 必为 NEGATIVE_OTHER”的数据构造捷径；
- 不能证明模型真正学会区分 NEGATIVE_OTHER；
- 不应写入论文作为模型性能结果，也不得用于正式 Test 提交。

因此 E34 的全部高分结果作废，只保留为负面的方法学记录。

### E35：NEGATIVE_OTHER 目标比例过采样

状态：代码已实现，待运行。

不再使用统一 class weight，改为在训练 sampler 中提高 NEGATIVE_OTHER
的采样概率。当前训练集：

```text
NEGATIVE_OTHER = 478
其他类别 = 2564
原始占比 = 15.71%
```

目标采样占比：

```text
NEGATIVE_OTHER = 20%
其他类别 = 80%
```

实现会自动计算 NEGATIVE sample weight，取值约为 `1.341`，并使用
`WeightedRandomSampler(replacement=True)`。在 pair-group dataloader 中，
权重按整个 pair group 计算，避免拆散正反向样本。

新增参数：

```text
--negative_sampling_ratio 0.20
```

该实验只改变样本采样频率，不改变 class weight，也不使用 pair_id 推断标签。

#### E35 实际结果

状态：已运行，结果失败，已拒绝。

最终 Dev 指标：

```text
Weighted F1 = 0.836785
SoftCons    = 0.884477
HardCons    = 0.837545
```

与 CE-only 对比：

| Metric | CE-only | NEGATIVE 20% oversampling | Change |
|---|---:|---:|---:|
| Weighted F1 | **0.846721** | 0.836785 | -0.009936 |
| SoftCons | **0.891697** | 0.884477 | -0.007221 |
| HardCons | **0.855596** | 0.837545 | -0.018051 |

结论：

- 三项指标全部低于 CE-only，20% 过采样被 CE-only 全面支配；
- 重复抽取 NEGATIVE_OTHER 造成了明显过拟合；
- 提高 N 类曝光没有转化为整体 F1 提升；
- 不再使用 20% 过采样权重；
- 不再继续扫描 19%、22% 等邻近比例，避免继续在 Dev 上过拟合。

### E36：CE + pair consistency + R-Drop

状态：代码已实现，待 Kaggle 运行。

在 E26 的联合训练基础上加入低权重 R-Drop，用于约束同一输入在两次
dropout 前向中的预测稳定性。Pair consistency 对两次 dropout 前向分别
计算 JSD 后取平均。

```text
Model: microsoft/deberta-v3-large
Training: full-parameter fine-tuning
Epochs: 5
Learning rate: 2e-5
Seed: 42
Pair consistency weight: 0.05
R-Drop alpha: 0.05
SCL: 0
NEGATIVE mass penalty: 0
NEGATIVE class weight: 1.0
```

联合损失：

```text
0.5 * (CE_1 + CE_2)
+ 0.05 * 0.5 * (JSD_pair_1 + JSD_pair_2)
+ 0.05 * symmetric_KL(logits_1, logits_2)
```

其中后两项分别作用于两次 dropout 前向，JSD 在计入总损失时对两次前向
取平均，日志中单独记录 CE、对称 KL 和 JSD。

保留条件：

- 与同 seed 的 CE-only 和 JPC-BC 比较；
- Weighted F1 不下降，或提升幅度超过一个 Dev pair/实例的波动；
- 不得以 SoftCons 单独上升替代 HardCons 和 F1；
- 若被 CE-only 或 JPC-BC 全面支配，则拒绝。

代码：

```text
starter_kit/run_deberta_v3_large_pair_consistency_rdrop.sh
starter_kit/kaggle_cell_deberta_v3_large_jpc_rdrop.py
```

### E37：Pair-loss 严格归因消融

状态：JPC 半边已完成，CE 半边待运行。

目标是在完全相同的 reversal-pair grouped dataloader、seed、epoch 和
无后处理 bias 条件下，只改变 `pair_consistency_weight`。

#### JPC 半边

```text
System: JPC
Checkpoint: epoch 5
bias: 0.0
pair_consistency_weight: 0.05
R-Drop: 0
SCL: 0
```

评测前从原始 JPC-BC 权重中减去已固化的 `NEGATIVE_OTHER bias=+0.3`。

结果：

```text
Weighted F1 = 0.843567528675
SoftCons    = 0.902527075812
HardCons    = 0.859205776173

NEGATIVE precision = 0.639639639640
NEGATIVE recall    = 0.669811320755
NEGATIVE F1        = 0.654377880184
NEGATIVE predicted = 111
```

解释：

- JPC 去掉后处理 bias 后，SoftCons/HardCons 与 bias=+0.3 时相同；
- 但 Weighted F1 从 0.845535 降到 0.843568；
- 说明 `bias=+0.3` 主要改善单样本分类，不改变可逆 pair 的 argmax
  一致性；
- 完成 CE epoch 5 + bias 0 后，才能严格计算 pair loss 的归因差值。

#### CE 半边要求

必须使用相同的 reversal-pair grouped dataloader，仅将
`pair_consistency_weight` 设为 0：

```text
System: CE
Checkpoint: epoch 5
bias: 0.0
pair_consistency_weight: 0
R-Drop: 0
SCL: 0
```

#### CE 半边结果

```text
System: CE
Checkpoint: epoch 5
bias: 0.0
pair_consistency_weight: 0
R-Drop: 0
SCL: 0
Weighted F1 = 0.850925111356
SoftCons    = 0.859205776173
HardCons    = 0.837545126354
NEGATIVE precision = 0.652542372881
NEGATIVE recall    = 0.726415094340
NEGATIVE F1        = 0.687500000000
NEGATIVE predicted = 118
```

#### Pair-loss 严格归因差值

| Metric | CE epoch5 bias0 | JPC epoch5 bias0 | JPC - CE |
|---|---:|---:|---:|
| Weighted F1 | **0.850925** | 0.843568 | **-0.007358** |
| SoftCons | 0.859206 | **0.902527** | **+0.043321** |
| HardCons | 0.837545 | **0.859206** | **+0.021661** |
| NEGATIVE F1 | **0.687500** | 0.654378 | -0.033122 |
| NEGATIVE precision | **0.652542** | 0.639640 | -0.012903 |
| NEGATIVE recall | **0.726415** | 0.669811 | -0.056604 |
| NEGATIVE predicted | 118 | 111 | -7 |

按 277 个可逆 pair 换算，pair loss 约增加 12 个 SoftCons pair 和
6 个 HardCons pair。代价是 Weighted F1 下降约 0.00736，NEGATIVE
recall 下降约 6/106。

结论：

- pair loss 对方向一致性有明确、可复现的正向因果作用；
- 它不是通用 F1 提升器，会牺牲单样本分类，尤其削弱 NEGATIVE recall；
- 不能只报告 JPC 的一致性收益而不报告 F1/NEGATIVE 代价；
- 后续若以 F1 为第一目标，应在 CE 模型上做 NEGATIVE 改进；
- 若以三项指标平衡为目标，CE 与 JPC 仍互不支配。

### E38：Pair-loss 权重敏感性

状态：已完成 seed 42、epoch 5、bias 0 的四点粗粒度敏感性实验。

固定条件：

```text
model = microsoft/deberta-v3-large
full fine-tuning
seed = 42
epoch = 5
bias = 0
same reversal-pair grouped dataloader
R-Drop = 0
SCL = 0
```

| lambda_pair | Weighted F1 | SoftCons | HardCons | NEG F1 | N prec | N recall | N predicted |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | **0.850925** | 0.859206 | 0.837545 | **0.687500** | 0.652542 | **0.726415** | 118 |
| 0.02 | 0.848480 | 0.891697 | 0.855596 | 0.676056 | **0.672897** | 0.679245 | 107 |
| 0.05 | 0.843568 | **0.902527** | **0.859206** | 0.654378 | 0.639640 | 0.669811 | 111 |
| 0.10 | 0.844617 | 0.891697 | 0.851986 | 0.669683 | 0.643478 | 0.698113 | 115 |

Pareto 分析：

- `lambda=0`：F1 最高，一致性最低；
- `lambda=0.02`：比 `0` 的 F1 仅低约 0.00245，但 SoftCons 提高约
  0.03249、HardCons 提高约 0.01805；
- `lambda=0.05`：达到 SoftCons/HardCons 最高点，但 F1 和 NEGATIVE F1
  继续下降；
- `lambda=0.10` 被 `0.02` 在三项指标上全面支配，且曲线非单调，
  不支持继续细扫 `0.06-0.09`；
- 按“最大化三项中的最低单项指标”规则，`lambda=0.02` 为当前最佳：
  最低单项为 Weighted F1 `0.848480`；
- 若以 F1 为唯一优先，仍选择 `lambda=0`；
- 若以方向一致性为优先，选择 `lambda=0.05`。

与当前正式 CE-only 候选（epoch 4、bias -1.2）相比：

| System | Weighted F1 | SoftCons | HardCons |
|---|---:|---:|---:|
| CE-only epoch4/bias -1.2 | 0.846721 | 0.891697 | 0.855596 |
| Pair weight 0.02, epoch5/bias0 | **0.848480** | **0.891697** | **0.855596** |

`lambda=0.02` 在不降低 SoftCons/HardCons 的情况下，将 Weighted F1
提高约 0.001759，是新的平衡候选。但该比较仍只有一个 seed，进入最终
系统前应优先用 seed 43 复验。

限制：

- 目前每个 lambda 只有 seed 42；
- `0.02` 与 `0.05` 的 SoftCons 只差 3 个 pair，HardCons 只差 1 个
  pair，单 seed 下不能断定 `0.05` 的一致性峰值稳定；
- `0.10` 的非单调结果进一步说明需要 seed 重复，而不是继续扫描权重；
- 后续最值得补的是 `lambda=0.02, seed=43`；如果资源允许，再补
  `lambda=0.05, seed=43`。

#### Lambda=0.02 三 seed 稳定性

| Seed | Weighted F1 | SoftCons | HardCons | NEG F1 | N predicted |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.848480 | 0.891697 | 0.855596 | 0.676056 | 107 |
| 43 | 0.829447 | 0.862816 | 0.823105 | 0.642534 | 115 |
| 44 | 0.846785 | 0.880866 | 0.855596 | 0.648889 | 119 |

| Metric | Mean | Sample SD |
|---|---:|---:|
| Weighted F1 | 0.841571 | 0.010533 |
| SoftCons | 0.878460 | 0.014590 |
| HardCons | 0.844765 | 0.018759 |
| NEG F1 | 0.655826 | 0.017805 |

修正结论：

- seed42 的 `lambda=0.02` 结果偏乐观，不能单独作为稳定最优证据；
- seed43 明显退化为 F1 0.829447、SoftCons 0.862816；
- seed44 接近 seed42，但 SoftCons 仍低约 0.01083；
- seed 间的 SoftCons/HardCons 标准差约为 0.0146/0.0188，已经大于
  权重 `0.02` 与 `0.05` 之间在本 seed42 上的部分差异；
- 在补齐配对 seed 的 CE 对照之前，不能宣称 `lambda=0.02` 稳定优于
  CE 或 `lambda=0.05`；
- 后续不应根据 seed42 单点宣称新最优模型。优先方案是同源
  lambda=0.02 三 seed 权重平均（Model Soup），或补齐严格的成对 seed
  CE/JPC 对照。

### E39：Pair-loss 严格成对三 seed 归因

状态：已完成 CE 与 JPC(lambda=0.02) 的 seed 42/43/44 严格配对实验。

所有实验固定：

```text
model = microsoft/deberta-v3-large
full fine-tuning
epoch = 5
bias = 0
same reversal-pair grouped dataloader
R-Drop = 0
SCL = 0
CE pair weight = 0
JPC pair weight = 0.02
```

#### Pair-grouped CE 三 seed

| Seed | Weighted F1 | SoftCons | HardCons | NEG F1 | N predicted |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.850925 | 0.859206 | 0.837545 | 0.687500 | 118 |
| 43 | 0.839805 | 0.891697 | 0.844765 | 0.685714 | 104 |
| 44 | 0.852151 | 0.862816 | 0.833935 | 0.697872 | 129 |

| Metric | Mean | Sample SD |
|---|---:|---:|
| Weighted F1 | 0.847627 | 0.006802 |
| SoftCons | 0.871239 | 0.017808 |
| HardCons | 0.838748 | 0.005515 |
| NEG F1 | 0.690362 | 0.006565 |

#### JPC(lambda=0.02) - CE(lambda=0) 成对差值

| Seed | Delta F1 | Delta SoftCons | Delta HardCons | Delta NEG F1 |
|---:|---:|---:|---:|---:|
| 42 | -0.002446 | +0.032491 | +0.018051 | -0.011444 |
| 43 | -0.010357 | **-0.028881** | **-0.021661** | -0.043180 |
| 44 | -0.005366 | +0.018051 | +0.021661 | -0.048983 |

三 seed 平均差值：

```text
Weighted F1: -0.006056
SoftCons:    +0.007220
HardCons:    +0.006017
NEG F1:      -0.034536
```

结论：

- JPC(lambda=0.02) 在三个 seed 上都降低 Weighted F1 和 NEG F1；
- SoftCons/HardCons 只在 seed 42/44 提高，seed 43 反而明显下降；
- Pair loss 的官方一致性收益不是跨 seed 稳定效应；
- 单 seed 权重曲线不能用于声称 0.02 或 0.05 是稳定最优；
- Pair loss 与训练随机性存在明显交互，后续应先诊断 seed43 的训练
  轨迹或引入一致性损失 warmup/梯度尺度控制；
- 不应继续在 seed42 上细分 pair weight 网格。

### E40：完整 3-seed × 4-weight 消融

状态：已完成。

固定条件：

```text
model = microsoft/deberta-v3-large
full fine-tuning
epoch = 5
bias = 0
same reversal-pair grouped dataloader
R-Drop = 0
SCL = 0
seed = 42/43/44
lambda_pair = 0/0.02/0.05/0.10
```

#### 三 seed 均值

| lambda | Weighted F1 | SoftCons | HardCons | NEG F1 | 最低官方指标 |
|---:|---:|---:|---:|---:|---:|
| 0.00 | **0.847627** | 0.871239 | 0.838748 | **0.690362** | 0.838748 |
| 0.02 | 0.841571 | 0.878460 | **0.844765** | 0.655826 | **0.841571** |
| 0.05 | 0.839945 | **0.883273** | 0.841155 | 0.671713 | 0.839945 |
| 0.10 | 0.835139 | 0.879663 | 0.835138 | 0.663217 | 0.835138 |

#### 相对 lambda=0 的平均成对差值

| lambda | Delta F1 | Delta SoftCons | Delta HardCons | Delta NEG F1 |
|---:|---:|---:|---:|---:|
| 0.02 | -0.006056 | +0.007220 | +0.006017 | -0.034536 |
| 0.05 | -0.007682 | +0.012034 | +0.002407 | -0.018649 |
| 0.10 | -0.012488 | +0.008424 | -0.003610 | -0.027145 |

关键观察：

- 所有非零 pair weight 的平均 Weighted F1 和 NEG F1 都低于 CE；
- `lambda=0.02` 的平均 HardCons 最高，并且在三 seed 均值上取得最大的
  最低官方指标；
- `lambda=0.05` 的平均 SoftCons 最高，但方差很大且平均 HardCons 低于
  `0.02`；
- `lambda=0.10` 的平均 HardCons 已低于 CE，是明显过强设置；
- 单 seed 的成对差值方向不一致：
  - `0.02`：seed42/44 一致性上升，seed43 下降；
  - `0.05`：seed42/43 一致性上升，seed44 下降；
  - `0.10`：seed44 三项官方指标全部显著下降；
- 因此 pair loss 的收益依赖训练随机性，不能宣称某一权重能在所有 seed
  上同时改善 F1 和一致性。

最终消融结论：

```text
若目标是稳定 F1 / NEGATIVE F1：选择 lambda=0
若目标是三 seed 平均最平衡：lambda=0.02
若目标只强调 SoftCons：lambda=0.05
lambda=0.10 不建议作为主候选
```

论文中应把 pair loss 描述为“存在方向一致性与分类性能权衡、并有明显
seed 交互”的方法，而不是无条件涨分模块。后续不应继续细扫权重。

## 15. 论文写作注意事项

可以写：

- 使用 `text1 [SEP] text2` 单序列编码；
- 比较 encoder 全参数微调与 encoder LoRA；
- 报告三项指标而非只报告 F1；
- 讨论 HardCons 与 F1/SoftCons 的权衡；
- 讨论 `NEGATIVE_OTHER` 是异质兜底类别，容易被相关短语误导。

不能写：

- 不能写最终 DeBERTa 实验使用了 Unsloth；
- 不能写 E4 使用了 QLoRA；
- 不能把 trial 0.8372 当作正式 dev 成绩；
- 不能只因为 Weighted F1 较高就声称方向一致性更好；
- 不能声称 DeBERTa LoRA 已全面超过 ModernBERT；
- 不能把缺失的 pooler/classifier 初始化为模型加载错误。
- 不能把 E5 的 NEGATIVE F1=0 归因于类别权重不足；
- 不能继续使用 NEGATIVE weight 1.5 的 E5 adapter。
- 不能把 E6 的 `bias=+0.75` 描述为三项指标总体最优；
- 不能把 dev 上选择的偏置描述为在隐藏 test 上已验证有效。
- 不能把 E7 的低分直接归因于 R-Drop，因为缺少训练 loss 日志；
- 不能使用 E7 的 R-Drop adapter 替代 E4。

