# DiCo-NLI 主要训练代码说明

> 适用范围：当前仓库的 English track starter kit
>
> 整理日期：2026-10-28
>
> 核心入口：`starter_kit/main.py`
>
> 核心训练逻辑：`starter_kit/src/trainer/trainer.py`

## 1. 总体结论

当前项目没有使用 Hugging Face 的 `Trainer`，而是基于 PyTorch 手写了一套训练和评估流程。

代码主干可以概括为：

```text
main.py
  -> 解析命令行参数
  -> 检查参数组合
  -> 构造 params 字典
  -> 创建 Trainer
       -> 固定随机种子
       -> 选择 CPU/GPU
       -> 读取 train/dev/test CSV
       -> 加载 tokenizer 和分类模型
       -> 将文本转成 token
       -> 创建 Dataset 和 DataLoader
       -> 执行 train_loop
            -> 前向计算
            -> 计算交叉熵损失
            -> 反向传播
            -> AdamW 更新参数
            -> 每个 epoch 执行 dev 评估
       -> 在 test 上执行推理
       -> 写 submission CSV
       -> 可选调用官方 scorer
```

重要特点：

- 当前是**全参数微调**，不是 LoRA 或 QLoRA；
- 使用 `AutoModelForSequenceClassification`；
- 输入被拼成 `sentence1 [SEP] sentence2`；
- AdamW 更新模型全部参数；
- 使用线性 warmup 和线性学习率衰减；
- dev/test 通过 `argmax(logits)` 产生预测；
- 每个 epoch 都可以在 dev 上评估；
- 官方 SoftCons 和 HardCons 由评分模块计算，不在训练损失中。

## 2. 文件分工

| 文件 | 作用 |
|---|---|
| `starter_kit/main.py` | 命令行入口、参数检查、普通训练或 Optuna 调度 |
| `starter_kit/src/trainer/trainer.py` | 模型装配、训练、验证、测试和提交文件写出 |
| `starter_kit/src/trainer/helpers/data_reader.py` | 读取 CSV、清理文本、编码标签 |
| `starter_kit/src/trainer/helpers/model.py` | tokenizer、预训练模型、前向传播和保存 |
| `starter_kit/src/trainer/helpers/dataset_generator.py` | PyTorch Dataset 和 batch 拼接 |
| `starter_kit/src/trainer/helpers/evaluation.py` | 普通分类指标和混淆矩阵 |
| `evaluation_functions/` | 官方 Weighted F1、SoftCons、HardCons 评分 |

## 3. 程序入口和参数

入口位于 `starter_kit/main.py`。

主要命令行参数包括：

```text
model_path
tokenizer_path

train_path
dev_path
test_path

do_train
do_dev
do_test

seed
max_length
dropout
warmup_pcrt
lr
batch_size
wd
num_epochs

save_path
epoch_to_stop
results_dir
reference_path
```

布尔参数使用 `argparse.BooleanOptionalAction`，因此可以写成：

```text
--do_train / --no-do_train
--do_dev   / --no-do_dev
--do_test  / --no-do_test
```

程序会检查：

- 启用训练时必须提供训练文件；
- 启用 dev 时必须提供 dev 文件；
- 启用 test 时必须提供 test 文件；
- 至少启用训练或测试；
- 普通训练必须指定优化参数；
- batch size 必须在 8 到 64 之间；
- batch size 必须是 8 的倍数；
- dropout 必须在 0 到 0.5；
- warmup 比例必须在 0 到 0.1；
- Optuna 模式不能指定最终测试集。

所有参数最后进入 `params` 字典，并传给 `Trainer`。

普通训练最终执行：

```python
Trainer(params=params)
```

这里要特别注意：**训练不是之后单独启动的，而是在 `Trainer` 构造函数内部直接执行。**

这一行会依次完成：

1. 初始化模型；
2. 读取数据；
3. 创建 DataLoader；
4. 开始训练；
5. 每个 epoch 后执行 dev；
6. 训练结束后执行 test；
7. 写出预测文件。

## 4. Optuna 路径

如果启用 `--is_optuna_trial`，`main.py` 会创建 Optuna study。

每个 trial 会采样：

```text
batch_size
num_epochs
lr
wd
dropout
warmup_pcrt
```

然后创建新的 `Trainer`。

当前 Optuna 的目标只有：

```python
score = trainer.evaluation_loop(
    partition="dev",
    print_results=False,
)["f1_weighted"]
```

这意味着超参数搜索只优化 Weighted F1，没有直接优化 SoftCons 或 HardCons。

## 5. 数据读取

数据读取逻辑位于：

```text
starter_kit/src/trainer/helpers/data_reader.py
```

必须读取：

```text
instance_id
text1
text2
```

训练和验证文件还包含：

```text
label
```

reference 文件还可能包含：

```text
pair_id
reverse_pair_id
```

每个文本会经过：

```python
re.sub(r"\s+", " ", sentence).strip()
```

也就是压缩连续空白并删除首尾空白。

标签通过全局 `LabelEncoder` 转换。

`read_transform_dico()` 返回：

```python
instance_ids, X, y
```

其中：

```text
instance_ids: 每条数据的唯一 ID
X:            形状为 (N, 2) 的文本数组
y:            整数标签或 None
```

`X` 的两列分别为：

```text
X[:, 0] = text1
X[:, 1] = text2
```

## 6. 模型初始化

模型封装位于：

```text
starter_kit/src/trainer/helpers/model.py
```

首先加载配置：

```python
self.config = AutoConfig.from_pretrained(model_path)
```

随后根据模型支持的字段设置 dropout。

代码会依次检查：

```text
classifier_dropout
pooler_dropout
classifier_dropout_prob
```

如果都找不到，会打印警告。

分类类别数固定为 4：

```python
self.config.num_labels = 4
```

加载 tokenizer：

```python
self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
```

如果没有 padding token，代码会增加 `[PAD]` 并扩容 embedding。

加载分类模型：

```python
self.model = AutoModelForSequenceClassification.from_pretrained(
    pretrained_model_name_or_path=model_path,
    config=self.config,
)
```

模型包含：

1. 预训练 backbone；
2. 四分类输出头。

当前没有：

- LoRA adapter；
- 4-bit/8-bit 量化；
- Unsloth；
- 混合精度。

模型随后整体移动到设备：

```python
self.model.to(device)
```

因此这是完整的全参数微调。

## 7. 文本 tokenization

当前输入被拼成：

```text
text1 [SEP] text2
```

代码优先使用 tokenizer 自带的 `sep_token`：

```python
separator = self.tokenizer.sep_token or "[SEP]"

combined_texts = [
    f"{first} {separator} {second}"
    for first, second in zip(texts_first, texts_second)
]
```

实际 tokenizer 调用：

```python
encs = self.tokenizer(
    combined_texts,
    padding="max_length",
    truncation=True,
    return_tensors="pt",
    max_length=self.max_length,
)
```

配置含义：

- `padding="max_length"`：所有样本补到固定长度；
- `truncation=True`：超长文本截断；
- `return_tensors="pt"`：输出 PyTorch tensor；
- `max_length`：命令行指定长度。

由于现在是单文本输入：

- SEP 用于分隔两个短语；
- 文本顺序仍表达方向；
- `token_type_ids` 通常全部为 0；
- 模型不能依靠双句 segment embedding 区分两部分。

所有 train/dev/test 文本都会在训练开始前一次性 tokenization。

## 8. Dataset 和 DataLoader

Dataset 位于：

```text
starter_kit/src/trainer/helpers/dataset_generator.py
```

单个样本包含：

```python
{
    "id": instance_id,
    "input_ids": input_ids,
    "attention_mask": attention_mask,
    "labels": label,
}
```

标签会被显式转换为 `int64`：

```python
item["labels"] = torch.from_numpy(self.labels[idx]).long()
```

这是因为 PyTorch 交叉熵要求类别标签为 `LongTensor`。

`collate_fn` 会把多个样本堆叠成一个 batch：

```text
input_ids:      batch_size × max_length
attention_mask: batch_size × max_length
labels:         batch_size × 1
```

张量随后移动到 GPU。

训练集使用：

```python
RandomSampler(...)
```

dev/test 使用：

```python
SequentialSampler(...)
```

因此：

- train 每个 epoch 随机打乱；
- dev/test 按 CSV 原始顺序预测；
- `num_workers=0`，数据加载在主进程进行。

## 9. Trainer 初始化

`Trainer.__init__()` 是整套流程的装配中心。

### 9.1 设置默认参数

```python
self.params.setdefault("optuna", None)
self.params.setdefault("results_dir", "results")
self.params.setdefault("reference_path", None)
```

### 9.2 固定随机种子

代码会设置：

```text
Python random
NumPy
PyTorch CPU
PyTorch CUDA
Transformers
```

同时启用确定性算法：

```python
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
```

确定性模式有利于复现，但可能：

- 降低训练速度；
- 增加显存；
- 与某些自定义 GPU kernel 不兼容。

### 9.3 选择设备

```python
cuda = torch.cuda.is_available()
device = torch.device("cuda" if cuda else "cpu")
```

如果 CUDA 可用，会打印 GPU 数量、当前设备编号和 GPU 名称。

### 9.4 读取数据集

只有对应开关开启时才读取文件：

```python
if params["do_train"]:
    load train data

if params["do_dev"]:
    load dev data

if params["do_test"]:
    load test data
```

### 9.5 创建模型

```python
self.params["num_labels"] = len(self.labels)
self.model = Model(params=self.params)
self.model.to(device)
```

### 9.6 创建 Dataset 和 DataLoader

每个数据 split 都按以下顺序处理：

```text
tokenization
-> NLIDataset
-> DataLoader
```

### 9.7 启动训练和测试

构造函数最后执行：

```python
if params["do_train"]:
    self.train_loop()

if params["do_test"]:
    self.evaluation_loop(
        partition="test",
        print_results=True,
    )
```

因此，`Trainer(params=params)` 会实际开始训练，而不仅是初始化对象。

## 10. 核心训练循环

训练逻辑位于 `Trainer.train_loop()`。

### 10.1 优化器

```python
optimizer = torch.optim.AdamW(
    params=self.model.parameters(),
    lr=lr,
    weight_decay=weight_decay,
    betas=(0.9, 0.999),
    eps=1e-6,
)
```

关键点：

```python
params=self.model.parameters()
```

这会更新模型全部参数，包括：

- 预训练 backbone；
- pooling 层；
- 四分类输出头。

### 10.2 warmup 和 scheduler

每个 epoch 的 batch 数：

```python
steps_per_epoch = len(train_dataloader)
```

总训练步数：

```python
total_steps = steps_per_epoch * num_epochs
```

warmup 步数：

```python
warmup_steps = int(total_steps * warmup_pcrt)
```

学习率调度器：

```python
scheduler = transformers.get_linear_schedule_with_warmup(
    optimizer=optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps,
)
```

学习率变化大致为：

```text
0 -> 指定学习率：线性 warmup
指定学习率 -> 0：线性衰减
```

### 10.3 epoch 循环

```python
for epoch in range(num_epochs):
    self.model.train()
    epoch_loss = 0.0

    for batch in train_dataloader:
        ...
```

`self.model.train()` 会启用 dropout 等训练行为。

### 10.4 单个 batch

核心顺序：

```python
optimizer.zero_grad()

outputs = self.model.forward(batch, self.device)
loss = outputs.loss

loss.backward()

torch.nn.utils.clip_grad_norm_(
    self.model.parameters(),
    max_norm=1.0,
)

optimizer.step()
scheduler.step()
```

逐行解释：

1. `zero_grad()`：清空上一个 batch 的梯度；
2. `forward()`：产生四分类 logits；
3. `outputs.loss`：交叉熵损失；
4. `backward()`：计算全部参数梯度；
5. `clip_grad_norm_()`：把总梯度范数限制到 1.0；
6. `optimizer.step()`：AdamW 更新参数；
7. `scheduler.step()`：更新学习率。

### 10.5 loss 从哪来

`Model.forward()` 会把标签继续传给 Hugging Face 模型：

```python
inputs["labels"] = batch["labels"].to(device)
outputs = self.model(**inputs)
```

`AutoModelForSequenceClassification` 收到 `labels` 后会自动执行交叉熵：

```text
CrossEntropyLoss(logits, labels)
```

因此外层训练循环不需要显式创建 `CrossEntropyLoss`。

### 10.6 epoch 平均 loss

每个 batch 的 loss 被累加：

```python
epoch_loss += loss.item()
```

epoch 结束后：

```python
avg_loss = epoch_loss / len(train_dataloader)
```

这是 batch 平均 loss，不是严格按每条样本数加权的 loss。

### 10.7 每个 epoch 的 dev 评估

每个 epoch 后，如果开启 dev：

```python
results = self.evaluation_loop(
    partition="dev",
    print_results=True,
)
```

普通训练中，每个 epoch 会生成一组 dev 预测和官方评分文件。

如果使用 Optuna：

```python
trial.report(
    results["f1_weighted"],
    step=epoch + 1,
)

if trial.should_prune():
    raise optuna.TrialPruned()
```

当前 Optuna 只看 `f1_weighted`。

## 11. 验证和测试推理

推理逻辑位于 `Trainer.evaluation_loop()`。

### 11.1 切换到推理模式

```python
self.model.eval()
```

然后用 `torch.no_grad()` 禁止构建反向图：

```python
with torch.no_grad():
    ...
```

### 11.2 产生预测

```python
outputs = self.model.forward(batch, self.device)
logits = outputs.logits
preds = torch.argmax(logits, dim=-1)
```

例如：

```text
logits = [0.2, 1.8, 0.4, 1.1]
```

`argmax` 会选择索引 1。

### 11.3 收集信息

代码分别记录：

```text
ids:    每个实例的 instance_id
preds:  每个实例的预测整数
labels: 每个实例的 gold 整数，若有标签
```

`instance_id` 决定最终提交文件能否和评价集正确对应。

## 12. 普通分类指标

如果评价文件有标签，执行：

```python
results = evaluate(
    y_true=labels,
    y_pred=preds,
    num_labels=len(self.labels),
)
```

通常计算：

- Accuracy；
- F1-macro；
- F1-weighted；
- 每个标签的 precision、recall、F1；
- confusion matrix。

这一部分只评价单个有序实例。

## 13. 写出预测文件

预测整数先还原成标签字符串：

```python
decoded_preds = label_encoder.inverse_transform(
    np.array(preds).ravel()
)
```

文件写入结果目录：

```text
results/
  predictions_dev_<timestamp>.csv
  predictions_test_<timestamp>.csv
```

格式必须为：

```csv
instance_id,label
```

每行表示：

```text
一个有序实例 -> 一个四分类标签
```

不能额外加入概率、解释或其他列。

## 14. 官方 DiCo-NLI 评分

如果提供 `--reference_path`，代码会调用：

```python
from evaluation_functions import score_files

report = score_files(
    reference_path=reference_path,
    prediction_path=prediction_path,
    output_dir=output_dir,
)
```

官方评分文件通常写到：

```text
<prediction_stem>_official_scores/
```

包括：

```text
scores.json
scores.txt
```

### 14.1 Weighted F1

评价单位：

```text
单个有序实例
```

包括全部四种标签，包括 `NEGATIVE_OTHER`。

### 14.2 SoftCons

评价单位：

```text
可逆 source pair
```

只检查两个方向预测是否互相对应，不检查分类是否正确。

### 14.3 HardCons

评价单位：

```text
可逆 source pair
```

要求两个方向都分类正确。

因此：

```text
高 Weighted F1
```

不能自动推导：

```text
高 HardCons
```

如果大量 pair 都只错一个方向，单实例指标可能仍然不错，但完整 pair 会大量失败。


