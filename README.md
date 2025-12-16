## OPPO Breeno 语义匹配项目使用指南

### 📋 项目概述

本项目对应阿里云天池 OPPO Breeno 语义匹配赛题，任务是：**根据脱敏后的短文本 query-pair（整数 ID 序列），预测它们是否语义匹配（0/1）**。  
当前项目实现了：
- **训练**：基于脱敏 ID 序列的双塔 BERT + 交叉注意力模型，在 GPU（CUDA）上训练；
- **预测**：对官方无标签测试集或自定义 TSV 文件进行批量预测；
- **验证 / 评估**：支持对带真值的 dev 集进行预测并计算准确率；
- **比赛提交**：自动生成符合天池要求的“每行一个概率”的提交文件并打包。

---

## 🏗️ 项目整体结构与职责

```text
oppoai/
├── mycode/                          # 核心代码
│   ├── train/                       # 训练相关代码
│   │   ├── model.py                # 语义匹配模型（双塔 BERT + 交叉注意力）
│   │   ├── preprocess.py           # 数据集类（TSV -> ID 序列 -> BERT 输入）
│   │   └── train.py                # 训练主程序（含 tqdm 进度条、CUDA 训练）
│   ├── test/                        # 测试 / 预测相关代码
│   │   └── predict.py              # 预测主程序（加载保存的模型 + 词表）
│   ├── eval.py                     # 评估脚本（带标签 dev 集的准确率计算）
│   ├── utils.py                    # 工具函数（随机种子、日志、词汇表保存/加载）
│   ├── train.sh                    # 训练脚本（调用 train.py，默认使用 CUDA）
│   └── test.sh                     # 预测脚本（调用 predict.py，默认使用 CUDA，并生成提交文件）
├── tcdata/
│   └── oppo_breeno_round1_data/    # 官方提供的数据（已脱敏为 ID 序列）
│       ├── train.tsv               # 训练数据：id_seq_q1 \t id_seq_q2 \t label
│       ├── testB.tsv               # 无标签测试数据：id_seq_q1 \t id_seq_q2
│       └── ...                     # 其他备份 / 历史数据文件
├── user_data/
│   ├── model_data/                 # 模型与词表保存目录
│   │   ├── semantic_match_model.pt # 训练好的模型 checkpoint（字典）
│   │   └── vocab.pt                # 词汇表（整数 ID -> 词表下标）
│   └── tmp_data/
│       └── training.log            # 训练日志（含 tqdm 文本输出）
├── prediction_result/
│   ├── result.tsv                  # 调试用：输入行 + 0/1 预测标签
│   └── submission.txt              # 比赛提交用：每行一个 0~1 概率
├── requirements.txt                # Python 依赖
└── README.md                       # 项目说明（简要）
```

---

## 🔧 技术与数据架构

### 模型架构（`mycode/train/model.py`）

- **双塔 BERT 结构**：
  - `bert_q1`：编码 query1；
  - `bert_q2`：编码 query2；
  - 使用自定义 `BertConfig`（`vocab_size` 为词表大小，`hidden_size` / 层数 / 头数可配置）。
- **交叉注意力**：
  - 以 q1 的 `[CLS]` 向量作为 query，以 q2 的序列输出为 key/value 做 `MultiheadAttention`。
- **特征融合与分类**：
  - 拼接：`[cls_q1, cls_q2, |cls_q1 - cls_q2|, cross_feature]`；
  - 通过两层全连接 + `Sigmoid` 输出匹配概率。

### 数据格式（脱敏 ID 序列）

- **训练数据（`train.tsv`）**  
  每行：  
  `id_seq_q1 \t id_seq_q2 \t label`  
  - 例：`1 2 3 4 5\t8 9 10 4 11\t0`
  - label：`1` 表示语义匹配，`0` 表示不匹配。

- **测试数据（`testB.tsv` 或自定义）**  
  每行：  
  `id_seq_q1 \t id_seq_q2`  
  - 例：`12 23 4160 276\t29 23 169 1495`

### 数据预处理（`mycode/train/preprocess.py`）

- **`SemanticMatchDataset`**：
  - 从 TSV 读取行，解析为 `(q1_ids, q2_ids, label)`；
  - 构建词表 `vocab`（包含 `[PAD]`、`[UNK]`、`[CLS]`、`[SEP]`）；
  - 将原始整数 ID 映射到 `vocab` 下标（超出词表的映射到 `[UNK]`）；
  - 构造 BERT 输入：
    - `[CLS] + token_ids + [SEP]`，截断 / 填充到 `max_len`；
    - 生成 `attention_mask`（非 PAD = 1，PAD = 0）。

---

## 🚀 从 0 开始使用项目（训练 / 预测 / 评估 / 提交）

### 第一步：环境准备

1. **进入项目根目录**

```bash
cd /home/ubuntu/oppoai
```

2. **安装 Python 依赖**

```bash
pip install -r requirements.txt
```

`requirements.txt` 包含：
- `torch>=1.9.0`
- `transformers>=4.10.0`
- `numpy>=1.21.0`
- `tqdm>=4.65.0`

3. **确认数据存在**

- `tcdata/oppo_breeno_round1_data/train.tsv`  （训练数据，带标签）
- `tcdata/oppo_breeno_round1_data/testB.tsv`  （无标签测试数据）

---

## ⚙️ 训练：在 GPU（CUDA）上训练模型

### 推荐方式：使用脚本 `mycode/train.sh`

```bash
cd /home/ubuntu/oppoai
bash mycode/train.sh
```

脚本核心命令：

```bash
python3 -m mycode.train.train \
    --data_dir ./tcdata/oppo_breeno_round1_data \
    --model_dir ./user_data/model_data \
    --max_len 128 \
    --batch_size 64 \
    --num_epochs 5 \
    --lr 2e-5 \
    --hidden_size 256 \
    --num_layers 4 \
    --num_heads 4 \
    --device cuda \
    2>&1 | tee ./user_data/tmp_data/training.log
```

### 关键训练参数说明

- **数据与模型路径相关**
  - `--data_dir`：训练数据目录（默认 `./tcdata/oppo_breeno_round1_data`）；
  - `--model_dir`：模型与词表保存目录（默认 `./user_data/model_data`）。
- **模型与训练超参**
  - `--max_len`：最大序列长度（含 `[CLS]`、`[SEP]`）；
  - `--batch_size`：批次大小；
  - `--num_epochs`：训练轮数（脚本中默认 5，可自行修改）；
  - `--lr`：学习率；
  - `--hidden_size`：BERT 隐藏维度；
  - `--num_layers`：Transformer 层数；
  - `--num_heads`：注意力头数；
  - `--device`：训练设备（当前默认 `cuda`；如需 CPU，可改为 `cpu`）。

### 训练输出

- **模型与词表**
  - `user_data/model_data/semantic_match_model.pt`
    - 内含：`model_state_dict`、`vocab_size`、`hidden_size`、`num_layers`、`num_heads`；
  - `user_data/model_data/vocab.pt`
    - 词表字典，用于预测阶段保持索引一致。
- **训练日志**
  - `user_data/tmp_data/training.log`
  - 终端中会实时看到 **tqdm 进度条**，显示每个 epoch 的训练进度、loss、acc。

---

## 🔮 预测：对测试 / 任意 TSV 文件生成标签与比赛提交文件

### 使用脚本 `mycode/test.sh`

默认对官方 `testB.tsv` 进行预测，并生成两类结果文件：

```bash
cd /home/ubuntu/oppoai
bash mycode/test.sh
```

脚本核心命令：

```bash
python3 -m mycode.test.predict \
    --test_path ./tcdata/oppo_breeno_round1_data/testB.tsv \
    --model_dir ./user_data/model_data \
    --result_path ./prediction_result/result.tsv \
    --prob_path ./prediction_result/submission.txt \
    --max_len 128 \
    --batch_size 64 \
    --threshold 0.5 \
    --device cuda
```

### 预测参数说明

- **路径相关**
  - `--test_path`：测试数据 TSV 路径（两列：`id_seq_q1\tid_seq_q2`）；
  - `--model_dir`：训练阶段保存模型与词表的目录；
  - `--result_path`：调试用结果文件路径（输入 + 0/1 标签）；
  - `--prob_path`：比赛提交文件路径（只包含概率，每行一个浮点数）。
- **推理相关**
  - `--max_len`：最大序列长度（需与训练时一致或至少不小于训练配置）；
  - `--batch_size`：推理批次大小；
  - `--threshold`：分类阈值（预测概率 > threshold 视为 1，用于 0/1 标签文件）；
  - `--device`：推理设备（默认 `cuda`）。

### 预测输出格式

1. **调试结果（`prediction_result/result.tsv`）**

   每行格式：
   ```text
   id_seq_q1 \t id_seq_q2 \t pred_label
   ```
   其中 `pred_label` ∈ {0, 1}，便于你与带真值的 dev 集对比、调试。

2. **比赛提交文件（`prediction_result/submission.txt`）**

   每行是一个 0~1 之间的浮点数，表示对应行 query-pair 的语义匹配概率，格式示例：
   ```text
   0.001234
   0.987650
   0.532100
   ```
   行数与测试集行数一一对应，满足赛题“每行为一个预测值，是 0 与 1 之间的一个浮点数”的要求。

---

## ✅ 验证与评估：在带标签 dev 集上计算准确率

为了在本地调参 / 验证模型，可以从官方 `train.tsv` 中划一部分作为 dev 集：

### 1. 划分训练集 / 开发集（示例）

```bash
cd /home/ubuntu/oppoai/tcdata/oppo_breeno_round1_data
head -90000 train.tsv > train_train.tsv   # 用于训练
tail -10000 train.tsv > train_dev.tsv     # 用于验证 / 评估
```

然后：
- 修改 `mycode/train/train.py` 中的训练路径，或通过参数改为使用 `train_train.tsv`；
- 修改 `mycode/test.sh` 中的 `TEST_DATA` 为 `train_dev.tsv`，用来预测。

### 2. 使用 `eval.py` 计算准确率

当 `prediction_result/result.tsv` 是对 `train_dev.tsv` 的预测结果时，可以运行：

```bash
cd /home/ubuntu/oppoai
python -m mycode.eval \
  --gold_path ./tcdata/oppo_breeno_round1_data/train_dev.tsv \
  --pred_path ./prediction_result/result.tsv
```

脚本会输出：

- 样本数；
- 预测正确个数；
- **准确率**（0～1，保留 4 位小数）。

---

## 🔍 代码关键组件说明（按模块）

### 1. `mycode/train/preprocess.py`

- **`SemanticMatchDataset`**
  - 读取 TSV 行，解析为 `(q1_ids, q2_ids, label)`；
  - 构建词表 `vocab`（包含 `[PAD]`、`[UNK]`、`[CLS]`、`[SEP]`）；
  - 将原始整数 ID 映射到 `vocab` 下标；
  - 加入 `[CLS]` / `[SEP]`，截断 / 填充到 `max_len`；
  - 生成 `attention_mask`（非 PAD = 1，PAD = 0）。

### 2. `mycode/train/model.py`

- **`SemanticMatchModel`**
  - 双塔 BERT：`bert_q1`、`bert_q2`；
  - 交叉注意力层：`nn.MultiheadAttention`；
  - 拼接 q1/q2 的 `[CLS]` 表示、差分特征和交互特征；
  - 通过全连接网络输出匹配概率（`Sigmoid`）。

### 3. `mycode/train/train.py`

- 参数解析（含 `--device` 指定 CUDA/CPU）；
- 构建数据集 / DataLoader；
- 初始化模型 / 优化器 / 学习率调度器；
- 使用 **tqdm** 展示 epoch 内 batch 进度、loss、acc；
- 完成训练后保存 checkpoint 与词表。

### 4. `mycode/test/predict.py`

- 加载词表 `vocab.pt`；
- 用 `SemanticMatchDataset` 读取测试 TSV，并与训练时词表保持一致；
- 从 checkpoint 中恢复模型结构与参数；
- 批量预测、收集概率与 0/1 标签；
- 写出：
  - 调试用 `result.tsv`（输入 + 0/1 标签）；
  - 提交用 `submission.txt`（每行一个概率）。

### 5. `mycode/eval.py`

- 读取带真值的 TSV（如 `train_dev.tsv`）；
- 读取预测结果 TSV（`result.tsv`）；
- 按行对齐比较 label，输出准确率。

---

## ⚠️ 常见问题与注意事项

- **设备相关**
  - 默认使用 `cuda` 训练 / 推理，如无 GPU，请将脚本或命令中的 `--device cuda` 改为 `cpu`。
- **数据与词表一致性**
  - 预测必须使用训练阶段生成的 `vocab.pt` 与 `semantic_match_model.pt`，两者来自同一轮训练；
  - 更换数据或重新训练后，应重新预测。
- **路径与工作目录**
  - 所有脚本均假设在项目根目录运行：`cd /home/ubuntu/oppoai`；
  - 脚本内部使用相对路径（如 `./tcdata/...`、`./user_data/...`）。
- **数据格式**
  - TSV 文件使用 **`\t` 分隔**；
  - 训练数据必须为：`id_seq_q1\tid_seq_q2\tlabel`；
  - 测试数据：`id_seq_q1\tid_seq_q2`。
- **提交文件格式**
  - 比赛要求的提交文件为“纯文本，每行一个 0~1 浮点数，与测试集行数一致”；
  - 本项目已在 `test.sh` 中将该文件固定为 `prediction_result/submission.txt`。

---

## 🎯 推荐使用流程总结

1. **安装依赖**：`pip install -r requirements.txt`  
2. **训练模型**：`bash mycode/train.sh`（默认用 CUDA）  
3. **对官方测试集预测并生成提交文件**：`bash mycode/test.sh`  
   - 调试文件：`prediction_result/result.tsv`  
   - 提交文件：`prediction_result/submission.txt`  
4. **打包提交**（天池要求 zip 包只包含一个结果文件）：
   ```bash
   cd /home/ubuntu/oppoai/prediction_result
   zip submission.zip submission.txt
   ```
   然后在平台上上传 `submission.zip`。  
5. **本地验证 / 调参（可选）**：
   - 从 `train.tsv` 划分 dev 集；
   - 对 dev 集预测后，使用 `python -m mycode.eval` 计算准确率。


