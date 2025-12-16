#!/bin/bash

# 设置路径
DATA_DIR="./tcdata/oppo_breeno_round1_data"
MODEL_DIR="./user_data/model_data"
LOG_DIR="./user_data/tmp_data"

# 创建目录
mkdir -p $MODEL_DIR
mkdir -p $LOG_DIR

# 训练参数设置
MAX_LEN=128
BATCH_SIZE=64
EPOCHS=5
LEARNING_RATE=2e-5
HIDDEN_SIZE=256

# 启动训练
echo "开始训练模型..."
python3 -m mycode.train.train \
    --data_dir $DATA_DIR \
    --model_dir $MODEL_DIR \
    --max_len $MAX_LEN \
    --batch_size $BATCH_SIZE \
    --num_epochs $EPOCHS \
    --lr $LEARNING_RATE \
    --hidden_size $HIDDEN_SIZE \
    --num_layers 4 \
    --num_heads 4 \
    --device cuda \
    2>&1 | tee $LOG_DIR/training.log

echo "训练完成! 模型保存在: $MODEL_DIR"