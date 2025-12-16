#!/bin/bash

# 设置路径
TEST_DATA="./tcdata/oppo_breeno_round1_data/testB.tsv"
MODEL_DIR="./user_data/model_data"
RESULT_DIR="./prediction_result"
RESULT_FILE="$RESULT_DIR/result.tsv"

# 创建结果目录
mkdir -p $RESULT_DIR

# 预测参数设置
MAX_LEN=128
BATCH_SIZE=64
THRESHOLD=0.5

# 启动预测
echo "开始预测..."
python3 -m mycode.test.predict \
    --test_path $TEST_DATA \
    --model_dir $MODEL_DIR \
    --result_path $RESULT_FILE \
    --prob_path $RESULT_DIR/submission.txt \
    --max_len $MAX_LEN \
    --batch_size $BATCH_SIZE \
    --threshold $THRESHOLD \
    --device cuda

echo "预测完成! 结果保存在: $RESULT_FILE"