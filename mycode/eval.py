import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="评估预测结果的准确率")
    parser.add_argument(
        "--gold_path",
        type=str,
        required=True,
        help="带真值标签的 TSV 文件路径（例如拆分后的 train_dev.tsv）",
    )
    parser.add_argument(
        "--pred_path",
        type=str,
        default="./prediction_result/result.tsv",
        help="预测结果 TSV 文件路径（默认使用 prediction_result/result.tsv）",
    )
    return parser.parse_args()


def load_labels_with_pairs(path, has_label=True):
    """
    读取 TSV 文件，返回 [(q1, q2, label), ...]
    - has_label=True: 文件格式为 q1 \\t q2 \\t label
    - has_label=False: 文件格式为 q1 \\t q2 \\t pred_label（但这里只校验前两列）
    """
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if has_label and len(parts) < 3:
                continue
            if not has_label and len(parts) < 3:
                continue
            q1 = parts[0]
            q2 = parts[1]
            label = int(parts[2])
            data.append((q1, q2, label))
    return data


def main():
    args = parse_args()

    # 读取带真值的开发集（例如 train_dev.tsv）
    gold_data = load_labels_with_pairs(args.gold_path, has_label=True)

    # 读取预测结果（假设已经对每一行添加了预测标签）
    pred_data = load_labels_with_pairs(args.pred_path, has_label=True)

    if len(gold_data) != len(pred_data):
        print(f"警告：真值样本数({len(gold_data)}) 与 预测样本数({len(pred_data)}) 不一致，将按最小长度对齐计算。")

    n = min(len(gold_data), len(pred_data))
    correct = 0

    for i in range(n):
        g_q1, g_q2, g_label = gold_data[i]
        p_q1, p_q2, p_label = pred_data[i]

        # 简单校验：query-pair 是否一致（如果不一致，只按照位置对齐）
        if g_q1 != p_q1 or g_q2 != p_q2:
            # 你也可以在这里选择直接报错，这里仅打印一次提示
            if i == 0:
                print("注意：发现真值文件与预测文件的 query-pair 不完全一致，将按行号对齐计算准确率。")

        if g_label == p_label:
            correct += 1

    acc = correct / n if n > 0 else 0.0
    print(f"样本数: {n}")
    print(f"预测正确: {correct}")
    print(f"准确率: {acc:.4f}")


if __name__ == "__main__":
    main()


