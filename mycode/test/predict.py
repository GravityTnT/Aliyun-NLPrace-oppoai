import os
import argparse
import torch
from torch.utils.data import DataLoader
from collections import defaultdict
from ..train.preprocess import SemanticMatchDataset
from ..train.model import SemanticMatchModel
from ..utils import load_vocab

# 解析命令行参数
parser = argparse.ArgumentParser(description='OPPO Breeno语义匹配预测')
parser.add_argument('--test_path', type=str, required=True, help='测试数据路径')
parser.add_argument('--model_dir', type=str, required=True, help='模型和词汇表目录')
parser.add_argument('--max_len', type=int, default=128, help='最大序列长度')
parser.add_argument('--batch_size', type=int, default=64, help='批次大小')
parser.add_argument('--result_path', type=str, required=True, help='预测结果保存路径（带输入与0/1标签，用于调试）')
parser.add_argument('--prob_path', type=str, default=None, help='提交用概率结果文件路径（每行一个0-1之间的浮点数）')
parser.add_argument('--threshold', type=float, default=0.5, help='分类阈值（用于生成0/1标签）')
parser.add_argument('--device', type=str, default='cuda', help='推理设备，例：cuda 或 cpu')
args = parser.parse_args()


def main():
    # 加载词汇表
    vocab_path = os.path.join(args.model_dir, 'vocab.pt')
    vocab = load_vocab(vocab_path)

    # 加载测试数据（注意：测试数据没有标签）
    test_dataset = SemanticMatchDataset(args.test_path, args.max_len, vocab=vocab)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4
    )

    # 设备设置（默认使用cuda）
    device = torch.device(args.device)

    # 加载模型权重（包含模型参数配置）
    model_path = os.path.join(args.model_dir, 'semantic_match_model.pt')
    checkpoint = torch.load(model_path, map_location=device)
    
    # 从checkpoint中获取模型参数
    vocab_size = checkpoint.get('vocab_size', len(vocab))
    hidden_size = checkpoint.get('hidden_size', 256)
    num_layers = checkpoint.get('num_layers', 4)
    num_heads = checkpoint.get('num_heads', 4)

    # 初始化模型
    model = SemanticMatchModel(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads
    ).to(device)

    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 预测并保存结果
    predictions = []  # 0/1 标签（用于带输入的 result.tsv）
    prob_list = []    # 概率（用于比赛提交文件）
    with torch.no_grad():
        for batch in test_loader:
            q1_ids = batch['q1_ids'].to(device)
            q2_ids = batch['q2_ids'].to(device)
            q1_mask = batch['q1_mask'].to(device)
            q2_mask = batch['q2_mask'].to(device)

            outputs = model(q1_ids, q2_ids, q1_mask, q2_mask)
            # 概率（0-1之间的浮点数）
            probs = outputs.detach().cpu().numpy().tolist()
            prob_list.extend(probs)

            # 0/1 标签（用于分析、调试）
            preds = (outputs > args.threshold).int().cpu().numpy().tolist()
            predictions.extend(preds)

    # 将预测结果写入文件（便于调试：输入 + 0/1 标签）
    # 测试数据格式: query1_ids\tquery2_ids
    # 输出格式: query1_ids\tquery2_ids\t预测标签
    with open(args.test_path, 'r', encoding='utf-8') as f_in, \
            open(args.result_path, 'w', encoding='utf-8') as f_out:
        lines = f_in.readlines()
        pred_idx = 0
        
        for line in lines:
            line = line.strip()
            if not line:
                # 空行，输出默认值0
                f_out.write(f"{line}\t0\n")
                continue
            
            parts = line.split('\t')
            if len(parts) < 2:
                # 无效行，输出默认值0
                f_out.write(f"{line}\t0\n")
                continue
            
            # 检查是否是有效的数据行（可以解析为整数序列）
            try:
                q1_ids = list(map(int, parts[0].split()))
                q2_ids = list(map(int, parts[1].split()))
                # 有效行，使用预测结果
                if pred_idx < len(predictions):
                    pred = predictions[pred_idx]
                    pred_idx += 1
                    f_out.write(f"{line}\t{pred}\n")
                else:
                    # 预测结果不足，输出默认值0
                    f_out.write(f"{line}\t0\n")
            except ValueError:
                # 无法解析为整数序列，输出默认值0
                f_out.write(f"{line}\t0\n")

    # 如果指定了 prob_path，则额外输出“只包含概率的一列文本文件”，用于线上比赛提交
    if args.prob_path is not None:
        with open(args.prob_path, "w", encoding="utf-8") as f_prob:
            for p in prob_list:
                # 保留6位小数，满足“0与1之间的浮点数”要求
                f_prob.write(f"{float(p):.6f}\n")


if __name__ == "__main__":
    main()