import os
import argparse
import torch
from torch.utils.data import DataLoader
from torch import nn, optim
from tqdm import tqdm  # 进度条
from .preprocess import SemanticMatchDataset
from .model import SemanticMatchModel
from ..utils import seed_everything, log_config, save_vocab

# 解析命令行参数
parser = argparse.ArgumentParser(description='OPPO Breeno语义匹配训练')
parser.add_argument('--data_dir', type=str, required=True, help='训练数据目录')
parser.add_argument('--model_dir', type=str, required=True, help='模型保存目录')
parser.add_argument('--max_len', type=int, default=128, help='最大序列长度')
parser.add_argument('--batch_size', type=int, default=64, help='批次大小')
parser.add_argument('--num_epochs', type=int, default=10, help='训练轮数')
parser.add_argument('--lr', type=float, default=2e-5, help='学习率')
parser.add_argument('--hidden_size', type=int, default=256, help='隐藏层大小')
parser.add_argument('--num_layers', type=int, default=4, help='Transformer层数')
parser.add_argument('--num_heads', type=int, default=4, help='注意力头数')
parser.add_argument('--device', type=str, default='cuda', help='训练设备，例：cuda 或 cpu')
args = parser.parse_args()

# 配置日志和随机种子
logger = log_config()
seed_everything(2025)


def main():
    # 创建模型目录
    os.makedirs(args.model_dir, exist_ok=True)

    # 加载数据集
    train_path = os.path.join(args.data_dir, 'train.tsv')
    train_dataset = SemanticMatchDataset(train_path, args.max_len)
    logger.info(f" 训练集大小: {len(train_dataset)}")

    # 保存词汇表（后续预测需要）
    vocab_path = os.path.join(args.model_dir, 'vocab.pt')
    save_vocab(train_dataset.vocab, vocab_path)

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4
    )

    # 设备设置（默认使用cuda，若不可用会报错以便尽早发现）
    device = torch.device(args.device)
    logger.info(f" 使用设备: {device}")

    # 初始化模型
    model = SemanticMatchModel(
        vocab_size=len(train_dataset.vocab),
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads
    ).to(device)

    # 损失函数和优化器
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=2, factor=0.5)

    # 训练循环
    logger.info(" 开始训练...")
    model.train()
    for epoch in range(args.num_epochs):
        total_loss = 0
        correct = 0
        total_samples = 0

        # 使用 tqdm 可视化当前 epoch 的batch进度
        progress_bar = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Epoch {epoch + 1}/{args.num_epochs}",
            ncols=100
        )

        for batch_idx, batch in progress_bar:
            q1_ids = batch['q1_ids'].to(device)
            q2_ids = batch['q2_ids'].to(device)
            q1_mask = batch['q1_mask'].to(device)
            q2_mask = batch['q2_mask'].to(device)
            labels = batch['label'].to(device)

            # 前向传播
            outputs = model(q1_ids, q2_ids, q1_mask, q2_mask)
            loss = criterion(outputs, labels)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 梯度裁剪
            optimizer.step()

            # 计算指标
            batch_loss = loss.item()
            total_loss += batch_loss
            predicted = (outputs > 0.5).float()
            correct += (predicted == labels).sum().item()
            total_samples += labels.size(0)

            # 更新 tqdm 显示当前 batch 的平均损失和准确率
            if total_samples > 0:
                current_acc = correct / total_samples
                avg_loss = total_loss / (batch_idx + 1)
                progress_bar.set_postfix({
                    "loss": f"{avg_loss:.4f}",
                    "acc": f"{current_acc:.4f}"
                })

            # 每100个batch另外打一条日志（便于以后回看）
            if batch_idx % 100 == 0:
                batch_acc = (predicted == labels).float().mean().item()
                logger.info(
                    f"Epoch  [{epoch + 1}/{args.num_epochs}]  | Batch [{batch_idx}/{len(train_loader)}] | Loss: {batch_loss:.4f}  | BatchAcc: {batch_acc:.4f}")

        # 计算epoch指标
        epoch_loss = total_loss / len(train_loader)
        epoch_acc = correct / total_samples
        scheduler.step(epoch_loss)  # 调整学习率

        logger.info(
            f"Epoch  [{epoch + 1}/{args.num_epochs}]  完成 | 平均损失: {epoch_loss:.4f} | 准确率: {epoch_acc:.4f}")

    # 保存模型
    model_path = os.path.join(args.model_dir, 'semantic_match_model.pt')
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab_size': len(train_dataset.vocab),
        'hidden_size': args.hidden_size,
        'num_layers': args.num_layers,
        'num_heads': args.num_heads
    }, model_path)
    logger.info(f" 模型已保存至: {model_path}")


if __name__ == "__main__":
    main()