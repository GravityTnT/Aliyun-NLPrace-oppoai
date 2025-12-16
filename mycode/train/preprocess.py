import os
import torch
from torch.utils.data import Dataset
from collections import Counter


class SemanticMatchDataset(Dataset):
    """语义匹配数据集，处理脱敏数据"""

    def __init__(self, data_path, max_len=128, vocab=None):
        """
        :param data_path: 数据文件路径
        :param max_len: 最大序列长度
        :param vocab: 词汇表（如果为None则新建）
        """
        self.max_len = max_len
        self.data = self._load_data(data_path)

        # 构建或使用提供的词汇表
        if vocab is None:
            self.vocab = self._build_vocab()
        else:
            self.vocab = vocab

    def _load_data(self, path):
        """加载数据文件，每行格式: query1\tquery2\tlabel（训练）或 query1\tquery2（测试）"""
        data = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) < 2:
                    continue
                # 解析ID序列
                try:
                    q1_ids = list(map(int, parts[0].split()))
                    q2_ids = list(map(int, parts[1].split()))
                    # 如果有标签（训练数据），则使用；否则使用默认值0（测试数据）
                    label = int(parts[2]) if len(parts) >= 3 else 0
                    data.append((q1_ids, q2_ids, label))
                except ValueError:
                    # 跳过无法解析的行
                    continue
        return data

    def _build_vocab(self):
        """构建词汇表，统计所有出现的ID"""
        counter = Counter()
        for q1, q2, _ in self.data:
            counter.update(q1)
            counter.update(q2)

            # 添加特殊token
        vocab = {
            '[PAD]': 0,  # 填充token
            '[UNK]': 1,  # 未知token
            '[CLS]': 2,  # 分类起始token
            '[SEP]': 3  # 分隔token
        }
        # 按频率添加
        sorted_items = sorted(counter.items(), key=lambda x: x[1], reverse=True)
        for token, _ in sorted_items:
            if token not in vocab:
                vocab[token] = len(vocab)
        return vocab

    def _truncate_pad(self, ids, max_len):
        """截断或填充序列到指定长度"""
        if len(ids) > max_len:
            # 智能截断策略：保留首尾关键信息
            head_len = max_len // 2
            tail_len = max_len - head_len
            ids = ids[:head_len] + ids[-tail_len:]
        return ids + [self.vocab['[PAD]']] * (max_len - len(ids))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        q1_ids, q2_ids, label = self.data[idx]

        # 将原始整数ID序列映射到当前词表下标（超出词表的用[UNK]）
        q1_token_ids = [self.vocab.get(t, self.vocab['[UNK]']) for t in q1_ids]
        q2_token_ids = [self.vocab.get(t, self.vocab['[UNK]']) for t in q2_ids]

        # 处理第一个query: [CLS] + token_ids + [SEP]
        q1_processed = [self.vocab['[CLS]']] + self._truncate_pad(q1_token_ids, self.max_len - 2) + [self.vocab['[SEP]']]
        # 处理第二个query
        q2_processed = [self.vocab['[CLS]']] + self._truncate_pad(q2_token_ids, self.max_len - 2) + [self.vocab['[SEP]']]

        # 创建attention mask（1表示非PAD，0表示PAD），长度与处理后序列一致
        q1_mask = [1 if tid != self.vocab['[PAD]'] else 0 for tid in q1_processed]
        q2_mask = [1 if tid != self.vocab['[PAD]'] else 0 for tid in q2_processed]

        return {
            'q1_ids': torch.tensor(q1_processed, dtype=torch.long),
            'q2_ids': torch.tensor(q2_processed, dtype=torch.long),
            'q1_mask': torch.tensor(q1_mask, dtype=torch.long),
            'q2_mask': torch.tensor(q2_mask, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.float)
        }