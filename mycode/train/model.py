import torch
import torch.nn as nn
from transformers import BertModel, BertConfig


class SemanticMatchModel(nn.Module):
    """双塔BERT语义匹配模型，带交叉注意力"""

    def __init__(self, vocab_size, hidden_size=256, num_layers=4, num_heads=4):
        """
        :param vocab_size: 词汇表大小
        :param hidden_size: 隐藏层维度
        :param num_layers: Transformer层数
        :param num_heads: 注意力头数
        """
        super().__init__()

        # 自定义BERT配置
        config = BertConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            intermediate_size=hidden_size * 4,  # FFN层中间维度
            max_position_embeddings=512,
            hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1
        )

        # 双塔结构
        self.bert_q1 = BertModel(config)
        self.bert_q2 = BertModel(config)

        # 交叉注意力层
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True  # 注意：Bert默认返回(batch, seq, hidden)，所以batch_first=True
        )

        # 相似度计算层
        self.similarity = nn.Sequential(
            nn.Linear(hidden_size * 4, 128),  # 输入：q1_cls, q2_cls, |q1_cls-q2_cls|, cross_feature
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()  # 输出0-1之间的概率
        )

    def forward(self, q1_ids, q2_ids, q1_mask=None, q2_mask=None):
        # 获取BERT输出
        outputs_q1 = self.bert_q1(
            input_ids=q1_ids,
            attention_mask=q1_mask,
            return_dict=True
        )
        outputs_q2 = self.bert_q2(
            input_ids=q2_ids,
            attention_mask=q2_mask,
            return_dict=True
        )

        # 获取[CLS]位置的向量作为句子表示
        cls_q1 = outputs_q1.last_hidden_state[:, 0, :]  # (batch, hidden_size)
        cls_q2 = outputs_q2.last_hidden_state[:, 0, :]

        # 交叉注意力：以query1的CLS向量作为query，query2的所有输出作为key和value
        cross_output, _ = self.cross_attention(
            query=cls_q1.unsqueeze(1),  # (batch, 1, hidden_size)
            key=outputs_q2.last_hidden_state,
            value=outputs_q2.last_hidden_state,
            key_padding_mask=(q2_mask == 0) if q2_mask is not None else None
        )
        cross_output = cross_output.squeeze(1)  # (batch, hidden_size)

        # 特征拼接：原始CLS向量、差分特征和交互特征
        combined = torch.cat([
            cls_q1,  # query1的语义表示
            cls_q2,  # query2的语义表示
            torch.abs(cls_q1 - cls_q2),  # 差异特征
            cross_output  # 交互特征
        ], dim=1)

        # 计算相似度概率
        prob = self.similarity(combined)
        return prob.squeeze(-1)  # (batch,)