import os
import random
import numpy as np
import torch
import logging


def seed_everything(seed=42):
    """
    设置整个开发环境的随机种子，保证结果可复现
    :param seed: 随机种子 
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 为了提升训练速度，可以设置为False，但会降低复现性 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def log_config():
    """
    配置日志格式 
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler("training.log"),  # 输出到文件
            logging.StreamHandler()  # 输出到控制台 
        ]
    )
    logger = logging.getLogger(__name__)
    return logger


def save_vocab(vocab, path):
    """
    保存词汇表到文件
    :param vocab: 词汇表字典
    :param path: 保存路径 
    """
    torch.save(vocab, path)
    logging.info(f" 词汇表已保存至: {path}")


def load_vocab(path):
    """
    从文件加载词汇表 
    :param path: 词汇表文件路径
    :return: 词汇表字典 
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"词汇表文件不存在: {path}")
    return torch.load(path) 