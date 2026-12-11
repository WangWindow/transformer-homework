"""优化、评估与自回归采样。"""
import torch
from torch.nn import functional as F


def lm_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """[B,T,V] 与 [B,T] → 所有 B*T 个标签的平均交叉熵（自然对数）。
    targets 已在数据端移位。直接将原始 logits 交给交叉熵。
    """
    raise NotImplementedError("TODO: lm_loss")


def train_step(model, optimizer, x: torch.Tensor, y: torch.Tensor) -> float:
    """进入 train 模式，清梯度、前向、反传、裁剪全局梯度范数至 1、更新参数。
    返回本批更新前的 loss 浮点数。
    """
    raise NotImplementedError("TODO: train_step")


@torch.no_grad()
def generate(model, ids: torch.Tensor, context: int, new_tokens: int,
             temperature: float, generator: torch.Generator) -> torch.Tensor:
    """输入非空 [1,L]。每步只喂最后 context 个位置，读取最后一行 logits。
    temperature=0 用 argmax；大于零时温度缩放后用 generator 采样。
    保留原前缀，输出 [1,L+new_tokens]；负温度抛 ValueError。
    """
    raise NotImplementedError("TODO: generate")
