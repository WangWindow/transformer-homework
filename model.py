"""一个 pre-LN、学习绝对位置嵌入的 decoder-only Transformer。"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab_size: int
    context: int = 96
    width: int = 128
    heads: int = 4
    layers: int = 4
    dropout: float = 0.15


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """输入 [B,H,T,D]。计算缩放点积，屏蔽 j>i，再沿键位置归一化并读取 V。
    返回 [B,H,T,D]。请用矩阵乘、mask 和 softmax 手写。
    """
    raise NotImplementedError("TODO: causal_attention")


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: Config):
        """建立 Q/K/V 与输出投影，可合并 QKV 投影。width 必须能被 heads 整除。"""
        super().__init__()
        raise NotImplementedError("TODO: __init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B,T,C] → 各头的 [B,H,T,D] → causal_attention → 拼回 [B,T,C] 并投影。"""
        raise NotImplementedError("TODO: forward")


class Block(nn.Module):
    def __init__(self, cfg: Config):
        """两个独立 LayerNorm、一个多头注意力和 C→4C→C 的 GELU 前馈网络；为子层的输出建立 nn.Dropout(cfg.dropout)。"""
        super().__init__()
        raise NotImplementedError("TODO: __init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """先 pre-LN 注意力残差，再用更新后的状态做 pre-LN FFN 残差。每条支路均先 dropout 再与残差相加。"""
        raise NotImplementedError("TODO: forward")


class TransformerLM(nn.Module):
    def __init__(self, cfg: Config):
        """创建 token/位置嵌入、cfg.layers 个独立 Block、末层归一化和词表投影。"""
        super().__init__()
        raise NotImplementedError("TODO: __init__")

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """从 [B,T] 的 long 型 ID 得到 [B,T,V] 原始 logits。1 ≤ T ≤ cfg.context。"""
        raise NotImplementedError("TODO: forward")
