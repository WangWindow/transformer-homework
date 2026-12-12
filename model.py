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
    
    # 先获取维度
    T = q.size(-2)
    D = q.size(-1)
    
    # 计算缩放点积
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)
    
    # mask 保留上三角
    mask = torch.triu(torch.ones(T, T, device=q.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask=mask, value=float("-inf"))
    
    # 输出 softmax 结果
    weights = F.softmax(scores, dim=-1)
    
    return weights @ v
    
    # raise NotImplementedError("TODO: causal_attention")


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: Config):
        """建立 Q/K/V 与输出投影，可合并 QKV 投影。width 必须能被 heads 整除。"""
        super().__init__()
        
        if cfg.width % cfg.heads != 0:
            raise ValueError(f"width ({cfg.width}) must be divisible by heads ({cfg.heads})")

        self.heads = cfg.heads
        self.head_dim = cfg.width // cfg.heads
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.projection = nn.Linear(cfg.width, cfg.width)
        
        # raise NotImplementedError("TODO: __init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B,T,C] → 各头的 [B,H,T,D] → causal_attention → 拼回 [B,T,C] 并投影。"""
        
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        
        attention = causal_attention(q, k, v).transpose(1, 2).reshape(B, T, C)
        
        return self.projection(attention)
        
        # raise NotImplementedError("TODO: forward")


class Block(nn.Module):
    def __init__(self, cfg: Config):
        """两个独立 LayerNorm、一个多头注意力和 C→4C→C 的 GELU 前馈网络；为子层的输出建立 nn.Dropout(cfg.dropout)。"""
        super().__init__()
        
        self.layernorm1 = nn.LayerNorm(cfg.width)
        self.attention = MultiHeadAttention(cfg)
        self.dropout1 = nn.Dropout(cfg.dropout)
        
        self.layernorm2 = nn.LayerNorm(cfg.width)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.width, 4*cfg.width),
            nn.GELU(),
            nn.Linear(4*cfg.width, cfg.width)
        )
        self.dropout2 = nn.Dropout(cfg.dropout)
        
        # raise NotImplementedError("TODO: __init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """先 pre-LN 注意力残差，再用更新后的状态做 pre-LN FFN 残差。每条支路均先 dropout 再与残差相加。"""
        
        x = x + self.dropout1(self.attention(self.layernorm1(x)))
        x = x + self.dropout2(self.ffn(self.layernorm2(x)))
        
        return x
        
        # raise NotImplementedError("TODO: forward")


class TransformerLM(nn.Module):
    def __init__(self, cfg: Config):
        """创建 token/位置嵌入、cfg.layers 个独立 Block、末层归一化和词表投影。"""
        super().__init__()
        
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.width)
        self.position_embedding = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList([
            Block(cfg) 
            for _ in range(cfg.layers)
        ])
        self.layernorm = nn.LayerNorm(cfg.width)
        self.lm_head = nn.Linear(cfg.width, cfg.vocab_size)
        
        # raise NotImplementedError("TODO: __init__")

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """从 [B,T] 的 long 型 ID 得到 [B,T,V] 原始 logits。1 ≤ T ≤ cfg.context。"""
        
        B, T = ids.shape
        
        if not (1 <= T <= self.cfg.context):
            raise ValueError(f"Sequence length T ({T}) must be in [1, {self.cfg.context}]")

        position = torch.arange(T, device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(position)

        for block in self.blocks:
            x = block(x)

        x = self.layernorm(x)
        return self.lm_head(x)
        
        # raise NotImplementedError("TODO: forward")
