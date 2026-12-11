"""从原始 UTF-8 文本到下一 token 批次。"""
from pathlib import Path
import torch
from tokenizer import ByteBPE


def split_text(text: str, train_fraction: float = 0.9) -> tuple[str, str]:
    """按原顺序切成不相交的非空 train/val，拼回等于原文。
    默认在 floor(0.9 * len(text)) 附近按字符位置切；可选附近段落边界。
    太短或比例非法则抛 ValueError。
    """
    raise NotImplementedError("TODO: split_text")


def prepare_data(path: Path, vocab_size: int) -> tuple[ByteBPE, torch.Tensor, torch.Tensor]:
    """先切原文，仅用 train[:32768] 个字符拟合 BPE，再分别编码完整 train、val。
    返回实际 tokenizer 和两个一维 CPU torch.long 张量。保留所有空白。
    """
    raise NotImplementedError("TODO: prepare_data")


def get_batch(ids: torch.Tensor, batch_size: int, context: int,
              generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """用指定 generator 均匀、有放回抽 B 个起点；包括最后一个合法起点。
    每窗连续 T+1 个 ID，返回 x 和右移一位的标签 y，形状均 [B,T]。
    ids 长度小于 T+1 时抛 ValueError。
    """
    raise NotImplementedError("TODO: get_batch")
