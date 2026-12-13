"""从原始 UTF-8 文本到下一 token 批次。"""
from pathlib import Path
import torch
from tokenizer import ByteBPE


def split_text(text: str, train_fraction: float = 0.9) -> tuple[str, str]:
    """按原顺序切成不相交的非空 train/val，拼回等于原文。
    默认在 floor(0.9 * len(text)) 附近按字符位置切；可选附近段落边界。
    太短或比例非法则抛 ValueError。
    """
    
    if not (0.0 < train_fraction < 1.0): # 比例非法
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")

    split = int(len(text) * train_fraction)
    if split <= 0 or split >= len(text): # 文本太短
        raise ValueError("text is too short to split into non-empty train and val")

    return text[:split], text[split:]
    
    raise NotImplementedError("TODO: split_text")


def prepare_data(path: Path, vocab_size: int) -> tuple[ByteBPE, torch.Tensor, torch.Tensor]:
    """先切原文，仅用 train[:32768] 个字符拟合 BPE，再分别编码完整 train、val。
    返回实际 tokenizer 和两个一维 CPU torch.long 张量。保留所有空白。
    """
    
    # 按字节读取再解码，避免文本模式把 \r\n / \r 归一化为 \n，保证无损往返
    text = path.read_bytes().decode("utf-8")
    train_text, val_text = split_text(text)

    # tokenizer
    tokenizer = ByteBPE.fit(train_text[:32768], vocab_size)
    train_ids = torch.tensor(tokenizer.encode(train_text))
    val_ids = torch.tensor(tokenizer.encode(val_text))

    return tokenizer, train_ids, val_ids
    
    raise NotImplementedError("TODO: prepare_data")


def get_batch(ids: torch.Tensor, batch_size: int, context: int,
              generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """用指定 generator 均匀、有放回抽 B 个起点；包括最后一个合法起点。
    每窗连续 T+1 个 ID，返回 x 和右移一位的标签 y，形状均 [B,T]。
    ids 长度小于 T+1 时抛 ValueError。
    """
    
    if len(ids) < context + 1: #
        raise ValueError(f"ids length ({len(ids)}) must be at least context + 1 ({context + 1})")

    # 最后一个合法起点是 len(ids) - context - 1，randint 上界开区间，故传 len(ids) - context
    starts = torch.randint(0, len(ids) - context, (batch_size,), generator=generator)
    offsets = torch.arange(context)
    idx = starts.unsqueeze(1) + offsets.unsqueeze(0)

    if idx.device != ids.device:
        idx = idx.to(ids.device)

    x = ids[idx]
    y = ids[idx + 1]
    
    return x, y
    
    raise NotImplementedError("TODO: get_batch")
