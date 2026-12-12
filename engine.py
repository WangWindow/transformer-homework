"""优化、评估与自回归采样。"""
import torch
from torch.nn import functional as F


def lm_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """[B,T,V] 与 [B,T] → 所有 B*T 个标签的平均交叉熵（自然对数）。
    targets 已在数据端移位。直接将原始 logits 交给交叉熵。
    """
    
    # 调用交叉熵计算方法
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
    )
    return loss

    # raise NotImplementedError("TODO: lm_loss")


def train_step(model, optimizer, x: torch.Tensor, y: torch.Tensor) -> float:
    """进入 train 模式，清梯度、前向、反传、裁剪全局梯度范数至 1、更新参数。
    返回本批更新前的 loss 浮点数。
    """
    
    model.train() # 进入 train 模式
    optimizer.zero_grad(set_to_none=True) # 清梯度
    
    logits = model(x) # 前向传播
    loss = lm_loss(logits, y) # 计算交叉熵 loss
    loss.backward() # 反向传播
    
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # 梯度裁剪
    optimizer.step() # 优化器更新参数
    
    return loss.item()
    
    #raise NotImplementedError("TODO: train_step")


@torch.no_grad()
def generate(model, ids: torch.Tensor, context: int, new_tokens: int,
             temperature: float, generator: torch.Generator) -> torch.Tensor:
    """输入非空 [1,L]。每步只喂最后 context 个位置，读取最后一行 logits。
    temperature=0 用 argmax；大于零时温度缩放后用 generator 采样。
    保留原前缀，输出 [1,L+new_tokens]；负温度抛 ValueError。
    """
    
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    
    model.eval()
    output = ids.clone()

    for _ in range(new_tokens):
        ctx = output[:, -context:] # 最后的 context 位置
        logits = model(ctx)
        next_logits = logits[:, -1, :]

        if temperature == 0: # temperature=0时，用 argmax
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
        else: # temperature=0时，用 softmax 计算概率后用 generator 采样
            probs = F.softmax(next_logits / temperature, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1, generator=generator)

        output = torch.cat([output, next_id], dim=1)

    return output
    
    raise NotImplementedError("TODO: generate")
