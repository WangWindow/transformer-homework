"""重新加载本次训练的权重和 BPE 合并表，比较不同温度下的输出。"""
import argparse
import math
from pathlib import Path
import torch
from tokenizer import ByteBPE
from engine import generate
from model import Config, TransformerLM


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parent / "run/model.pt")
    p.add_argument("--prompt", default="ROMEO:\n")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--tokens", type=int, default=100)
    p.add_argument("--seed", type=int, default=339)
    args = p.parse_args()
    if not args.prompt or not math.isfinite(args.temperature) or args.temperature < 0 or args.tokens < 0:
        p.error("prompt 须非空，temperature 须为有限非负数，tokens 须非负")
    torch.set_num_threads(2)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = Config(**state["cfg"])
    tok = ByteBPE(state["merges"])
    model = TransformerLM(cfg)
    model.load_state_dict(state["weights"])
    ids = torch.tensor([tok.encode(args.prompt)], dtype=torch.long)
    output = generate(model, ids, cfg.context, args.tokens, args.temperature, torch.Generator().manual_seed(args.seed))
    print(tok.decode(output[0].tolist(), errors="replace"))


if __name__ == "__main__":
    main()
