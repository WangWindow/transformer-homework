"""作业驱动：固定 CPU、随机种子和验证批次，保存模型及其词表。"""
import argparse
import csv
from copy import deepcopy
from dataclasses import asdict
import math
from pathlib import Path
import time

import torch
from data import get_batch, prepare_data
from engine import generate, lm_loss, train_step
from model import Config, TransformerLM

ROOT = Path(__file__).resolve().parent


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    return sum(lm_loss(model(x), y).item() for x, y in batches) / len(batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/input.txt")
    parser.add_argument("--out", type=Path, default=ROOT / "run")
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--vocab-size", type=int, default=768)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=336)
    parser.add_argument("--lr", type=float, default=0.002, help="初始学习率")
    parser.add_argument("--schedule", choices=("constant", "cosine"), default="cosine",
                        help="cosine 在最后一步降到初始学习率的 10%%")
    parser.add_argument("--context", type=int, default=Config.context)
    parser.add_argument("--width", type=int, default=Config.width)
    parser.add_argument("--layers", type=int, default=Config.layers)
    parser.add_argument("--heads", type=int, default=Config.heads)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=Config.dropout,
                        help="两条残差支路输出的丢弃概率，仅训练时生效")
    args = parser.parse_args()
    if not 0 <= args.dropout < 1:
        parser.error("dropout 取值须在 [0,1) 内")
    if min(args.context, args.width, args.heads, args.layers, args.batch_size) < 1 or args.width % args.heads:
        parser.error("结构和批量参数须为正数，width 必须能被 heads 整除")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("lr 必须是有限正数")
    if min(args.steps, args.threads) < 1 or args.vocab_size < 256:
        parser.error("steps、threads 须为正数，vocab-size 至少为 256")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    tok, train, val = prepare_data(args.data, args.vocab_size)
    cfg = Config(vocab_size=tok.vocab_size, context=args.context, width=args.width,
                 heads=args.heads, layers=args.layers, dropout=args.dropout)
    model = TransformerLM(cfg).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = None
    if args.schedule == "cosine" and args.steps > 1:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.steps - 1, eta_min=0.1 * args.lr
        )
    rng = torch.Generator().manual_seed(args.seed + 1)
    eval_rng = torch.Generator().manual_seed(args.seed + 2)
    batch = args.batch_size
    fixed = [[get_batch(split, batch, cfg.context, eval_rng) for _ in range(8)] for split in (train, val)]
    print(f"CPU | {sum(p.numel() for p in model.parameters()):,} parameters | vocab={tok.vocab_size}")
    print(f"train/val tokens: {len(train):,} / {len(val):,} | uniform baseline: {math.log(tok.vocab_size):.3f}")
    best_val = float("inf")
    best_step = 0
    best_weights = None
    with (args.out / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        log = csv.writer(handle)
        log.writerow(["step", "train_loss", "val_loss", "elapsed_seconds", "lr"])
        for step in range(args.steps + 1):
            lr = optimizer.param_groups[0]["lr"]
            if step:
                x, y = get_batch(train, batch, cfg.context, rng)
                train_step(model, optimizer, x, y)
                if scheduler is not None and step < args.steps:
                    scheduler.step()
            if step % 100 == 0 or step == args.steps:
                tr, va = [evaluate(model, batches) for batches in fixed]
                if step > 0 and va < best_val:
                    best_val, best_step = va, step
                    best_weights = deepcopy(model.state_dict())
                elapsed = time.perf_counter() - start
                log.writerow([step, tr, va, round(elapsed, 3), lr])
                handle.flush()
                print(f"{step:4d} | train {tr:.3f} | val {va:.3f} | {elapsed:.1f}s", flush=True)
    if best_weights is None:
        raise RuntimeError("训练未得到有限的验证损失，请检查数据和梯度")
    model.load_state_dict(best_weights)
    payload = {"cfg": asdict(cfg), "weights": best_weights, "merges": tok.merges,
               "step": best_step, "val_loss": best_val}
    print(f"保存固定验证批次上最低 loss 的权重：step={best_step}, val={best_val:.3f}")
    temporary = args.out / "model.pt.tmp"
    torch.save(payload, temporary)
    temporary.replace(args.out / "model.pt")
    prompt = "ROMEO:\n"
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
    result = generate(model, ids, cfg.context, 100, 0.7, torch.Generator().manual_seed(args.seed + 3))
    sample = tok.decode(result[0].tolist(), errors="replace")
    (args.out / "sample.txt").write_text(sample, encoding="utf-8")
    print(sample)


if __name__ == "__main__":
    main()
