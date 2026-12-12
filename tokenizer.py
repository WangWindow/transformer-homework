"""字节级 BPE。merges[i] 的新 token ID 固定为 256 + i。"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import re

PIECES = re.compile(r"\s+|\w+|[^\w\s]")


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """从左到右替换所有不重叠的相邻 pair，返回新列表。例：aaa 合并 aa 得 [aa, a]。"""
    
    new_ids = []
    n = len(ids)
    i = 0
    while i < n:
        if i + 1 < n and (ids[i], ids[i+1]) == pair: # 匹配连续元素，合并后加入
            new_ids.append(new_id)
            i += 2
        else: # 如果不匹配，直接加入这个元素
            new_ids.append(ids[i])
            i += 1 
        
    return new_ids
    
    # raise NotImplementedError("TODO: merge_pair")


@dataclass
class ByteBPE:
    merges: list[tuple[int, int]]

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    @classmethod
    def fit(cls, text: str, vocab_size: int) -> ByteBPE:
        """从 256 个单字节开始；按 PIECES 切片并保留空白，每片转 UTF-8。
        在片内统计相邻 ID 对（计数含重叠并按片段出现次数加权）。
        取频次最高对，平局取数值 tuple 字典序最小者。用 merge_pair 更新片段。
        达到目标词表大小或没有相邻对时停止。vocab_size < 256 抛 ValueError。
        """
        
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be >= 256, got {vocab_size}")
        
        # 按 PIECES 切片并统计各片段出现频次，每片转为 UTF-8 字节 ID 列表
        piece_counts = Counter(PIECES.findall(text))
        pieces = [
            (list(ids.encode("utf-8")), count)
            for ids, count in piece_counts.items()
        ]

        merges = []
        
        # 迭代合并，直到达到目标词表大小或无相邻对
        for new_id in range(256, vocab_size):
            pair_counts = Counter()
            for ids, count in pieces:
                # zip(ids, ids[1:]) 可以把相邻对列出
                for pair in zip(ids, ids[1:]):
                    # pair 的计数
                    pair_counts[pair] += count

            if not pair_counts:
                break

            # 频次最高（-count 最小），平局时按数值 tuple 字典序最小
            best_pair = min(pair_counts, key=lambda p: (-pair_counts[p], p))
            merges.append(best_pair)

            # 用 merge_pair 更新所有片段
            pieces = [
                (merge_pair(ids, best_pair, new_id), count)
                for ids, count in pieces
            ]

        return cls(merges=merges)
        
        # raise NotImplementedError("TODO: fit")

    def encode(self, text: str) -> list[int]:
        """使用训练时相同的预切分与字节编码。仅应用已学规则，优先 rank 小的相邻对。
        空文本返回 []。可在本次编码内缓存重复片段，禁止在这里重训 BPE。
        """
        
        if not text:
            return []

        # 建立 pair -> rank 的映射，rank 越小优先级越高（对应新 ID 为 256 + rank）
        ranks = {pair: idx for idx, pair in enumerate(self.merges)}
        cache = {}
        output: list[int] = []

        for piece in PIECES.findall(text):
            if piece not in cache:
                ids = list(piece.encode("utf-8"))
                while len(ids) >= 2:
                    # 找出当前片段中已学过且 rank 最小的相邻对
                    best_pair = min(
                        zip(ids, ids[1:]),
                        key=lambda p: ranks.get(p, float("inf")),
                    )
                    if best_pair not in ranks:
                        break
                    ids = merge_pair(ids, best_pair, 256 + ranks[best_pair])
                cache[piece] = ids

            output.extend(cache[piece])

        return output
        
        # raise NotImplementedError("TODO: encode")

    def decode(self, ids: list[int], errors: str = "strict") -> str:
        """按合并顺序重建 ID→bytes，连接全部字节后统一 UTF-8 解码。
        errors 透传给 bytes.decode；采样会产生无效 UTF-8，可选 'replace'。
        """
        
        # 索引即 token ID：0~255 为单字节，256+i 为 merges[i] 拼接结果
        vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            vocab.append(vocab[a] + vocab[b])

        raw_bytes = b"".join(vocab[i] for i in ids)
        return raw_bytes.decode("utf-8", errors=errors)

        # raise NotImplementedError("TODO: decode")
