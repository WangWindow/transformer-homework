"""字节级 BPE。merges[i] 的新 token ID 固定为 256 + i。"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import re

PIECES = re.compile(r"\s+|\w+|[^\w\s]")


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """从左到右替换所有不重叠的相邻 pair，返回新列表。例：aaa 合并 aa 得 [aa, a]。"""
    raise NotImplementedError("TODO: merge_pair")


@dataclass
class ByteBPE:
    merges: list[tuple[int, int]]

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    @classmethod
    def fit(cls, text: str, vocab_size: int) -> "ByteBPE":
        """从 256 个单字节开始；按 PIECES 切片并保留空白，每片转 UTF-8。
        在片内统计相邻 ID 对（计数含重叠并按片段出现次数加权）。
        取频次最高对，平局取数值 tuple 字典序最小者。用 merge_pair 更新片段。
        达到目标词表大小或没有相邻对时停止。vocab_size < 256 抛 ValueError。
        """
        raise NotImplementedError("TODO: fit")

    def encode(self, text: str) -> list[int]:
        """使用训练时相同的预切分与字节编码。仅应用已学规则，优先 rank 小的相邻对。
        空文本返回 []。可在本次编码内缓存重复片段，禁止在这里重训 BPE。
        """
        raise NotImplementedError("TODO: encode")

    def decode(self, ids: list[int], errors: str = "strict") -> str:
        """按合并顺序重建 ID→bytes，连接全部字节后统一 UTF-8 解码。
        errors 透传给 bytes.decode；采样会产生无效 UTF-8，可选 'replace'。
        """
        raise NotImplementedError("TODO: decode")
