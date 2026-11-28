"""内存中的哈希链 KV store,模拟云端缓存。

云端收到一个新请求的 hidden states -> 算 hash chain ->
查 store 里是否已有同样的 block 序列 -> 命中即复用 KV cache。
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from .hashing import hash_chain, hex_id


@dataclass
class BlockEntry:
    block_id: bytes           # 32B SHA256
    parent_id: bytes          # 父 block 的 id(链首为 GENESIS)
    token_range: tuple[int, int]
    request_id: str           # 第一次产生该 block 的请求
    # 真实场景里这里存对应层的 KV cache 张量;实验里只存元信息即可
    kv_cache_ref: Optional[object] = None


@dataclass
class HashKVStore:
    """云端侧:按 block_id 索引的 KV cache 池。

    复用规则:新请求的 block 链从链首开始逐 block 比对,
    一旦某 block 在池中存在且 parent_id 一致,即命中(跳过该 block 的 prefill)。
    """
    blocks: dict[bytes, BlockEntry] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def insert_chain(self, hidden_seq, request_id: str, scheme="bfloat16",
                     int8_scheme="minmax", block_tokens=16) -> tuple[list[bytes], int]:
        """整条链插入 store;返回 (block_id 列表, 命中数)。"""
        hashes, ranges = hash_chain(hidden_seq, scheme, int8_scheme, block_tokens)
        parent = b"\x00" * 32
        n_hit = 0
        for bh, (s, e) in zip(hashes, ranges):
            if bh in self.blocks and self.blocks[bh].parent_id == parent:
                self.hits += 1
                n_hit += 1
            else:
                self.blocks[bh] = BlockEntry(bh, parent, (s, e), request_id)
                self.misses += 1
            parent = bh
        return hashes, n_hit

    def reuse_prefix_length(self, hidden_seq, scheme="bfloat16",
                             int8_scheme="minmax", block_tokens=16) -> int:
        """只查不插:返回与 store 链式匹配上的前缀 block 数。"""
        hashes, _ = hash_chain(hidden_seq, scheme, int8_scheme, block_tokens)
        parent = b"\x00" * 32
        n = 0
        for bh in hashes:
            if bh in self.blocks and self.blocks[bh].parent_id == parent:
                n += 1
                parent = bh
            else:
                break
        return n
