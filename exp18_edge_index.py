# -*- coding: utf-8 -*-
"""Exp18: edge 端 token 前缀 hash 索引表(核心数据结构)。

设计定位:
  exp17 已实现 cloud 端 hidden 量化前缀 hash 复用(Second 段 KV, LCP 查找)。
  本模块补上缺失的另一半: edge 端 token 前缀 hash 索引(First/Third 段 KV, 跨请求可查)。

为什么 edge 用 token、cloud 用 hidden:
  - edge 在跑 First 之前只有 input_ids, 计算前可得 -> 必须用 token 前缀链查自己的 KV;
  - cloud 只收到 first_hidden, 没有 token/embedding -> 只能对 hidden 做量化哈希。

与 exp17 配对结构的区别:
  exp17 的 m = expect_shared//bt 是实验 oracle(构造时已知); 本模块的 lookup 用
  token 前缀链真正查出 m_edge, 使 edge 复用不依赖 oracle。真实多轮里 edge 由
  idx->KV 索引 + token 前缀 hash 判断共享前缀, 直接跳过共享块的 First/Third 前向。

注意: 本文件只含数据结构, 不 import 模型/HTTP, 便于单测与复用。
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Tuple


def token_block_hash(parent: bytes, token_ids) -> bytes:
    """单个 token block 的 SHA256(parent || block bytes)。输入可为 list/tensor。"""
    raw = bytes()
    for t in token_ids:
        raw += int(t).to_bytes(4, "little", signed=True)  # <i4 显式小端
    return hashlib.sha256(parent + raw).digest()


def token_prefix_chain(input_ids, block_tokens: int = 16) -> Tuple[List[bytes], List[Tuple[int, int]]]:
    """对整条 input_ids 按 block 生成链式 token 前缀 hash。

    返回 (hashes, ranges): hashes[i] 对应 token 区间 ranges[i] = (s, e), 链式
    (h[i+1] 依赖 h[i])。语义与 vLLM 前缀复用一致, 只是链输入是 token ids。
    """
    ids = [int(x) for x in input_ids]
    T = len(ids)
    parent = b"\x00" * 32
    hashes: List[bytes] = []
    ranges: List[Tuple[int, int]] = []
    for s in range(0, T, block_tokens):
        e = min(s + block_tokens, T)
        bh = token_block_hash(parent, ids[s:e])
        hashes.append(bh)
        ranges.append((s, e))
        parent = bh
    return hashes, ranges


class EdgeKVIndex:
    """edge 端 token 前缀 hash -> First/Third KV 块缓存索引。

    每个链节点(hash)存:
      - first_blocks:  {block_idx: DynamicCache} 该 block 的 First 段 KV
      - third_blocks:  {block_idx: DynamicCache} 该 block 的 Third 段 KV
      - hidden0:       First 段在该 block 的 hidden(保存 hidden 避免浮动误差,
                       也是后续上行 cloud 计算 hidden 链所需的同一份 bytes)
      - prefix_len:    该 block 结束时累计 token 数(用于与 oracle 交叉校验)
    """

    def __init__(self, block_tokens: int = 16):
        self.block_tokens = block_tokens
        self._first: Dict[bytes, Dict] = {}
        self._third: Dict[bytes, Dict] = {}
        self._prefix_lens: Dict[bytes, int] = {}

    # ---- 写路径: warmup/全量前向后, 把端侧 KV + hidden 按 token 前缀链入索引 ----
    def store(self, input_ids, first_blocks: dict, third_blocks: dict,
              block_tokens: Optional[int] = None) -> int:
        """把端侧 First/Third KV 按 token 前缀链入索引。

        只存完整 block(i < T//bt): 与 vLLM APC 语义一致——末尾不满的块不建缓存条目,
        因为它还在增长、未"定型", 不参与前缀复用。lookup 同样只查完整块, 二者对齐。
        """
        bt = block_tokens or self.block_tokens
        ids = [int(x) for x in input_ids]
        T = len(ids)
        n_full = T // bt
        hashes, _ = token_prefix_chain(ids[:n_full * bt], bt)
        n = 0
        for i, h in enumerate(hashes):
            if h in self._first:
                continue  # 已有同前缀块(跨请求共享)
            self._first[h] = {"blocks": {i: first_blocks[i]}}   # 只存对应块, 避免整批引用冗余
            self._third[h] = {"blocks": {i: third_blocks[i]}}
            self._prefix_lens[h] = (i + 1) * bt
            n += 1
        return n
        # 注: 未存 hidden——当前实现里每轮 warmup 全量重算历史前缀,
        # 上行 cloud 的 hidden 链是当轮自证(chain_w[:m]), 尚未实现
        # 「首轮存 hidden, 后续轮直接 lookup 复用同一份 bytes」的增量路径(见 exp19)。

    # ---- 查路径: reuse 请求拿到 input_ids 后(计算前!)查共享前缀块数 ----
    def lookup(self, prefix_input_ids, block_tokens: Optional[int] = None
               ) -> Tuple[int, int, List[bytes], Dict, Dict]:
        """返回 (m, prefix_len, chain, first_blocks, third_blocks)。

        m          : token 前缀链在索引中连续命中的 block 数(edge 预估共享长度, 非 oracle)
        prefix_len : m * bt
        chain      : 命中块的 token hash(bytes 列表, 供上层转 cloud 所需 hidden 链? 不,
                     这里 token 链仅用于本地 KV 查找; 上行 cloud 的 hidden 链由调用方
                     从缓存的 hidden0 算, 见 runner)
        first_blocks / third_blocks: 命中的 First/Third KV 块 {block_idx: DynamicCache}
        """
        bt = block_tokens or self.block_tokens
        ids = [int(x) for x in prefix_input_ids]
        T = len(ids)
        n_full = T // bt
        hashes, _ = token_prefix_chain(ids[:n_full * bt], bt)
        m = 0
        for h in hashes:
            if h in self._first:
                m += 1
            else:
                break
        if m == 0:
            return 0, 0, [], {}, {}
        first_blocks, third_blocks = {}, {}
        prefix_len = 0
        for i in range(m):
            h = hashes[i]
            if i not in self._first[h]["blocks"]:
                m = i
                break
            first_blocks[i] = self._first[h]["blocks"][i]
            third_blocks[i] = self._third[h]["blocks"][i]
            prefix_len = self._prefix_lens[h]
        return m, prefix_len, hashes[:m], first_blocks, third_blocks

