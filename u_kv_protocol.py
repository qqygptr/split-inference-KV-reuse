# -*- coding: utf-8 -*-
"""U 型推理 KV 复用双端服务的共享协议工具。

职责:
- tensor <-> JSON 友好 payload 的确定性序列化(供 HTTP 传输)
- DynamicCache <-> payload 的序列化(供 cloud 持久化 prefix 中段 KV)
- boundary hidden 的前缀哈希链(复用 Exp13 的量化哈希方案)
- DynamicCache 层区间深度/浅拷贝工具

协议字段设计(Edge -> Cloud):
  /second_model_infer:
      first_feature:  float 二维数组 (T, H)  完整 first_hidden
  /second_model_infer_reuse:
      prefix_hash:    str                      prefix 边界哈希链的最后一个 hash(或者整条链)
      prefix_len:     int                      prefix token 数
      cont_feature:    float 二维数组 (n, H)   cont 的 first_hidden(仅 cont 部分)
      full_first_hidden: float 二维数组 (T, H) 可选;冷启动(cloud 无 prefix 缓存)时携带完整 first_hidden

Cloud -> Edge:
      返回 JsonResponse{...}
"""
from __future__ import annotations

import copy
import os
import sys
import numpy as np
import torch
from transformers.cache_utils import Cache, DynamicCache

# ---------- 量化哈希(复用 Exp13 / Qwen2.5-1.5B/ucache/hashing.py) ----------
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from ucache.hashing import hash_chain, hex_id  # noqa: E402


def boundary_hash_chain(boundary_hidden: torch.Tensor, block_tokens: int = 16):
    """boundary_hidden: (T, H)。返回 hash 链(str 列表)。"""
    h = boundary_hidden.detach().float()
    if h.dim() == 3:
        h = h.squeeze(0)
    n_full = (h.shape[0] // block_tokens) * block_tokens
    chain, _ = hash_chain(h[:n_full], scheme="bfloat16", block_tokens=block_tokens)
    return [hex_id(x) for x in chain]


def tensor_to_payload(t: torch.Tensor) -> dict:
    """tensor -> 可 JSON 序列化的 dict。浮点统一转 float32(确定性传输)。"""
    if t is None:
        return None
    t = t.detach().cpu().float()
    return {
        "shape": list(t.shape),
        "data": t.numpy().astype("<f4").tobytes().hex(),
    }


def payload_to_tensor(payload: dict) -> torch.Tensor:
    if payload is None:
        return None
    arr = np.frombuffer(bytes.fromhex(payload["data"]), dtype="<f4")
    return torch.from_numpy(arr.copy()).reshape(payload["shape"])


def _layer_slices(cache: "DynamicCache", layer_start: int, layer_end: int):
    """按层区间取出非空 (K,V) 引用。"""
    out = []
    layers = getattr(cache, "layers", None)
    if layers is None:
        return out
    for li in range(layer_start, min(layer_end, len(layers))):
        layer = layers[li]
        k = getattr(layer, "keys", None)
        v = getattr(layer, "values", None)
        if k is not None and v is not None and k.numel() > 0:
            out.append((li, k, v))
    return out


def segment_cache_payload(cache: "DynamicCache", layer_start: int, layer_end: int) -> list:
    """把某段区间内的 KV 序列化为 list[{layer, key_payload, value_payload}]。"""
    items = []
    for li, k, v in _layer_slices(cache, layer_start, layer_end):
        items.append({
            "layer": li,
            "key": tensor_to_payload(k),
            "value": tensor_to_payload(v),
        })
    return items


def payload_to_segment_cache(payload: list, config) -> "DynamicCache":
    """反序列化某段 KV 为一个 DynamicCache(层索引 = 原始 layer 号)。"""
    cache = DynamicCache(config=config)
    for item in payload:
        k = payload_to_tensor(item["key"])
        v = payload_to_tensor(item["value"])
        cache.update(k, v, int(item["layer"]))
    return cache


def clone_segment(cache: "DynamicCache", layer_start: int, layer_end: int) -> "DynamicCache":
    """深拷贝某段区间 KV 到新 DynamicCache(保留原始 layer 索引)。"""
    config = getattr(cache, "config", None)
    dst = DynamicCache(config=config)
    for li, k, v in _layer_slices(cache, layer_start, layer_end):
        dst.update(k.clone(), v.clone(), li)
    return dst


def max_seq_len(cache: "DynamicCache", layer_start: int = 0, layer_end: int = None) -> int:
    """区间内非空层最大序列长度;空返回 0。"""
    if layer_end is None:
        layer_end = len(getattr(cache, "layers", []))
    best = 0
    for li, k, v in _layer_slices(cache, layer_start, layer_end):
        best = max(best, k.shape[-2])
    return best


# ----------------------------------------------------------------------
# Exp15: block 级 KV 缓存工具(部分前缀复用)
# ----------------------------------------------------------------------

def segment_kv_by_blocks(cache: "DynamicCache", layer_start: int, layer_end: int,
                         block_tokens: int = 16) -> dict:
    """把某段区间的 KV 按 token block 切分成 {block_idx: DynamicCache}。

    每个 block 的 KV 是原始 cache 在 [b*block_tokens, (b+1)*block_tokens) 的切片,
    层范围保持 [layer_start, layer_end)。用于 cloud 端按块存储。
    """
    slices = _layer_slices(cache, layer_start, layer_end)
    if not slices:
        return {}
    seq_len = max(k.shape[-2] for _, k, _ in slices)
    n_blocks = (seq_len + block_tokens - 1) // block_tokens
    config = getattr(cache, "config", None)
    blocks = {}
    for bi in range(n_blocks):
        s0 = bi * block_tokens
        s1 = min(s0 + block_tokens, seq_len)
        blk = DynamicCache(config=config)
        for li, k, v in slices:
            if s1 <= s0:
                continue
            blk.update(k[:, :, s0:s1, :].clone(), v[:, :, s0:s1, :].clone(), li)
        blocks[bi] = blk
    return blocks


def cat_block_caches(block_caches: dict, layer_start: int, layer_end: int, config) -> "DynamicCache":
    """把多个 block 的 KV 按 block 索引升序拼接成完整 DynamicCache。

    block_caches: {block_idx: DynamicCache(层区间 KV)}。
    返回的 cache 层索引保持 [layer_start, layer_end)。
    """
    dst = DynamicCache(config=config)
    for bi in sorted(block_caches):
        blk = block_caches[bi]
        for li, k, v in _layer_slices(blk, layer_start, layer_end):
            dst.update(k, v, li)
    return dst



# ----------------------------------------------------------------------
# Exp15: cont-only 续写辅助(部分前缀复用的一致性校验)
# ----------------------------------------------------------------------

def append_to_cache(dst: "DynamicCache", src: "DynamicCache",
                    layer_start: int, layer_end: int) -> "DynamicCache":
    """把 src 在 [layer_start, layer_end) 区间的 KV 追加进 dst 的同层(续写)。

    返回一个新的 DynamicCache(不修改 dst/src)。用于把 cont 的 KV 续在
    prefix 缓存 KV 之后, 得到"完整序列"的 KV。
    """
    config = getattr(dst, "config", None)
    if config is None:
        config = getattr(src, "config", None)
    out = DynamicCache(config=config)
    # 先复制 dst 已缓存层
    for li, k, v in _layer_slices(dst, layer_start, layer_end):
        out.update(k, v, li)
    # 再追加 src 层
    for li, k, v in _layer_slices(src, layer_start, layer_end):
        out.update(k, v, li)
    return out


def replace_blocks_in_cache(cache: "DynamicCache", blocks: dict,
                            layer_start: int, layer_end: int) -> "DynamicCache":
    """把 cache 中 [0, n_blocks*block_tokens) 的 prefix 部分替换为 blocks 里的缓存 KV。

    blocks: {block_idx: DynamicCache(block 段 KV)}。
    返回新的 DynamicCache; 用于把"复用请求"里 edge 本地算出的 prefix KV
    替换成 cloud 缓存的(数值一致)KV, 从而与 baseline 完全等价地比较。
    """
    config = getattr(cache, "config", None)
    dst = DynamicCache(config=config)
    n_blocks = len(blocks)
    # 需要知道每个 block 的 token 数(各层同)
    for li, k, v in _layer_slices(cache, layer_start, layer_end):
        seq = k.shape[-2]
        block_tokens = 0
        # 从 blocks 的 seq 推断 block_tokens(第一个 block 的 seq)
        if n_blocks > 0:
            b0 = blocks[0]
            b0_slices = _layer_slices(b0, layer_start, layer_end)
            if b0_slices:
                block_tokens = b0_slices[0][1].shape[-2]
        # prefix 部分 = blocks 拼接
        for bi in range(n_blocks):
            b = blocks[bi]
            for bli, bk, bv in _layer_slices(b, layer_start, layer_end):
                if bli == li:
                    dst.update(bk, bv, li)
        # tail 部分 = 原 cache 从 n_blocks*block_tokens 开始
        start = n_blocks * block_tokens
        if start < seq:
            dst.update(k[:, :, start:, :], v[:, :, start:, :], li)
    return dst



def hash_chain_from(parent_hex, hidden_seq, scheme="bfloat16",
                    int8_scheme="minmax", block_tokens: int = 16):
    """从指定父哈希开始对 hidden 序列算链式 hash(用于部分前缀复用的续算部分)。

    与 hash_chain 的区别: 父哈希不是 GENESIS, 而是上一个共享 block 的 hash,
    保证「不同前缀 -> 不同链」的语义在新算的 tail 上也成立。
    """
    from ucache.hashing import block_hash, GENESIS_PARENT
    parent = bytes.fromhex(parent_hex) if parent_hex else GENESIS_PARENT
    h = hidden_seq.detach().float()
    if h.dim() == 3:
        h = h.squeeze(0)
    hashes = []
    ranges = []
    for s in range(0, h.shape[0], block_tokens):
        e = min(s + block_tokens, h.shape[0])
        bh = block_hash(parent, h[s:e], scheme, int8_scheme)
        hashes.append(bh)
        ranges.append((s, e))
        parent = bh
    return hashes, ranges
