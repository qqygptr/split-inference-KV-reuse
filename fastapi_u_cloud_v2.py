# -*- coding: utf-8 -*-
"""Exp15: 部分前缀复用 - Cloud 端(block 级缓存 + LCP 匹配)。

与 exp14 cloud 的区别:
  - 缓存按 block 组织: _blocks[block_idx][block_hash] = DynamicCache(该 block 中段 KV)
  - 匹配按最长公共 block 序列(LCP)进行, 而非整链尾 hash 精确匹配
  - warmup: edge 发完整 first_hidden + hash 链, cloud 按 block 缓存中段 KV
          并返回完整 mid_hidden(供 edge 建立第三段 prefix KV 缓存)
  - reuse : edge 发 cont 的 first_hidden(n tok) + 完整 prefix hash 链,
           cloud 按 LCP 命中 m 个 block, 拼接缓存 KV 后只续算 cont,
           返回 cont 的 mid_hidden(n 行) -> edge 第三段复用 prefix 缓存输出 logits。

协议:
  POST /v2/warmup  {first_feature:(T,H), hash_chain:[...], block_tokens}
  POST /v2/reuse   {cont_feature:(n,H), hash_chain:[...], block_tokens}
                   cont_feature 是从"第一个未匹配 block 起点"开始的 first_hidden(n tok)
  POST /v2/full    {first_feature:(T,H), block_tokens}  全量基线(不查缓存)
"""
from __future__ import annotations

import os
import sys
import time
import threading
import collections

import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from transformers.cache_utils import DynamicCache  # noqa: E402
from src.split_models import SecondQwen2ForCausalLM  # noqa: E402
from u_kv_protocol import (  # noqa: E402
    tensor_to_payload,
    payload_to_tensor,
    clone_segment,
    segment_kv_by_blocks,
    cat_block_caches,
)

MODEL_DIR = os.getenv("MODEL_DIR", os.getenv("BASE_MODEL", "Qwen2.5-1.5B-Instruct"))
DTYPE = torch.float32
CUT_FIRST = int(os.getenv("FIRST_SPLIT_LAYER", "8"))
CUT_SECOND = int(os.getenv("SECOND_SPLIT_LAYER", "20"))
_LAYOUT_FROM_CONFIG = None


def _model_layout_from_config(model_dir: str):
    global _LAYOUT_FROM_CONFIG
    if _LAYOUT_FROM_CONFIG is not None:
        return _LAYOUT_FROM_CONFIG
    try:
        from exp17_testset_matrix import _model_layout_from_config as _f
        _LAYOUT_FROM_CONFIG = _f(model_dir)
    except Exception:
        _LAYOUT_FROM_CONFIG = (28, 8, 20)
    return _LAYOUT_FROM_CONFIG


N_LAYERS, CUT_FIRST, CUT_SECOND = _model_layout_from_config(MODEL_DIR)
MAX_CACHE_BLOCKS = int(os.getenv("MAX_CACHE_BLOCKS", "1024"))
LOCK = threading.Lock()

app = FastAPI(title="U-shape Cloud v2 (block-level LCP) KV reuse service")

_model = None
_model_lock = threading.Lock()


def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                m = SecondQwen2ForCausalLM.from_pretrained(MODEL_DIR, dtype=DTYPE)
                m.eval()
                m.replace_unused_layers_with_identity(
                    min_first_split_layer_index=CUT_FIRST,
                    max_second_split_layer_index=CUT_SECOND,
                )
                _model = m
    return _model


class V2WarmupRequest(BaseModel):
    first_feature: list
    hash_chain: list              # block 级 hash 链,第 i 个对应 block i
    block_tokens: int = 16


class V2WarmupResponse(BaseModel):
    ok: bool
    cached_blocks: int = 0
    total_tokens: int = 0
    compute_ms: float = 0.0
    detail: str = ""
    mid_hidden: list = None        # 完整 mid_hidden (T, H),供 edge 缓存第三段 prefix KV


class V2ReuseRequest(BaseModel):
    cont_feature: list            # cont 的 first_hidden (n, H)
    hash_chain: list              # 完整 prefix hash 链(要和 warmup 属于同一模型/量化)
    block_tokens: int = 16


class V2ReuseResponse(BaseModel):
    ok: bool
    hit: bool
    fallback: bool = False         # True 表示零命中, 客户端应回退到全量 prefill 并缓存
    matched_blocks: int = 0        # LCP 命中的 block 数
    matched_tokens: int = 0
    cont_mid_hidden: list = None   # cont 的 mid_hidden (n, H)
    cloud_prefill_tokens: int = 0  # cloud 实际新增计算的 token 数
    total_tokens: int = 0
    compute_ms: float = 0.0
    detail: str = ""


class V2FullRequest(BaseModel):
    first_feature: list            # 完整 first_hidden (T, H)
    hash_chain: list = []
    block_tokens: int = 16


class V2ProbeRequest(BaseModel):
    hash_chain: list              # 只发 hash 链, 不发 hidden(轻量探测)
    block_tokens: int = 16


class V2ProbeResponse(BaseModel):
    ok: bool
    matched_blocks: int = 0        # 客户端据此决定从哪个 block 开始续算
    matched_tokens: int = 0
    detail: str = ""


# Exp15: block 级缓存 {block_idx: {block_hash: DynamicCache}}
_blocks: dict = {}
_block_count: int = 0
# 近似 LRU: 记录 (block_idx, block_hash) 的访问/写入顺序, 淘汰最久未用的条目。
# 前缀缓存的价值分布是「越靠前的 block 被越多请求共享」, 淘汰最小 block 下标
# 会导致 block 0 缺失 -> 所有请求 LCP 直接 break, 缓存整体失效, 因此必须按
# LRU/FIFO 而非按下标淘汰。
_access_order: "deque" = collections.deque()


def _touch(bi: int, bh: str):
    """标记 (bi,bh) 最近被使用(写入或命中): 去重后移到队列尾部(真 LRU)。

    若只 append 不去重, 同一 (bi,bh) 会重复入队, 淘汰时 popleft 拿到的是
    「最早一次」touch 记录, 等价于 FIFO——被访问最热的 block 0 仍会先被删。
    """
    try:
        _access_order.remove((bi, bh))
    except ValueError:
        pass
    _access_order.append((bi, bh))
    if len(_access_order) > 4096:
        try:
            _access_order.popleft()
        except IndexError:
            pass


def _store_blocks(blocks: dict, chain: list) -> int:
    """把 block 级 KV 按 hash 存入缓存字典, 返回新增后/裁剪后的条目数。"""
    global _block_count
    with LOCK:
        for bi, blk in blocks.items():
            if bi >= len(chain):
                break
            bh = chain[bi]
            _blocks.setdefault(bi, {})[bh] = clone_segment(blk, CUT_FIRST, CUT_SECOND)
            _touch(bi, bh)
        _block_count = sum(len(d) for d in _blocks.values())
        # 近似 LRU 淘汰: 从队列头部(最久未用)开始删, 而不是删最小 block 下标
        if _block_count > MAX_CACHE_BLOCKS:
            while _block_count > MAX_CACHE_BLOCKS and _access_order:
                drop_bi, drop_bh = _access_order.popleft()
                if drop_bi in _blocks and drop_bh in _blocks[drop_bi]:
                    _blocks[drop_bi].pop(drop_bh, None)
                    if not _blocks[drop_bi]:
                        _blocks.pop(drop_bi, None)
                    _block_count = sum(len(d) for d in _blocks.values())
    return _block_count


@app.post("/v2/warmup", response_model=V2WarmupResponse)
def v2_warmup(req: V2WarmupRequest):
    """Edge 发完整 first_hidden + hash 链, cloud 按 block 缓存中段 KV。"""
    global _block_count
    t0 = time.perf_counter()
    first_feature = _maybe_add_batch(payload_to_tensor(tensor_to_payload_passthrough(req.first_feature))).float()
    chain = list(req.hash_chain)
    model = _get_model()

    with torch.no_grad():
        out = model(
            inputs_embeds=first_feature,
            first_split_layer_index=CUT_FIRST,
            second_split_layer_index=CUT_SECOND,
            use_cache=True,
            past_key_values=None,
        )
    mid_cache = out.past_key_values
    mid = out.last_hidden_state[0].float()

    # 按 block 切分并存储
    blocks = segment_kv_by_blocks(mid_cache, CUT_FIRST, CUT_SECOND, block_tokens=req.block_tokens)
    _store_blocks(blocks, chain)

    dt_ms = (time.perf_counter() - t0) * 1000
    print(f"[Cloud v2] warmup blocks={len(blocks)} token={first_feature.shape[1]} "
          f"time={dt_ms:.1f}ms", flush=True)
    resp = V2WarmupResponse(
        ok=True, cached_blocks=len(blocks),
        total_tokens=int(first_feature.shape[1]),
        compute_ms=round(dt_ms, 3),
        detail=f"warmup ok in {dt_ms:.1f}ms",
        mid_hidden=mid.tolist(),
    )
    return resp


@app.post("/v2/reuse", response_model=V2ReuseResponse)
def v2_reuse(req: V2ReuseRequest):
    """LCP 匹配 + cont-only 续算: 返回 cont 的 mid_hidden(n 行)。"""
    t0 = time.perf_counter()
    chain = list(req.hash_chain)
    model = _get_model()

    cont_feature = _maybe_add_batch(payload_to_tensor(tensor_to_payload_passthrough(req.cont_feature))).float()
    n_cont = int(cont_feature.shape[1])

    # LCP 匹配 + 拼接缓存 KV 在同一个锁作用域内完成(原子):
    # 若拆成两次加锁, 两次之间条目可能被其他请求淘汰 -> KeyError -> 500
    with LOCK:
        m = 0
        for bi in range(len(chain)):
            d = _blocks.get(bi)
            if d is None or chain[bi] not in d:
                break
            m += 1
        matched_tokens = m * int(req.block_tokens)
        if m == 0:
            block_caches = None
        else:
            block_caches = {}
            for bi in range(m):
                block_caches[bi] = _blocks[bi][chain[bi]]
                _touch(bi, chain[bi])

    if m == 0:
        dt_ms = (time.perf_counter() - t0) * 1000
        print(f"[Cloud v2] REUSE MISS matched_blocks=0 time={dt_ms:.1f}ms", flush=True)
        # 零命中: 通知客户端回退到全量 prefill + 建缓存(见 /v2/prefill)
        return V2ReuseResponse(ok=True, hit=False, fallback=True,
                               matched_blocks=0,
                               matched_tokens=0, cloud_prefill_tokens=n_cont,
                               total_tokens=n_cont,
                               compute_ms=round(dt_ms, 3),
                               detail="no block match, fallback to full prefill")

    merged = cat_block_caches(block_caches, CUT_FIRST, CUT_SECOND,
                              config=getattr(model, "config", None))

    # 只计算 cont 部分(续在匹配 prefix KV 后)
    with torch.no_grad():
        out = model(
            inputs_embeds=cont_feature,
            first_split_layer_index=CUT_FIRST,
            second_split_layer_index=CUT_SECOND,
            use_cache=True,
            past_key_values=merged,
        )
    mid = out.last_hidden_state[0].float()
    dt_ms = (time.perf_counter() - t0) * 1000
    n_prefill = n_cont
    print(f"[Cloud v2] REUSE HIT matched_blocks={m} saved={matched_tokens} "
          f"prefill={n_prefill}/{matched_tokens + n_cont} time={dt_ms:.1f}ms", flush=True)
    return V2ReuseResponse(ok=True, hit=True, matched_blocks=m,
                           matched_tokens=matched_tokens,
                           cont_mid_hidden=mid.tolist(),
                           cloud_prefill_tokens=n_prefill,
                           total_tokens=matched_tokens + n_cont,
                           compute_ms=round(dt_ms, 3),
                           detail=f"matched {m} blocks, prefill {n_prefill}/{matched_tokens + n_cont} in {dt_ms:.1f}ms")


@app.post("/v2/probe", response_model=V2ProbeResponse)
def v2_probe(req: V2ProbeRequest):
    """hash-only 探测: 客户端在不知道共享长度时, 先只发 hash 链获取 m。

    解决「客户端不知道该从哪个位置切 cont」的协议结构性问题:
    阶段1 probe: hash_chain -> m (零 hidden 传输, 零计算)
    阶段2 reuse : cont_feature(从 m 处开始) -> cont_mid_hidden
    """
    chain = list(req.hash_chain)
    with LOCK:
        m = 0
        for bi in range(len(chain)):
            d = _blocks.get(bi)
            if d is None or chain[bi] not in d:
                break
            m += 1
            _touch(bi, chain[bi])
    return V2ProbeResponse(ok=True, matched_blocks=m,
                           matched_tokens=m * int(req.block_tokens),
                           detail=f"probe matched {m} blocks")


def _maybe_add_batch(t: torch.Tensor) -> torch.Tensor:
    """协议统一传 2D (T,H) 序列; 若客户端发的是 3D (1,T,H) 也兼容。"""
    if t.dim() == 2:
        return t.unsqueeze(0)
    return t


def tensor_to_payload_passthrough(data: list):
    arr = np.asarray(data, dtype="<f4")
    return {"shape": list(arr.shape), "data": arr.tobytes().hex()}


@app.post("/v2/full", response_model=V2ReuseResponse)
def v2_full(req: V2FullRequest):
    """全量基线: 不查缓存, cloud 跑完整 first_feature。"""
    t0 = time.perf_counter()
    model = _get_model()
    first_feature = _maybe_add_batch(payload_to_tensor(tensor_to_payload_passthrough(req.first_feature))).float()
    total_tokens = int(first_feature.shape[1])
    with torch.no_grad():
        out = model(
            inputs_embeds=first_feature,
            first_split_layer_index=CUT_FIRST,
            second_split_layer_index=CUT_SECOND,
            use_cache=False,
            past_key_values=None,
        )
    mid = out.last_hidden_state[0].float()
    dt_ms = (time.perf_counter() - t0) * 1000
    print(f"[Cloud v2] FULL baseline tokens={total_tokens} time={dt_ms:.1f}ms", flush=True)
    return V2ReuseResponse(ok=True, hit=False, matched_blocks=0, matched_tokens=0,
                           cont_mid_hidden=mid.tolist(),
                           cloud_prefill_tokens=total_tokens,
                           total_tokens=total_tokens,
                           compute_ms=round(dt_ms, 3),
                           detail=f"full baseline in {dt_ms:.1f}ms")


@app.post("/v2/prefill", response_model=V2ReuseResponse)
def v2_prefill(req: V2FullRequest):
    """全量 prefill + 建缓存(冷启动/miss 回退路径)。

    与 /v2/warmup 的差别: 返回完整 mid_hidden 用于 edge 第三段续算,
    同时把完整序列的 block KV 存入缓存(等价于 full + warmup 合并)。
    """
    t0 = time.perf_counter()
    model = _get_model()
    first_feature = _maybe_add_batch(payload_to_tensor(tensor_to_payload_passthrough(req.first_feature))).float()
    chain = list(req.hash_chain)
    total_tokens = int(first_feature.shape[1])
    with torch.no_grad():
        out = model(
            inputs_embeds=first_feature,
            first_split_layer_index=CUT_FIRST,
            second_split_layer_index=CUT_SECOND,
            use_cache=True,
            past_key_values=None,
        )
    mid = out.last_hidden_state[0].float()
    blocks = segment_kv_by_blocks(out.past_key_values, CUT_FIRST, CUT_SECOND,
                                  block_tokens=req.block_tokens)
    _store_blocks(blocks, chain)
    dt_ms = (time.perf_counter() - t0) * 1000
    print(f"[Cloud v2] PREFILL+CACHE tokens={total_tokens} blocks={len(blocks)} "
          f"time={dt_ms:.1f}ms", flush=True)
    return V2ReuseResponse(ok=True, hit=False, fallback=False,
                           matched_blocks=0, matched_tokens=0,
                           cont_mid_hidden=mid.tolist(),
                           cloud_prefill_tokens=total_tokens,
                           total_tokens=total_tokens,
                           compute_ms=round(dt_ms, 3),
                           detail=f"prefill+cache {total_tokens} tok in {dt_ms:.1f}ms")


@app.get("/v2/health")
def health():
    with LOCK:
        n = _block_count
        n_idx = len(_blocks)
    return {"ok": True, "cached_block_entries": n, "cached_block_indices": n_idx,
            "model": MODEL_DIR, "cut": [CUT_FIRST, CUT_SECOND, N_LAYERS]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8002")))
