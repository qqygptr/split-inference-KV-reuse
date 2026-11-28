# -*- coding: utf-8 -*-
"""Exp16: U 型推理 KV 缓存复用实验矩阵(基于 exp15 的可配置化拓展)。

与 exp15 的关系:
  - exp15 验证了方案正确性的完整闭环(6 场景全 PASS)。
  - exp16 把同一套协议参数化, 跑论文需要的实验矩阵:
      M0 基础正确性: 沿袭 exp15 的 6 场景(quick mode)
      M1 长度扫描:   前缀长度分布对 LCP 命中率/节省率的影响
      M2 block 消融: block_tokens 8/16/32 对命中粒度与传输-计算的影响
      M3 RTT 扫描:   模拟 edge<->cloud 网络往返延迟对复用收益的影响
      M4 生成一致性: 复用路径连续 decode N token 的 perplexity 与采样分布
  - 所有矩阵共用一套 cloud 客户端(端口默认 8002, fastapi_u_cloud_v2)。

注意:
  - cloud 缓存按 block 组织, 不同 block_tokens 产生的 hash 链天然隔离,
    同一服务可同时承载多个 block 粒度实验(需在 warmup/reuse 传一致 block_tokens)。
  - 每个矩阵子实验会把上一轮的缓存清掉(通过参数固定不同 prefix, 或依赖天然隔离)。

测量指标(每轮 jsonl):
  matched_blocks / matched_tokens / saved_prefix_tokens / saved_ratio
  reuse_ttfb_ms / baseline_ttfb_ms / reuse_cloud_compute_ms / baseline_cloud_compute_ms
  reuse_network_ms / reuse_transfer_bytes / baseline_transfer_bytes
  top1_equal / logits_max_abs / mid_max_abs
"""
from __future__ import annotations

# 缓解本机 PyTorch c10.dll 0xC0000005 崩溃: 限制 OpenMP/MKL 线程数,
# 避免多进程同时加载权重时线程竞争导致访问冲突。
import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "2")
_os.environ.setdefault("MKL_NUM_THREADS", "2")
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
_os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import argparse
import os
import sys
import time
import json
import math

import torch
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from transformers import AutoTokenizer  # noqa: E402
from src.split_models import FirstQwen2ForCausalLM, ThirdQwen2ForCausalLM  # noqa: E402
from u_kv_protocol import (
    boundary_hash_chain,
    hash_chain,
    hash_chain_from,
    hex_id,
    segment_kv_by_blocks,
    cat_block_caches,
)  # noqa: E402
from exp_record import ExpRecorder, json_request_bytes  # noqa: E402

MODEL_DIR = os.getenv("MODEL_DIR", os.getenv("BASE_MODEL", "Qwen2.5-1.5B-Instruct"))
DTYPE = torch.float32
CUT_FIRST = 8
CUT_SECOND = 20
N_LAYERS = 28
BLOCK_TOKENS = int(os.getenv("BLOCK_TOKENS", "16"))
CLOUD_URL = os.getenv("CLOUD_URL", "http://127.0.0.1:8002")
SIM_RTT_MS = float(os.getenv("SIM_RTT_MS", "0"))   # 模拟 edge<->cloud 往返延迟(仅客户端计时)

FILLER = "This is a neutral filler sentence used to extend the length. "
CONT = " Now explain why renewable energy systems can improve long-term electricity reliability."


def _encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def _pad_to(tok, base_ids, filler_ids, target):
    need = target - len(base_ids)
    if need <= 0:
        return base_ids[:target]
    cont, i = [], 0
    while len(cont) < need:
        cont.append(filler_ids[i % len(filler_ids)])
        i += 1
    return base_ids + cont[:need]


def _mk_prefix(tok, seed_text, target):
    return _pad_to(tok, _encode(tok, seed_text), _encode(tok, FILLER), target)


_EDGE = None


def _load_edge():
    global _EDGE
    if _EDGE is not None:
        return _EDGE
    first = FirstQwen2ForCausalLM.from_pretrained(MODEL_DIR, dtype=DTYPE)
    third = ThirdQwen2ForCausalLM.from_pretrained(MODEL_DIR, dtype=DTYPE)
    for m in (first, third):
        m.eval()
    first.replace_unused_layers_with_identity(max_first_split_layer_index=CUT_FIRST)
    third.replace_unused_layers_with_identity(min_second_split_layer_index=CUT_SECOND)
    _EDGE = (first, third)
    return _EDGE


@torch.no_grad()
def _run_first(model, input_ids, past=None, use_cache=True):
    out = model(input_ids=input_ids, first_split_layer_index=CUT_FIRST,
                use_cache=use_cache, past_key_values=past)
    return out.last_hidden_state, out.past_key_values


@torch.no_grad()
def _run_third(model, mid_hidden, past=None, use_cache=True):
    out = model(inputs_embeds=mid_hidden, second_split_layer_index=CUT_SECOND,
                use_cache=use_cache, past_key_values=past)
    return out.logits, out.past_key_values


def _hash_chain_of(hidden, block_tokens=None):
    """hidden:(1,T,H) -> block 级 hash 链(hex 列表)。"""
    h = hidden[0].detach().float()
    bt = block_tokens or BLOCK_TOKENS
    return boundary_hash_chain(h, block_tokens=bt)


def _lcp_tokens(a, b):
    """返回两个 token 序列的最长公共前缀长度。"""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _cat_blocks(blocks, layer_start, layer_end, config):
    if not blocks:
        return None
    return cat_block_caches(blocks, layer_start, layer_end, config=config)


# ----------------------------------------------------------------------
# Cloud 客户端(sim_rtt 只影响本地计时, 不改变协议)
# ----------------------------------------------------------------------

def _sim(net_ms=None):
    if net_ms is None:
        net_ms = SIM_RTT_MS
    if net_ms > 0:
        time.sleep(net_ms / 1000.0)


def cloud_warmup(first_hidden, hash_chain, block_tokens=None, sim_rtt=None):
    bt = block_tokens or BLOCK_TOKENS
    payload = {"first_feature": first_hidden[0].tolist(),
               "hash_chain": hash_chain, "block_tokens": bt}
    req_bytes = json_request_bytes(payload)
    t0 = time.perf_counter()
    _sim(sim_rtt)
    r = requests.post(f"{CLOUD_URL}/v2/warmup", json=payload, timeout=600)
    r.raise_for_status()
    j = r.json()
    j["_req_bytes"] = req_bytes
    j["_resp_bytes"] = len(r.content)
    j["_rtt_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return j


def cloud_reuse(cont_hidden, hash_chain, block_tokens=None, sim_rtt=None):
    bt = block_tokens or BLOCK_TOKENS
    payload = {"cont_feature": cont_hidden[0].tolist(),
               "hash_chain": hash_chain, "block_tokens": bt}
    req_bytes = json_request_bytes(payload)
    t0 = time.perf_counter()
    _sim(sim_rtt)
    r = requests.post(f"{CLOUD_URL}/v2/reuse", json=payload, timeout=600)
    r.raise_for_status()
    j = r.json()
    j["_req_bytes"] = req_bytes
    j["_resp_bytes"] = len(r.content)
    j["_rtt_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return j


def cloud_probe(hash_chain, block_tokens=None, sim_rtt=None):
    bt = block_tokens or BLOCK_TOKENS
    payload = {"hash_chain": hash_chain, "block_tokens": bt}
    req_bytes = json_request_bytes(payload)
    t0 = time.perf_counter()
    _sim(sim_rtt)
    r = requests.post(f"{CLOUD_URL}/v2/probe", json=payload, timeout=600)
    r.raise_for_status()
    j = r.json()
    j["_req_bytes"] = req_bytes
    j["_resp_bytes"] = len(r.content)
    j["_rtt_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return j


def cloud_prefill(first_hidden, hash_chain, block_tokens=None, sim_rtt=None):
    bt = block_tokens or BLOCK_TOKENS
    payload = {"first_feature": first_hidden[0].tolist(),
               "hash_chain": hash_chain, "block_tokens": bt}
    req_bytes = json_request_bytes(payload)
    t0 = time.perf_counter()
    _sim(sim_rtt)
    r = requests.post(f"{CLOUD_URL}/v2/prefill", json=payload, timeout=600)
    r.raise_for_status()
    j = r.json()
    j["_req_bytes"] = req_bytes
    j["_resp_bytes"] = len(r.content)
    j["_rtt_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return j


def run_baseline_full(full_ids, first, third, block_tokens=None, sim_rtt=None):
    """全量基线: edge 首段 + cloud v2/full + edge 尾部。"""
    bt = block_tokens or BLOCK_TOKENS
    ids = torch.tensor([full_ids], dtype=torch.long)
    h1, _ = _run_first(first, ids, past=None, use_cache=False)
    payload = {"first_feature": h1[0].tolist(), "hash_chain": [], "block_tokens": bt}
    req_bytes = json_request_bytes(payload)
    t0 = time.perf_counter()
    _sim(sim_rtt)
    r = requests.post(f"{CLOUD_URL}/v2/full", json=payload, timeout=600)
    r.raise_for_status()
    rtt = (time.perf_counter() - t0) * 1000
    j = r.json()
    resp_bytes = len(r.content)
    mid = torch.tensor(j["cont_mid_hidden"]).unsqueeze(0).float()
    lg, _ = _run_third(third, mid, past=None, use_cache=False)
    return lg, h1, mid, req_bytes, resp_bytes, rtt, float(j.get("compute_ms", 0.0))


# ----------------------------------------------------------------------
# M0: 基础正确性(沿袭 exp15 六场景)
# ----------------------------------------------------------------------

def run_scenario_pair(tok, first, third, rec, name,
                      pfx_w, tail_w, pfx_r, tail_r, expect_shared,
                      block_tokens=None, sim_rtt=None, use_probe=True):
    """warmup(建缓存) + reuse(两阶段) + baseline 对比。

    返回 dict 或 None(失败时)。所有耗时在客户端累计, sim_rtt 计入网络。
    """
    bt = block_tokens or BLOCK_TOKENS
    full_w = pfx_w + tail_w
    full_r = pfx_r + tail_r
    print(f"\n--- {name} (期望共享 {expect_shared} tok) ---")
    print(f"  warmup: prefix_w={len(pfx_w)} tail_w={len(tail_w)} total={len(full_w)}")
    print(f"  reuse : prefix_r={len(pfx_r)} tail_r={len(tail_r)} total={len(full_r)}")

    # warmup: full run + cache
    ids_w = torch.tensor([full_w], dtype=torch.long)
    h1_w, c1_w = _run_first(first, ids_w, past=None, use_cache=True)
    chain_w = _hash_chain_of(h1_w, bt)
    wk = cloud_warmup(h1_w, chain_w, bt, sim_rtt=sim_rtt)
    if not wk.get("ok"):
        print(f"  warmup fail: {wk.get('detail')}")
        return None
    mid_w = torch.tensor(wk["mid_hidden"]).unsqueeze(0).float()
    _, c3_w = _run_third(third, mid_w, past=None, use_cache=True)
    edge_blocks_first = segment_kv_by_blocks(c1_w, 0, CUT_FIRST, block_tokens=bt)
    edge_blocks_third = segment_kv_by_blocks(c3_w, CUT_SECOND, N_LAYERS, block_tokens=bt)

    # 匹配共享 block 数
    L = _lcp_tokens(pfx_w, pfx_r)
    m = L // bt
    start_r = m * bt
    not_shared_r = pfx_r[start_r:] + tail_r

    # Edge 用共享前缀缓存 KV 续算未匹配部分
    first_past = _cat_blocks({bi: edge_blocks_first[bi] for bi in range(m) if bi in edge_blocks_first},
                             0, CUT_FIRST, config_first)
    _t0 = time.perf_counter()
    h1_r, _ = _run_first(first, torch.tensor([not_shared_r], dtype=torch.long),
                         past=first_past, use_cache=True)
    edge_first_ms = (time.perf_counter() - _t0) * 1000

    # 复合 hash 链
    chain_r = list(chain_w[:m])
    if len(pfx_r) > start_r:
        extra = pfx_r[start_r:]
        extra_hashes, _ = hash_chain_from(chain_w[m - 1] if m > 0 else None,
                                          h1_r[0][:len(extra), :].detach(),
                                          scheme="bfloat16", block_tokens=bt)
        chain_r += [hex_id(x) for x in extra_hashes]

    # 两阶段: probe -> reuse。
    # 计时口径: 真实复用路径的 TTFB 应包含两次往返(probe + reuse),
    # 因此 t0 放在 probe 之前; 另单独记录 probe_ms 供网络/计算分解。
    t0 = time.perf_counter()
    if use_probe:
        pr = cloud_probe(chain_r, bt, sim_rtt=sim_rtt)
        m_probe = pr.get("matched_blocks", -1)
        assert m_probe == m, f"probe {m_probe} != edge LCP {m}"
        probe_ms = (time.perf_counter() - t0) * 1000
    else:
        probe_ms = 0.0
    resp = cloud_reuse(h1_r, chain_r, bt, sim_rtt=sim_rtt)
    t_reuse = (time.perf_counter() - t0) * 1000
    reuse_cloud_seg_ms = max(0.0, t_reuse - probe_ms)
    if not resp.get("ok"):
        print(f"  reuse fail: {resp.get('detail')}")
        return None
    m2 = resp.get("matched_blocks", 0)
    assert m2 == m, f"cloud LCP {m2} != edge LCP {m}"
    mid_q = torch.tensor(resp["cont_mid_hidden"]).unsqueeze(0).float()

    # edge third 段
    third_past = _cat_blocks({bi: edge_blocks_third[bi] for bi in range(m) if bi in edge_blocks_third},
                             CUT_SECOND, N_LAYERS, config_third)
    _t0 = time.perf_counter()
    lg_r, _ = _run_third(third, mid_q, past=third_past, use_cache=True)
    edge_third_ms = (time.perf_counter() - _t0) * 1000

    # baseline 分段计时: edge-first / cloud / edge-third 三段(与 run_baseline_full 等效)
    _tb = time.perf_counter()
    h1_b, _ = _run_first(first, torch.tensor([full_r], dtype=torch.long),
                         past=None, use_cache=False)
    base_edge_first_ms = (time.perf_counter() - _tb) * 1000
    _tb = time.perf_counter()
    b_payload = {"first_feature": h1_b[0].tolist(), "hash_chain": [], "block_tokens": bt}
    req_b = json_request_bytes(b_payload)
    _sim(sim_rtt)
    rb = requests.post(f"{CLOUD_URL}/v2/full", json=b_payload, timeout=600)
    rb.raise_for_status()
    resp_b = len(rb.content)
    rtt_b_full = (time.perf_counter() - _tb) * 1000
    bj = rb.json()
    mid_b = torch.tensor(bj["cont_mid_hidden"]).unsqueeze(0).float()
    base_cloud_ms = max(0.0, rtt_b_full - float(bj.get("compute_ms", 0)))
    rtt_b = rtt_b_full
    base_compute_ms = float(bj.get("compute_ms", 0))
    _tb = time.perf_counter()
    lg_b, _ = _run_third(third, mid_b, past=None, use_cache=False)
    base_edge_third_ms = (time.perf_counter() - _tb) * 1000

    n_left = len(full_r) - start_r
    A = lg_r[0].float()
    B = lg_b[0, start_r:].float()
    assert A.shape == B.shape, f"shape mismatch A={A.shape} B={B.shape} start={start_r} T={len(full_r)}"
    d = A - B
    top1_eq = torch.all(torch.argmax(A, dim=-1) == torch.argmax(B, dim=-1)).item()
    max_abs = float(d.abs().max())
    mid_d = float((mid_q[0] - mid_b[0, start_r:]).abs().max())
    matched_tokens = m * bt
    saved_ratio = matched_tokens / len(full_r) if len(full_r) > 0 else 0.0

    print(f"  matched_blocks={m} matched_tokens={matched_tokens} "
          f"(期望 {expect_shared}) top1_eq={top1_eq} logits_max_abs={max_abs:.3e} mid_max_abs={mid_d:.3e}")
    print(f"  TTFB: reuse={t_reuse:.1f}ms baseline={rtt_b:.1f}ms 传输: "
          f"reuse={resp.get('_req_bytes', 0) + resp.get('_resp_bytes', 0)}B "
          f"baseline={req_b + resp_b}B")

    rec.round(
        scenario=name, expect_shared_tokens=expect_shared,
        matched_blocks=m, matched_tokens=matched_tokens,
        n_cont=len(tail_r), total_tokens=len(full_r),
        saved_prefix_tokens=matched_tokens, saved_ratio=round(saved_ratio, 4),
        logits_max_abs=max_abs, mid_max_abs=mid_d, top1_equal=top1_eq,
        reuse_ttfb_ms=round(t_reuse, 3), baseline_ttfb_ms=round(rtt_b, 3),
        reuse_cloud_compute_ms=round(resp.get("compute_ms", 0), 3),
        baseline_cloud_compute_ms=round(base_compute_ms, 3),
        probe_ms=round(probe_ms, 3),
        # reuse_network_ms: 仅 reuse 单次请求的往返中「非服务端计算」部分(网络+序列化),
        # 由客户端测得 rtt 减去服务端 compute_ms; 纯网络延迟另由 sim_rtt 说明。
        reuse_network_ms=round(max(0.0, resp.get("_rtt_ms", 0) - resp.get("compute_ms", 0)), 3),
        # total_network_ms: 两阶段复用协议(probe + reuse)的真实网络/序列化开销合计,
        # 画"RTT vs TTFB"曲线请用此字段, 避免只算 reuse 单次而低估 ~50% 网络延迟。
        total_network_ms=round(probe_ms + max(0.0, resp.get("_rtt_ms", 0) - resp.get("compute_ms", 0)), 3),
        reuse_transfer_bytes=resp.get("_req_bytes", 0) + resp.get("_resp_bytes", 0),
        baseline_transfer_bytes=req_b + resp_b,
        # 分段延迟(客户端计时, ms)
        edge_first_ms=round(edge_first_ms, 3),
        edge_third_ms=round(edge_third_ms, 3),
        reuse_cloud_seg_ms=round(reuse_cloud_seg_ms, 3),
        base_edge_first_ms=round(base_edge_first_ms, 3),
        base_edge_third_ms=round(base_edge_third_ms, 3),
        base_cloud_seg_ms=round(base_cloud_ms, 3),
        block_tokens=bt, sim_rtt_ms=(sim_rtt if sim_rtt is not None else SIM_RTT_MS),
    )
    return resp


def _now_stamp():
    return time.strftime("%H%M%S_") + str(int(time.time() * 1000) % 100000)


def run_m0(tok, first, third, rec):
    """基础正确性六场景(共享率梯度 + 前缀增长/缩短 + miss 回退)。"""
    print("\n" + "=" * 72)
    print("M0 基础正确性(沿袭 exp15)")
    print("=" * 72)
    pa = _mk_prefix(tok, "This is a shared system prompt for scenario A. "
                        "Both requests share this exact same context.", 64)
    shared32 = _mk_prefix(tok, "Shared context for partial reuse testing of ", 32)
    tail_b1 = _mk_prefix(tok, "The first session then continues with its own unique details.", 32)
    tail_b2 = _mk_prefix(tok, "The second session then continues with different unique details.", 32)
    extra32 = _encode(tok, " Plus additional context that only the first request has, "
                            "so the second request shares just the first sixty-four tokens.")[:32]
    grow32 = _mk_prefix(tok, " A distinct extension continuing the shared context with extra "
                             "tokens that only the second request carries forward.", 32)
    pgrow = shared32 + grow32
    cont = _encode(tok, CONT)

    scenarios = [
        ("M0_A_full_shared", pa, [], pa, cont, 64),
        ("M0_B_half_shared", shared32, tail_b1, shared32, tail_b2 + cont, 32),
        ("M0_C_incremental", pa, extra32, pa, cont, 64),
        ("M0_D_grow_prefix", shared32, tail_b1, pgrow, cont, 32),
        ("M0_F_short_prefix", pa, [], pa[:32], cont, 32),
    ]
    for name, pw, tw, pr, tr, exp in scenarios:
        run_scenario_pair(tok, first, third, rec, name, pw, tw, pr, tr, exp)

    # E: miss 回退 + 二跳 probe
    # 注意: 每次运行都要是「真正全新」的 prefix, 否则缓存命中导致 probe>0, 破坏 miss 语义。
    # 用 run 级时间戳嵌入 seed, 保证跨运行不复用同一 pe。
    print("\n--- M0_E_miss_fallback (全新 prefix 零命中回退) ---")
    _e_seed = ("A completely new system prompt that has never been cached before. "
               f"Unique per run: {_now_stamp()}. It shares nothing with earlier prefixes.")
    pe = _mk_prefix(tok, _e_seed, 64)
    cont_e1 = _encode(tok, " First question about this brand-new context.")
    full_e1 = pe + cont_e1
    h1_e, c1_e = _run_first(first, torch.tensor([full_e1], dtype=torch.long),
                            past=None, use_cache=True)
    chain_e = _hash_chain_of(h1_e, BLOCK_TOKENS)
    t_cold0 = time.perf_counter()
    probe_e = cloud_probe(chain_e, BLOCK_TOKENS)
    m_probe = probe_e.get("matched_blocks", 0)
    print(f"  [E.1] probe: ok={probe_e.get('ok')} matched={m_probe} (全新 prefix 期望 0)")
    assert m_probe == 0
    pfe = cloud_prefill(h1_e, chain_e, BLOCK_TOKENS)
    cold_cloud_ms = (time.perf_counter() - t_cold0) * 1000
    assert pfe.get("ok")
    mid_e1 = torch.tensor(pfe["cont_mid_hidden"]).unsqueeze(0).float()
    _, c3_e = _run_third(third, mid_e1, past=None, use_cache=True)
    ebf = segment_kv_by_blocks(c1_e, 0, CUT_FIRST, block_tokens=BLOCK_TOKENS)
    ebt = segment_kv_by_blocks(c3_e, CUT_SECOND, N_LAYERS, block_tokens=BLOCK_TOKENS)

    cont_e2 = _encode(tok, " Second question reusing the now-cached system prompt.")
    full_e2 = pe + cont_e2
    probe_e2 = cloud_probe(chain_e, BLOCK_TOKENS)
    m_probe2 = probe_e2.get("matched_blocks", 0)
    print(f"  [E.2] probe: matched={m_probe2} (期望 {len(pe) // BLOCK_TOKENS})")
    assert m_probe2 == len(pe) // BLOCK_TOKENS
    start_e = m_probe2 * BLOCK_TOKENS
    not_shared_e = pe[start_e:] + cont_e2
    fp_e = _cat_blocks({bi: ebf[bi] for bi in range(m_probe2)}, 0, CUT_FIRST, config_first)
    h1_e2, _ = _run_first(first, torch.tensor([not_shared_e], dtype=torch.long),
                          past=fp_e, use_cache=True)
    resp_e2 = cloud_reuse(h1_e2, chain_e[:m_probe2], BLOCK_TOKENS)
    assert resp_e2.get("ok") and not resp_e2.get("fallback")
    assert resp_e2.get("matched_blocks", 0) == m_probe2
    print(f"  [E.2] 2nd-hop reuse: matched={resp_e2.get('matched_blocks')} "
          f"({resp_e2.get('matched_tokens')} tok saved), prefill={resp_e2.get('cloud_prefill_tokens')}")
    mid_e2 = torch.tensor(resp_e2["cont_mid_hidden"]).unsqueeze(0).float()
    tp_e = _cat_blocks({bi: ebt[bi] for bi in range(m_probe2)}, CUT_SECOND, N_LAYERS, config_third)
    lg_e2, _ = _run_third(third, mid_e2, past=tp_e, use_cache=True)
    lg_eb, _, mid_eb, req_eb, resp_eb, rtt_eb, base_compute_eb = run_baseline_full(full_e2, first, third)
    n_e = len(full_e2) - start_e
    A_e = lg_e2[0].float()
    B_e = lg_eb[0, start_e:].float()
    assert A_e.shape == B_e.shape
    top1_e = torch.all(torch.argmax(A_e, dim=-1) == torch.argmax(B_e, dim=-1)).item()
    max_abs_e = float((A_e - B_e).abs().max())
    print(f"  [E.2] 2nd-hop vs baseline: top1_eq={top1_e} logits_max_abs={max_abs_e:.3e}")
    rec.round(
        scenario="M0_E_miss_fallback", expect_shared_tokens=len(pe),
        matched_blocks=resp_e2.get("matched_blocks", 0),
        matched_tokens=resp_e2.get("matched_tokens", 0),
        n_cont=len(cont_e2), total_tokens=len(full_e2),
        saved_prefix_tokens=resp_e2.get("matched_tokens", 0),
        saved_ratio=round(resp_e2.get("matched_tokens", 0) / len(full_e2), 4),
        logits_max_abs=max_abs_e,
        mid_max_abs=float((mid_e2[0] - mid_eb[0, start_e:]).abs().max()),
        top1_equal=top1_e,
        reuse_ttfb_ms=round(resp_e2.get("_rtt_ms", 0), 3),
        baseline_ttfb_ms=round(rtt_eb, 3),
        cold_cloud_ms=round(cold_cloud_ms, 3),
        reuse_cloud_compute_ms=round(resp_e2.get("compute_ms", 0), 3),
        baseline_cloud_compute_ms=round(base_compute_eb, 3),
        reuse_network_ms=round(max(0.0, resp_e2.get("_rtt_ms", 0) - resp_e2.get("compute_ms", 0)), 3),
        reuse_transfer_bytes=resp_e2.get("_req_bytes", 0) + resp_e2.get("_resp_bytes", 0),
        baseline_transfer_bytes=req_eb + resp_eb,
        block_tokens=BLOCK_TOKENS, sim_rtt_ms=SIM_RTT_MS,
    )


# ----------------------------------------------------------------------
# M1: 长度扫描
# ----------------------------------------------------------------------

def run_m1(tok, first, third, rec):
    """前缀长度 = 32/64/96/128/192/256, 两请求共享前 32 tok, 测 LCP 命中率/节省率。"""
    print("\n" + "=" * 72)
    print("M1 长度扫描: 前缀长度对 LCP 命中率/节省率")
    print("=" * 72)
    cont = _encode(tok, CONT)
    seeds = {
        32: "System prompt for length sweep at 32 tokens. ",
        64: "System prompt for length sweep at 64 tokens. ",
        96: "System prompt for length sweep at ninety-six tokens. ",
        128: "System prompt for length sweep at one hundred twenty eight tokens. ",
        192: "System prompt for length sweep at one hundred ninety two tokens. ",
        256: "System prompt for length sweep at two hundred fifty six tokens. ",
    }
    shared32 = _mk_prefix(tok, "Common shared prefix for all length-sweep requests, "
                               "covering the first two blocks exactly.", 32)
    for plen in [32, 64, 96, 128, 192, 256]:
        # warmup: shared32 + 各自 fill 到 plen; reuse: shared32 + 新 fill 到 plen
        tail_w = _mk_prefix(tok, seeds[plen], plen - 32)
        # tail_r 与 tail_w 不同, 保证只有前 32 共享
        tail_r = _mk_prefix(tok, " Alternative session-specific extension filling the "
                                  "remaining context for the second request.", plen - 32)
        run_scenario_pair(
            tok, first, third, rec,
            f"M1_len{plen}", shared32, tail_w, shared32, tail_r + cont, 32,
            block_tokens=16,
        )


# ----------------------------------------------------------------------
# M2: block_tokens 消融
# ----------------------------------------------------------------------

def run_m2(tok, first, third, rec):
    """block_tokens 8/16/32, 固定请求, 测命中粒度与传输/计算权衡。"""
    print("\n" + "=" * 72)
    print("M2 block 消融: block_tokens 8/16/32")
    print("=" * 72)
    pa = _mk_prefix(tok, "This is a shared system prompt for scenario A. "
                         "Both requests share this exact same context.", 64)
    cont = _encode(tok, CONT)
    for bt in [8, 16, 32]:
        run_scenario_pair(tok, first, third, rec,
                          f"M2_bt{bt}", pa, [], pa, cont, 64,
                          block_tokens=bt)


# ----------------------------------------------------------------------
# M3: RTT 扫描
# ----------------------------------------------------------------------

def run_m3(tok, first, third, rec):
    """模拟 edge<->cloud RTT 对复用收益的影响。"""
    print("\n" + "=" * 72)
    print("M3 RTT 扫描: 网络延迟对复用收益的影响")
    print("=" * 72)
    pa = _mk_prefix(tok, "This is a shared system prompt for scenario A. "
                         "Both requests share this exact same context.", 64)
    cont = _encode(tok, CONT)
    for rtt in [0.0, 5.0, 20.0, 50.0]:
        run_scenario_pair(tok, first, third, rec,
                          f"M3_rtt{int(rtt)}", pa, [], pa, cont, 64,
                          block_tokens=16, sim_rtt=rtt)


# ----------------------------------------------------------------------
# M4: 生成一致性(复用路径连续 decode)
# ----------------------------------------------------------------------

@torch.no_grad()
def run_m4(tok, first, third, rec):
    """M4 生成一致性: 前缀复用(cloud KV 缓存) vs 全量 baseline 的 logits 对比。

    设计说明(为什么 M4 不做 greedy decode 序列对比):
      toy cloud 的 /v2/reuse 是**无状态**的: 每次请求独立从缓存合并 prefix KV 后
      只计算 cont 部分, 没有跨请求的 KV 累积。真实系统的 decode 需要 edge/cloud
      双侧都增量维护 KV; toy 平台无法承载, 因此 M4 只测两层:
        (1) prefill 一致性(判据): 复用前缀 KV 后, 对完整 prompt(pa+q) 的
            首个生成 token 的 logits, 与全量 baseline 同位置对比。
            max_abs ~ float32 漂移量级(1e-5), top1 一致 => 复用正确。
        (2) 全段 cont logits 对比(观测): 同一完整序列, 复用路径(只算 cont)
            与 baseline 全量计算的整段 logits 逐步 max_abs。
            用于量化「复用 prefix 后整个 cont 的计算漂移」。
    判定: PASS = prefill_top1_equal AND prefill_logits_max_abs < 1e-3。
    """
    print("\n" + "=" * 72)
    print("M4 生成一致性: 前缀复用 vs 全量 baseline 的 logits 对比")
    print("=" * 72)
    pa = _mk_prefix(tok, "This is a shared system prompt for scenario A. "
                         "Both requests share this exact same context.", 64)
    q = _encode(tok, " Now answer briefly:")
    prompt = pa + q
    m = len(pa) // BLOCK_TOKENS

    # ---- warmup: 建 cloud 缓存 + edge 双段 prefix KV ----
    h1_w, c1_w = _run_first(first, torch.tensor([pa], dtype=torch.long),
                            past=None, use_cache=True)
    chain_w = _hash_chain_of(h1_w)
    wk = cloud_warmup(h1_w, chain_w)
    assert wk.get("ok"), f"M4 warmup fail: {wk.get('detail')}"
    mid_w = torch.tensor(wk["mid_hidden"]).unsqueeze(0).float()
    _, c3_w = _run_third(third, mid_w, past=None, use_cache=True)
    ebf = segment_kv_by_blocks(c1_w, 0, CUT_FIRST, block_tokens=BLOCK_TOKENS)
    ebt = segment_kv_by_blocks(c3_w, CUT_SECOND, N_LAYERS, block_tokens=BLOCK_TOKENS)
    fp = _cat_blocks({bi: ebf[bi] for bi in range(m)}, 0, CUT_FIRST, config_first)
    tp = _cat_blocks({bi: ebt[bi] for bi in range(m)}, CUT_SECOND, N_LAYERS, config_third)
    chain_w_m = chain_w[:m]

    # ---- (1) prefill 首 token: 复用路径 vs baseline ----
    h1_r0, _ = _run_first(first, torch.tensor([q], dtype=torch.long),
                          past=fp, use_cache=True)
    resp0 = cloud_reuse(h1_r0, chain_w_m)
    assert resp0.get("ok") and not resp0.get("fallback"), f"M4 prefill reuse fail: {resp0.get('detail')}"
    mid_r0 = torch.tensor(resp0["cont_mid_hidden"]).unsqueeze(0).float()
    lg_r0, c3_r0 = _run_third(third, mid_r0, past=tp, use_cache=True)
    h1_b, _ = _run_first(first, torch.tensor([prompt], dtype=torch.long),
                         past=None, use_cache=True)
    payload = {"first_feature": h1_b[0].tolist(), "hash_chain": [], "block_tokens": BLOCK_TOKENS}
    rb = requests.post(f"{CLOUD_URL}/v2/full", json=payload, timeout=600)
    rb.raise_for_status()
    mid_b = torch.tensor(rb.json()["cont_mid_hidden"]).unsqueeze(0).float()
    lg_b, _ = _run_third(third, mid_b, past=None, use_cache=True)
    A0 = lg_r0[0, -1, :].float()
    B0 = lg_b[0, len(pa) + len(q) - 1, :].float()
    prefill_max_abs = float((A0 - B0).abs().max())
    prefill_top1 = bool(torch.argmax(A0) == torch.argmax(B0))
    print(f"  prefill 首 token: top1_eq={prefill_top1} logits_max_abs={prefill_max_abs:.3e}")

    # ---- (2) 全段 cont logits 对比(观测): 复用 vs baseline 整段 ----
    # 复用路径: 完整 prompt 的 cont 部分(位置 pa..)由 cloud 用缓存 prefix 算,
    #            并与对应位置 baseline logits 逐行对比。
    n_cont = len(q)
    r_min = float((mid_r0[0] - mid_b[0, len(pa):, :]).abs().max())
    lg_d = (lg_r0[0].float() - lg_b[0, len(pa):, :].float()).abs()
    seg_max_abs = float(lg_d.max())
    seg_top1 = bool(torch.all(torch.argmax(lg_r0[0], dim=-1) == torch.argmax(lg_b[0, len(pa):, :], dim=-1)))
    print(f"  cont 全段({n_cont} tok): mid_max_abs={r_min:.3e} logits_max_abs={seg_max_abs:.3e} top1_all={seg_top1}")

    ok = prefill_top1 and prefill_max_abs < 1e-3
    rec.round(
        scenario=f"M4_prefill_cont{n_cont}", matched_blocks=m,
        matched_tokens=m * BLOCK_TOKENS, n_cont=n_cont, total_tokens=len(prompt),
        saved_prefix_tokens=m * BLOCK_TOKENS,
        prefill_logits_max_abs=round(prefill_max_abs, 9),
        prefill_top1_equal=prefill_top1,
        cont_logits_max_abs=round(seg_max_abs, 9),
        cont_mid_max_abs=round(r_min, 9),
        cont_top1_all=seg_top1,
        logits_max_abs=round(prefill_max_abs, 9),
        top1_equal=ok,
        reuse_ttfb_ms=0.0, baseline_ttfb_ms=0.0,
        reuse_cloud_compute_ms=0.0, baseline_cloud_compute_ms=0.0,
        reuse_network_ms=0.0, reuse_transfer_bytes=0, baseline_transfer_bytes=0,
        block_tokens=BLOCK_TOKENS, sim_rtt_ms=SIM_RTT_MS,
    )
    return ok


# main
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default="m0",
                    help="comma separated: m0,m1,m2,m3,m4 (default m0)")
    ap.add_argument("--out", default="exp16", help="exp name for recorder")
    args = ap.parse_args()
    matrices = [x.strip() for x in args.matrix.split(",") if x.strip()]
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    first, third = _load_edge()
    _init_configs(first, third)
    rec = ExpRecorder(exp_name=args.out, out_dir=os.path.join(ROOT, "results"))
    rec.add_config(model=MODEL_DIR, weights=str(DTYPE),
                   cut_first=CUT_FIRST, cut_second=CUT_SECOND, n_layers=N_LAYERS,
                   block_tokens=BLOCK_TOKENS, cloud_url=CLOUD_URL,
                   matrices=args.matrix, sim_rtt_ms=SIM_RTT_MS)
    print("=" * 72)
    print("Exp16: U 型推理 KV 缓存复用实验矩阵")
    print("=" * 72)
    print(f"cloud={CLOUD_URL} block_tokens={BLOCK_TOKENS} sim_rtt={SIM_RTT_MS}ms")

    health = requests.get(f"{CLOUD_URL}/v2/health", timeout=10).json()
    print("cloud health:", health.get("ok"))

    if "m0" in matrices:
        run_m0(tok, first, third, rec)
    if "m1" in matrices:
        run_m1(tok, first, third, rec)
    if "m2" in matrices:
        run_m2(tok, first, third, rec)
    if "m3" in matrices:
        run_m3(tok, first, third, rec)
    if "m4" in matrices:
        run_m4(tok, first, third, rec)

    all_top1 = all(r.get("top1_equal") for r in rec.rounds) if rec.rounds else False
    n = len(rec.rounds)
    print("\n" + "=" * 72)
    print("判定")
    print("=" * 72)
    print(f"  轮数: {n}")
    print(f"  top1/序列一致: {'PASS' if all_top1 else 'FAIL'}")
    print(f"  Overall: {'PASS' if all_top1 else 'FAIL'}")
    saved_f = rec.save()
    print(f"\n[record] {saved_f['lines']}")
    print(f"[record] {saved_f['summary']}")


config_first = None
config_third = None


def _init_configs(first, third):
    global config_first, config_third
    config_first = getattr(first, "config", None)
    config_third = getattr(third, "config", None)


if __name__ == "__main__":
    main()
