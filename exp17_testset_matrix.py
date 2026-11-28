# -*- coding: utf-8 -*-
"""Exp17: U型推理 KV缓存复用 —— 基于标准测试集(wikitext-2)的实验矩阵。

设计(2026-10-29 重构, 取代"手写 prompt 原样平移"的 v1):
  板块一 E1 语料正确性: 每个场景在 wikitext-2-test 用固定 seed 抽 N=20 样本
      A 全共享   : reuse 前缀 == warmup 前缀        (整链精确命中)
      B 部分共享 : reuse 前缀 == warmup 前缀[:keep],
                   keep = int(p_len*rho) 故意不块对齐 (命中 m 块 + 复合链续算)
      C 前缀增长 : reuse 前缀 == warmup 前缀 + 追加   (复合链)
      F 零命中   : reuse 前缀与 warmup 前缀无交集     (probe=0 -> /v2/prefill
                   回退建缓存 -> 二跳 probe 命中)
  板块二 E2 ROI 曲线: 固定总长 T(--T, 默认128), 扫描共享比 rho, N=10/点,
      聚合输出每点中位数, 标出"复用 vs baseline TTFB 交叉点"(共享占比多高才划算)。
  板块三 E3 RTT 敏感性: T 固定、rho=0.5, 扫 SIM_RTT_MS in {0,5,20,50,100},
      N=10/点; 画 RTT 曲线必须用 total_network_ms(probe+reuse 两次往返)。
  板块四 E4 消融: cont 长度 {8,32,64}(共享前缀固定 64); block 粒度 {8,16,32}
      需以 BLOCK_TOKENS=8/16/32 环境变量分别起 cloud 跑(自包含 runner 每次重启 cloud)。

判据(强于 v1): top1_equal 全 True 且 logits_max_abs 的 p95 < 1e-4。
数据落盘: results/exp17_<runid>_rounds.jsonl / _summary.json
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import random

import torch
import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from transformers import AutoTokenizer  # noqa: E402
from src.split_models import FirstQwen2ForCausalLM, ThirdQwen2ForCausalLM  # noqa: E402
from u_kv_protocol import (
    boundary_hash_chain,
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
def _model_layout_from_config(model_dir: str):
    """从权重 config.json 自动读取层数/隐层维, 并据此计算默认切分点。
    返回 (n_layers, cut_first, cut_second)。显式环境变量优先; 否则用 config。
    切分策略: cut_first 固定为 8 (前学习层), cut_second 取 20(1.5B/7B 同 28 层时
    即 [8,20,28]); 对其它层数(如 3B=36 层)按比例缩放, 保证 Second 段占比不变。
    """
    import json as _json
    n_layers = int(os.getenv("N_LAYERS", "0") or 0)
    cut_first = int(os.getenv("FIRST_SPLIT_LAYER", "0") or 0)
    cut_second = int(os.getenv("SECOND_SPLIT_LAYER", "0") or 0)
    cfg_path = os.path.join(model_dir, "config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as f:
                cfg = _json.load(f)
            n_layers = n_layers or int(cfg.get("num_hidden_layers", 0) or 0)
            # 这里可以读取 config.hidden_size, 供未来缩放用
        except Exception:
            pass
    n_layers = n_layers or 28
    # 默认: 1.5B/7B 28 层 -> [8, 20, 28]; Second 段占比 = (20-8)/28
    if not cut_first:
        cut_first = 8 if n_layers == 28 else max(1, int(round(n_layers * 8 / 28)))
    if not cut_second:
        cut_second = 20 if n_layers == 28 else min(n_layers - 1, int(round(n_layers * 20 / 28)))
    cut_second = max(cut_first + 1, cut_second)
    return n_layers, cut_first, cut_second


N_LAYERS, CUT_FIRST, CUT_SECOND = _model_layout_from_config(MODEL_DIR)
BLOCK_TOKENS = int(os.getenv("BLOCK_TOKENS", "16"))
CLOUD_URL = os.getenv("CLOUD_URL", "http://127.0.0.1:8002")
SIM_RTT_MS = float(os.getenv("SIM_RTT_MS", "0"))

# ---------------- 测试集(可复现, 离线) ----------------
TEST_DATASET = os.getenv("TEST_DATASET", "wikitext-2-raw-v1")
SEED_BASE = int(os.getenv("EXP17_SEED", "42"))
N_SAMPLES = int(os.getenv("EXP17_SAMPLES", "20"))
MIN_PREFIX_TOKENS = int(os.getenv("EXP17_MIN_PREFIX", "64"))
MAX_PREFIX_TOKENS = int(os.getenv("EXP17_MAX_PREFIX", "128"))  # E1 前缀长度上界(系统提示场景可拉到 2048)
MIN_TAIL_TOKENS = 8
DEFAULT_T = 128              # E2/E3 固定总长
# 本地 datasets 缓存的 wikitext 目录(优先)
_CACHE_HINTS = [
    os.getenv("WIKITEXT_ARROW", ""),
    r"C:\\Users\\zsqgg\\.cache\\huggingface\\datasets\\Salesforce___wikitext\\wikitext-2-raw-v1\\0.0.0\\*\\wikitext-test.arrow",
    os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "datasets", "Salesforce___wikitext",
                 "wikitext-2-raw-v1", "0.0.0", "*", "wikitext-test.arrow"),
]


def _normalize(s: str) -> str:
    return " ".join(s.split())


def _load_local_text_file(path: str) -> "list[str]":
    """从 UTF-8 纯文本文件读语料, 每行一个样本(归一化, 过滤短行)。"""
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            t = _normalize(raw)
            if t and len(t.split()) >= 24:
                items.append(t)
    print(f"[exp17] testset loaded: {path} n={len(items)}", flush=True)
    return items


def _load_local_wikitext() -> "list[str]":
    """加载语料(返回归一化文本列表)。
    优先: CORPUS_FILE 指定的 UTF-8 纯文本文件(每行一个样本)。
    其次: 本地 datasets 缓存的 wikitext-test.arrow。
    退化: 找不到则用内置样例。
    """
    cf = os.getenv("CORPUS_FILE", "")
    if cf:
        return _load_local_text_file(cf)
    found = None
    for pat in _CACHE_HINTS:
        if not pat:
            continue
        hits = sorted(glob.glob(pat))
        if hits:
            found = hits[0]
            break
    if found:
        try:
            from datasets import Dataset
            ds = Dataset.from_file(found)
            items = []
            for i in range(ds.num_rows):
                t = str(ds[i]["text"])
                if t and len(t.split()) >= 24:
                    items.append(_normalize(t))
            print(f"[exp17] testset loaded: {found} n={len(items)}", flush=True)
            return items
        except Exception:
            pass
        try:
            import pyarrow.ipc as _ipc
            with open(found, "rb") as _f:
                _table = _ipc.open_stream(_f).read_all()
            items = []
            for _row in _table.to_pylist():
                t = str(_row.get("text", ""))
                if t and len(t.split()) >= 24:
                    items.append(_normalize(t))
            print(f"[exp17] testset loaded: {found} n={len(items)}", flush=True)
            return items
        except Exception as e:
            print(f"[exp17] local arrow load failed ({e!r})", flush=True)

    print("[exp17] testset not found, fallback to builtin samples", flush=True)
    return [
        ("The history of modern computing begins with mechanical calculating devices. "
         "Early engineers developed machines that could perform arithmetic automatically, "
         "paving the way for digital systems that would later transform society."),
        ("Renewable energy sources such as solar and wind power have become increasingly "
         "important in the global effort to reduce carbon emissions and secure long-term "
         "energy supply."),
        ("In machine learning, a model is trained by minimizing a loss function over a "
         "dataset, using optimization algorithms that iteratively adjust parameters."),
        ("The Roman Empire collapsed after centuries of political instability and economic "
         "decline, but its cultural influence persisted for generations."),
        ("Neural networks process sequences by transforming token embeddings through "
         "layers of attention and feed-forward computation."),
    ]


def _encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def _lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _build_pair(tok, text, p_len, n_cont, kind, rho=0.5, bt=BLOCK_TOKENS):
    """从一条语料确定性构造一轮对话对, 返回 (pfx_w, tail_w, pfx_r, tail_r, shared_len)。

    两请求同源一段文本; warmup = pfx_w + tail_w, reuse = pfx_r + tail_r。
    shared_len 为 token 级 LCP(即 expect_shared)。

    kind:
      A 全共享  : pfx_r == pfx_w (共享 p_len token)
      B 部分共享: pfx_r == pfx_w[:keep], keep=int(p_len*rho) 且强制 keep % bt != 0,
                  保证 start_r = (keep//bt)*bt < keep, 未匹配前缀段非空 -> 复合链分支。
      C 前缀增长: pfx_r == pfx_w + tail_w (共享 p_len + 追加 tail_w)
    """
    ids = _encode(tok, text)
    total = len(ids)
    # 需要 pfx_w(p_len) + tail_w(n_cont) + tail_r(n_cont), C 还要多一份 p_len? 不:
    # C 的 pfx_r = pfx_w + tail_w, 其 tail_r 从 p_len+n_cont 之后取, 仍需 2*n_cont 尾空间。
    need = p_len + 2 * n_cont
    if need > total:
        return None
    prefix = ids[:p_len]
    tail_w = ids[p_len:p_len + n_cont]
    tail_r = ids[p_len + n_cont:p_len + 2 * n_cont]
    if len(tail_r) < n_cont:
        return None

    if kind == "A":
        pfx_r = prefix[:]
        shared = p_len
    elif kind == "B":
        keep = int(p_len * rho)
        keep = max(bt, min(keep, p_len - 1))
        if keep % bt == 0:               # 故意不块对齐 -> 复合链
            keep -= 1
        if keep < bt or keep >= p_len:
            return None
        pfx_r = prefix[:keep]
        shared = keep
    elif kind == "C":
        # 前缀增长: reuse 前缀 = warmup 完整请求(pfx_w + tail_w = P + tail_w),
        # 因此共享长度 = p_len + n_cont。未对齐时会走到 hash_chain_from 复合链分支。
        pfx_r = prefix[:] + tail_w
        shared = p_len + n_cont
    else:
        raise ValueError(kind)
    return prefix, tail_w, pfx_r, tail_r, shared


# ---------------- 复用工具(沿用 exp16) ----------------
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
    h = hidden[0].detach().float()
    bt = block_tokens or BLOCK_TOKENS
    return boundary_hash_chain(h, block_tokens=bt)


def _sim(net_ms=None):
    if net_ms is None:
        net_ms = SIM_RTT_MS
    if net_ms > 0:
        time.sleep(net_ms / 1000.0)


def _req(path, payload, sim_rtt=None):
    req_bytes = json_request_bytes(payload)
    t0 = time.perf_counter()
    _sim(sim_rtt)
    r = requests.post(f"{CLOUD_URL}{path}", json=payload, timeout=600)
    r.raise_for_status()
    j = r.json()
    j["_req_bytes"] = req_bytes
    j["_resp_bytes"] = len(r.content)
    j["_rtt_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return j


def cloud_warmup(first_hidden, chain, block_tokens=None, sim_rtt=None):
    bt = block_tokens or BLOCK_TOKENS
    return _req("/v2/warmup",
                {"first_feature": first_hidden[0].tolist(),
                 "hash_chain": chain, "block_tokens": bt}, sim_rtt)


def cloud_reuse(cont_hidden, chain, block_tokens=None, sim_rtt=None):
    bt = block_tokens or BLOCK_TOKENS
    return _req("/v2/reuse",
                {"cont_feature": cont_hidden[0].tolist(),
                 "hash_chain": chain, "block_tokens": bt}, sim_rtt)


def cloud_probe(chain, block_tokens=None, sim_rtt=None):
    bt = block_tokens or BLOCK_TOKENS
    return _req("/v2/probe",
                {"hash_chain": chain, "block_tokens": bt}, sim_rtt)


def cloud_prefill(first_hidden, chain, block_tokens=None, sim_rtt=None):
    bt = block_tokens or BLOCK_TOKENS
    return _req("/v2/prefill",
                {"first_feature": first_hidden[0].tolist(),
                 "hash_chain": chain, "block_tokens": bt}, sim_rtt)


def _cat_blocks(blocks, layer_start, layer_end, config):
    if not blocks:
        return None
    return cat_block_caches(blocks, layer_start, layer_end, config=config)


def _baseline_full(first, third, full_r, block_tokens, sim_rtt):
    """全量基线: reuse 请求从头 prefill, 返回 (lg_b, mid_b, rtt_b, compute_ms, req_bytes+resp_bytes)。"""
    bt = block_tokens
    _tb = time.perf_counter()
    h1_b, _ = _run_first(first, torch.tensor([full_r], dtype=torch.long), past=None, use_cache=False)
    base_edge_first_ms = (time.perf_counter() - _tb) * 1000
    _tb = time.perf_counter()
    b_payload = {"first_feature": h1_b[0].tolist(), "hash_chain": [], "block_tokens": bt}
    req_b = json_request_bytes(b_payload)
    _sim(sim_rtt)
    rb = requests.post(f"{CLOUD_URL}/v2/full", json=b_payload, timeout=600)
    rb.raise_for_status()
    resp_b = len(rb.content)
    rtt_b = (time.perf_counter() - _tb) * 1000
    bj = rb.json()
    mid_b = torch.tensor(bj["cont_mid_hidden"]).unsqueeze(0).float()
    compute_ms = float(bj.get("compute_ms", 0))
    _tb = time.perf_counter()
    lg_b, _ = _run_third(third, mid_b, past=None, use_cache=False)
    base_edge_third_ms = (time.perf_counter() - _tb) * 1000
    return (lg_b, mid_b, rtt_b, compute_ms, req_b + resp_b,
            base_edge_first_ms, base_edge_third_ms)


# ---------------- 单轮实验 ----------------
def _record(rec, name, exp, kind, rho, T, n_cont_target, text_idx, text_preview,
            expect_shared, m, bt, full_r, start_r, not_shared_r,
            lg_r, lg_b, mid_q, mid_b,
            t_reuse, probe_ms, resp, rtt_b, base_compute_ms, req_bp_bytes,
            edge_first_ms, edge_third_ms, reuse_cloud_seg_ms,
            base_edge_first_ms, base_edge_third_ms, base_cloud_ms, sim_rtt,
            reuse_e2e_ms=None, speedup_e2e=None,
            miss=False, cold_cloud_ms=None):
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
    speedup = rtt_b / t_reuse if t_reuse > 0 else float("nan")
    # 端到端对齐口径(E2/E3 主指标): 两端都含 edge-first + cloud + edge-third, 同一起点可比。
    baseline_e2e_ms = base_edge_first_ms + rtt_b + base_edge_third_ms
    if reuse_e2e_ms is None:
        reuse_e2e_ms = edge_first_ms + t_reuse + edge_third_ms
    if speedup_e2e is None:
        speedup_e2e = baseline_e2e_ms / reuse_e2e_ms if reuse_e2e_ms > 0 else float("nan")
    print(f"  matched_blocks={m} matched_tokens={matched_tokens} top1_eq={top1_eq} "
          f"logits_max_abs={max_abs:.3e} mid_max_abs={mid_d:.3e} "
          f"speedup={speedup:.2f}x(协议) speedup_e2e={speedup_e2e:.2f}x",
          flush=True)
    rec.round(
        scenario=name, exp=exp, kind=kind, rho=rho, T=T,
        # T 由调用方显式传入(设计总长), 见各 run_eX 调用点
        expect_shared_tokens=expect_shared,
        matched_blocks=m, matched_tokens=matched_tokens,
        top1_equal=top1_eq, logits_max_abs=float(max_abs),
        mid_max_abs=float(mid_d),
        n_cont=n_cont_target,
        n_computed=len(not_shared_r),      # 实际续算行数(修正 v1: n_cont 只记 tail_r 的缺陷)
        total_tokens=len(full_r),
        prefix_tokens=len(full_r) - n_cont_target,
        saved_prefix_tokens=matched_tokens,
        saved_ratio=round(saved_ratio, 4), speedup=round(speedup, 3),
        speedup_e2e=round(speedup_e2e, 3),
        reuse_e2e_ms=round(reuse_e2e_ms, 3),
        baseline_e2e_ms=round(baseline_e2e_ms, 3),
        reuse_ttfb_ms=round(t_reuse, 3), baseline_ttfb_ms=round(rtt_b, 3),
        reuse_cloud_compute_ms=round(resp.get("compute_ms", 0), 3),
        baseline_cloud_compute_ms=round(base_compute_ms, 3),
        probe_ms=round(probe_ms, 3),
        reuse_network_ms=round(max(0.0, resp.get("_rtt_ms", 0) - resp.get("compute_ms", 0)), 3),
        total_network_ms=round(probe_ms + max(0.0, resp.get("_rtt_ms", 0) - resp.get("compute_ms", 0)), 3),
        reuse_transfer_bytes=resp.get("_req_bytes", 0) + resp.get("_resp_bytes", 0),
        baseline_transfer_bytes=req_bp_bytes,
        edge_first_ms=round(edge_first_ms, 3),
        edge_third_ms=round(edge_third_ms, 3),
        reuse_cloud_seg_ms=round(reuse_cloud_seg_ms, 3),
        base_edge_first_ms=round(base_edge_first_ms, 3),
        base_edge_third_ms=round(base_edge_third_ms, 3),
        base_cloud_seg_ms=round(base_cloud_ms, 3),
        block_tokens=bt, sim_rtt_ms=(sim_rtt if sim_rtt is not None else SIM_RTT_MS),
        miss=miss, cold_cloud_ms=cold_cloud_ms,
        text_idx=text_idx, text_preview=text_preview,
    )


def run_pair(tok, first, third, rec, name, exp, kind, rho, T_target, text_idx, text_preview,
             pfx_w, tail_w, pfx_r, tail_r, expect_shared,
             block_tokens=None, sim_rtt=None):
    """标准复用路径单轮: warmup 建缓存 -> reuse(prefix 命中 m 块 + 复合链续算) vs baseline。
    T_target: 该轮 reuse 请求的设计总长(用于记录, 不等同 len(full_r) 时以设计值为准)。
    """
    bt = block_tokens or BLOCK_TOKENS
    full_r = pfx_r + tail_r
    full_w = pfx_w + tail_w
    print(f"\n--- {name} ({exp} kind={kind} expect {expect_shared} tok, T_design={T_target}) ---",
          flush=True)

    ids_w = torch.tensor([full_w], dtype=torch.long)
    h1_w, c1_w = _run_first(first, ids_w, past=None, use_cache=True)
    chain_w = _hash_chain_of(h1_w, bt)
    wk = cloud_warmup(h1_w, chain_w, bt, sim_rtt=sim_rtt)
    if not wk.get("ok"):
        print(f"  warmup fail: {wk.get('detail')}", flush=True)
        return None
    mid_w = torch.tensor(wk["mid_hidden"]).unsqueeze(0).float()
    _, c3_w = _run_third(third, mid_w, past=None, use_cache=True)
    edge_blocks_first = segment_kv_by_blocks(c1_w, 0, CUT_FIRST, block_tokens=bt)
    edge_blocks_third = segment_kv_by_blocks(c3_w, CUT_SECOND, N_LAYERS, block_tokens=bt)

    m = expect_shared // bt
    start_r = m * bt
    not_shared_r = pfx_r[start_r:] + tail_r

    first_past = _cat_blocks({bi: edge_blocks_first[bi] for bi in range(m) if bi in edge_blocks_first},
                             0, CUT_FIRST, config_first)
    _t0 = time.perf_counter()
    h1_r, _ = _run_first(first, torch.tensor([not_shared_r], dtype=torch.long),
                         past=first_past, use_cache=True)
    edge_first_ms = (time.perf_counter() - _t0) * 1000

    chain_r = list(chain_w[:m])
    if len(pfx_r) > start_r:
        extra = pfx_r[start_r:]
        extra_hashes, _ = hash_chain_from(chain_w[m - 1] if m > 0 else None,
                                          h1_r[0][:len(extra), :].detach(),
                                          scheme="bfloat16", block_tokens=bt)
        chain_r += [hex_id(x) for x in extra_hashes]

    t0 = time.perf_counter()
    pr = cloud_probe(chain_r, bt, sim_rtt=sim_rtt)
    m_probe = pr.get("matched_blocks", -1)
    assert m_probe == m, f"probe {m_probe} != edge LCP {m}"
    probe_ms = (time.perf_counter() - t0) * 1000
    resp = cloud_reuse(h1_r, chain_r, bt, sim_rtt=sim_rtt)
    t_reuse = (time.perf_counter() - t0) * 1000
    reuse_cloud_seg_ms = max(0.0, t_reuse - probe_ms)
    if not resp.get("ok"):
        print(f"  reuse fail: {resp.get('detail')}", flush=True)
        return None
    m2 = resp.get("matched_blocks", 0)
    assert m2 == m, f"cloud LCP {m2} != edge LCP {m}"
    mid_q = torch.tensor(resp["cont_mid_hidden"]).unsqueeze(0).float()

    third_past = _cat_blocks({bi: edge_blocks_third[bi] for bi in range(m) if bi in edge_blocks_third},
                             CUT_SECOND, N_LAYERS, config_third)
    _t0 = time.perf_counter()
    lg_r, _ = _run_third(third, mid_q, past=third_past, use_cache=True)
    edge_third_ms = (time.perf_counter() - _t0) * 1000

    (lg_b, mid_b, rtt_b, base_compute_ms, req_bp_bytes,
     base_edge_first_ms, base_edge_third_ms) = _baseline_full(first, third, full_r, bt, sim_rtt)
    base_cloud_ms = max(0.0, rtt_b - base_compute_ms)

    reuse_e2e_ms = edge_first_ms + t_reuse + edge_third_ms
    baseline_e2e_ms = base_edge_first_ms + rtt_b + base_edge_third_ms
    speedup_e2e = baseline_e2e_ms / reuse_e2e_ms if reuse_e2e_ms > 0 else float("nan")
    _record(rec, name, exp, kind, rho, T_target, len(tail_r), text_idx, text_preview,
            expect_shared, m, bt, full_r, start_r, not_shared_r,
            lg_r, lg_b, mid_q, mid_b, t_reuse, probe_ms, resp, rtt_b, base_compute_ms,
            req_bp_bytes, edge_first_ms, edge_third_ms, reuse_cloud_seg_ms,
            base_edge_first_ms, base_edge_third_ms, base_cloud_ms, sim_rtt,
            reuse_e2e_ms=reuse_e2e_ms, speedup_e2e=speedup_e2e)
    return resp


def run_pair_miss(tok, first, third, rec, name, exp, text_idx, text_preview,
                  pfx_r, cont_e1, cont_e2, block_tokens=None, sim_rtt=None):
    """零命中回退 + 二跳(镜像 exp16 M0_E):
      hop1: probe 全新 prefix -> 0 -> /v2/prefill 全量建缓存
      hop2: 同一 reuse 前缀 + 新续写 -> probe 命中 m 块 -> reuse 续算 vs baseline
    """
    bt = block_tokens or BLOCK_TOKENS
    full_e1 = pfx_r + cont_e1
    full_e2 = pfx_r + cont_e2
    print(f"\n--- {name} ({exp} miss-fallback, prefix {len(pfx_r)} tok) ---", flush=True)

    h1_e, c1_e = _run_first(first, torch.tensor([full_e1], dtype=torch.long),
                            past=None, use_cache=True)
    chain_e = _hash_chain_of(h1_e, bt)
    t_cold0 = time.perf_counter()
    probe_e = cloud_probe(chain_e, bt, sim_rtt=sim_rtt)
    m0 = probe_e.get("matched_blocks", -1)
    assert m0 == 0, f"cold probe {m0} != 0 (prefix should be fresh)"
    pfe = cloud_prefill(h1_e, chain_e, bt, sim_rtt=sim_rtt)
    cold_cloud_ms = (time.perf_counter() - t_cold0) * 1000
    assert pfe.get("ok")
    mid_e1 = torch.tensor(pfe["cont_mid_hidden"]).unsqueeze(0).float()
    _, c3_e = _run_third(third, mid_e1, past=None, use_cache=True)
    ebf = segment_kv_by_blocks(c1_e, 0, CUT_FIRST, block_tokens=bt)
    ebt = segment_kv_by_blocks(c3_e, CUT_SECOND, N_LAYERS, block_tokens=bt)

    # hop2: 复用已缓存前缀
    m = len(pfx_r) // bt
    probe_e2 = cloud_probe(chain_e[:m], bt, sim_rtt=sim_rtt)
    m2_probe = probe_e2.get("matched_blocks", -1)
    assert m2_probe == m, f"2nd-hop probe {m2_probe} != {m}"
    start_e = m * bt
    not_shared_e = pfx_r[start_e:] + cont_e2
    fp_e = _cat_blocks({bi: ebf[bi] for bi in range(m)}, 0, CUT_FIRST, config_first)
    _t0 = time.perf_counter()
    h1_e2, _ = _run_first(first, torch.tensor([not_shared_e], dtype=torch.long),
                          past=fp_e, use_cache=True)
    edge_first_ms = (time.perf_counter() - _t0) * 1000
    chain_r = chain_e[:m]
    t0 = time.perf_counter()
    probe_ms_start = time.perf_counter()
    pr2 = cloud_probe(chain_r, bt, sim_rtt=sim_rtt)
    probe_ms = (time.perf_counter() - probe_ms_start) * 1000
    assert pr2.get("matched_blocks", -1) == m
    resp_e2 = cloud_reuse(h1_e2, chain_r, bt, sim_rtt=sim_rtt)
    t_reuse = (time.perf_counter() - t0) * 1000
    reuse_cloud_seg_ms = max(0.0, t_reuse - probe_ms)
    assert resp_e2.get("ok") and not resp_e2.get("fallback")
    assert resp_e2.get("matched_blocks", 0) == m
    mid_e2 = torch.tensor(resp_e2["cont_mid_hidden"]).unsqueeze(0).float()
    tp_e = _cat_blocks({bi: ebt[bi] for bi in range(m)}, CUT_SECOND, N_LAYERS, config_third)
    _t0 = time.perf_counter()
    lg_e2, _ = _run_third(third, mid_e2, past=tp_e, use_cache=True)
    edge_third_ms = (time.perf_counter() - _t0) * 1000

    (lg_eb, mid_eb, rtt_eb, base_compute_eb, req_eb_bytes,
     base_edge_first_ms, base_edge_third_ms) = _baseline_full(first, third, full_e2, bt, sim_rtt)
    base_cloud_ms = max(0.0, rtt_eb - base_compute_eb)

    _record(rec, name, exp, "F", None, len(full_e2), len(cont_e2), text_idx, text_preview,
            len(pfx_r), m, bt, full_e2, start_e, not_shared_e,
            lg_e2, lg_eb, mid_e2, mid_eb, t_reuse, probe_ms, resp_e2, rtt_eb, base_compute_eb,
            req_eb_bytes, edge_first_ms, edge_third_ms, reuse_cloud_seg_ms,
            base_edge_first_ms, base_edge_third_ms, base_cloud_ms, sim_rtt,
            reuse_e2e_ms=(edge_first_ms + t_reuse + edge_third_ms),
            miss=True, cold_cloud_ms=cold_cloud_ms)
    return resp_e2


config_first = None
config_third = None


def _init_configs(first, third):
    global config_first, config_third
    config_first = getattr(first, "config", None)
    config_third = getattr(third, "config", None)


# ---------------- 各子实验驱动 ----------------
def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return float("nan")
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def _sample_texts(rng, corpus, n_texts, n, avoid=()):
    """取第 n 条可用文本(按 rng 混排后的顺序), 与 avoid 索引集合不同。"""
    idx = n % n_texts
    guard = 0
    while idx in avoid and guard < n_texts * 4:
        idx = (idx + 1) % n_texts
        guard += 1
    return corpus[idx], idx


def run_e1(tok, first, third, rec, kinds, n_samples, rng, corpus, bt, sim_rtt=None):
    n_texts = len(corpus)
    for kind in kinds:
        if kind == "F":        # F 由下方 run_pair_miss 单独通路处理
            continue
        made = 0
        idx = 0
        while made < n_samples and idx < n_texts * 8:
            text, t_idx = _sample_texts(rng, corpus, n_texts, idx)
            idx += 1
            p_len = rng.randint(MIN_PREFIX_TOKENS, MAX_PREFIX_TOKENS)
            n_cont = 16
            sc = _build_pair(tok, text, p_len, n_cont, kind, rho=0.5, bt=bt)
            if sc is None:
                continue
            pfx_w, tail_w, pfx_r, tail_r, shared = sc
            if not (bt <= shared <= len(pfx_w) + len(tail_w)):
                continue
            name = f"E1_{kind}_S{made}"
            ok = run_pair(tok, first, third, rec, name, "E1", kind, 0.5,
                          len(pfx_r) + len(tail_r), t_idx, text[:40],
                          pfx_w, tail_w, pfx_r, tail_r, shared,
                          block_tokens=bt, sim_rtt=sim_rtt)
            if ok is not None:
                made += 1
                if made % 5 == 0:
                    print(f"  ... {made}/{n_samples} (kind={kind})", flush=True)
    # F: 零命中回退(与主循环中 kinds 内 F 协同, 仅在请求 F 时跑)
    if "F" not in kinds:
        return
    made = 0
    idx = 0
    while made < n_samples and idx < n_texts * 8:
        text1, t1 = _sample_texts(rng, corpus, n_texts, idx)
        text2, t2 = _sample_texts(rng, corpus, n_texts, idx + n_texts // 3, avoid={t1})
        idx += 1
        p_len = rng.randint(MIN_PREFIX_TOKENS, MAX_PREFIX_TOKENS)
        ids1 = _encode(tok, text1)
        ids2 = _encode(tok, text2)
        if len(ids1) < p_len + 32 or len(ids2) < p_len + 32:
            continue
        pfx_r = ids2[:p_len]
        if _lcp(ids1[:p_len], pfx_r) >= bt:
            continue   # 两文本前缀太接近, 重抽
        cont_e1 = ids2[p_len:p_len + 16]
        cont_e2 = ids2[p_len + 16:p_len + 32]
        name = f"E1_F_S{made}"
        ok = run_pair_miss(tok, first, third, rec, name, "E1", t2, text2[:40],
                           pfx_r, cont_e1, cont_e2, block_tokens=bt, sim_rtt=sim_rtt)
        if ok is not None:
            made += 1


def run_e2(tok, first, third, rec, rhos, T, n_samples, rng, corpus, bt, sim_rtt=None):
    """ROI 曲线: 固定总长 T, 两请求共享前缀 = 块对齐的 rho*T, 尾长 = T - 共享。"""
    n_texts = len(corpus)
    for rho in rhos:
        made = 0
        idx = 0
        p_len = int(round(rho * T / bt) * bt)
        p_len = max(bt, min(p_len, T - MIN_TAIL_TOKENS))
        n_cont = T - p_len
        while made < n_samples and idx < n_texts * 8:
            text, t_idx = _sample_texts(rng, corpus, n_texts, idx)
            idx += 1
            ids = _encode(tok, text)
            if len(ids) < p_len + 2 * n_cont:
                continue
            prefix = ids[:p_len]
            tail_w = ids[p_len:p_len + n_cont]
            tail_r = ids[p_len + n_cont:p_len + 2 * n_cont]
            if len(tail_r) < n_cont:
                continue
            name = f"E2_R{int(rho * 100)}_S{made}"
            ok = run_pair(tok, first, third, rec, name, "E2", "A", rho, T,
                          t_idx, text[:40],
                          prefix, tail_w, prefix, tail_r, p_len,
                          block_tokens=bt, sim_rtt=sim_rtt)
            if ok is not None:
                made += 1


def run_e3(tok, first, third, rec, rtts, T, rho, n_samples, rng, corpus, bt):
    """RTT 敏感性: T 固定、rho 固定, 扫 sim_rtt; N=10/点。"""
    n_texts = len(corpus)
    for rtt in rtts:
        made = 0
        idx = 0
        p_len = int(round(rho * T / bt) * bt)
        p_len = max(bt, min(p_len, T - MIN_TAIL_TOKENS))
        n_cont = T - p_len
        while made < n_samples and idx < n_texts * 8:
            text, t_idx = _sample_texts(rng, corpus, n_texts, idx)
            idx += 1
            ids = _encode(tok, text)
            if len(ids) < p_len + 2 * n_cont:
                continue
            prefix = ids[:p_len]
            tail_w = ids[p_len:p_len + n_cont]
            tail_r = ids[p_len + n_cont:p_len + 2 * n_cont]
            name = f"E3_RTT{rtt}_S{made}"
            ok = run_pair(tok, first, third, rec, name, "E3", "A", rho, T,
                          t_idx, text[:40],
                          prefix, tail_w, prefix, tail_r, p_len,
                          block_tokens=bt, sim_rtt=rtt)
            if ok is not None:
                made += 1


def run_e4(tok, first, third, rec, cont_lens, shared, n_samples, rng, corpus, bt, sim_rtt=None):
    """E4 消融: 共享前缀固定 shared token, 扫 cont 长度。"""
    n_texts = len(corpus)
    for n_cont in cont_lens:
        made = 0
        idx = 0
        p_len = (shared // bt) * bt
        while made < n_samples and idx < n_texts * 8:
            text, t_idx = _sample_texts(rng, corpus, n_texts, idx)
            idx += 1
            ids = _encode(tok, text)
            if len(ids) < p_len + 2 * n_cont:
                continue
            prefix = ids[:p_len]
            tail_w = ids[p_len:p_len + n_cont]
            tail_r = ids[p_len + n_cont:p_len + 2 * n_cont]
            name = f"E4_Bt{bt}_C{n_cont}_S{made}"
            ok = run_pair(tok, first, third, rec, name, "E4", "A", None,
                          p_len + n_cont, t_idx, text[:40],
                          prefix, tail_w, prefix, tail_r, p_len,
                          block_tokens=bt, sim_rtt=sim_rtt)
            if ok is not None:
                made += 1


def _print_group_medians(rec, group_key, metrics, exp=None):
    """按 group_key 分组打印 metric 中位数(ROI/RTT 曲线)。
    exp 过滤(默认 None=只取 exp 缺失的记录, 与 sum(miss) 统计行为一致,
    杜绝 all 模式跨实验混入: E1 的 rho=0.5/rho=None 会污染 E2, E1_F miss
    会污染 sim_rtt_ms=0.0 组)。"""
    def _keep(r):
        r_exp = r.get("exp")
        if exp is None:
            return r_exp is None
        return r_exp == exp
    groups = sorted({r.get(group_key) for r in rec.rounds
                     if _keep(r) and r.get(group_key) is not None})
    print(f"\n--- {group_key} 中位数聚合 (exp={exp}) ---")
    print(f"{group_key:<10} {'reuse_ttfb':>12} {'baseline_ttfb':>14} "
          f"{'speedup':>9} {'spd_e2e':>9} {'reuse_e2e':>12} {'saved_ratio':>12} "
          f"{'total_net_ms':>12} {'miss':>6}")
    for g in groups:
        rs = [r for r in rec.rounds if _keep(r) and r.get(group_key) == g]
        row = {m: _median([r.get(m, float('nan')) for r in rs]) for m in metrics}
        print(f"{g!s:<10} {row['reuse_ttfb_ms']:>12.1f} {row['baseline_ttfb_ms']:>14.1f} "
              f"{row['speedup']:>9.2f} {row['speedup_e2e']:>9.2f} {row['reuse_e2e_ms']:>12.1f} "
              f"{row['saved_ratio']:>12.4f} "
              f"{row['total_network_ms']:>12.1f} {sum(r.get('miss', False) for r in rs):>6}")


def _print_e4_medians(rec):
    """E4 消融: 按 block_tokens × n_cont 分组打印中位数。"""
    metrics = ["reuse_ttfb_ms", "baseline_ttfb_ms", "speedup",
               "speedup_e2e", "reuse_e2e_ms", "saved_ratio", "total_network_ms"]
    keys = sorted({(r.get("block_tokens"), r.get("n_cont"))
                   for r in rec.rounds if r.get("exp") == "E4"})
    print("\n--- E4 消融 (block_tokens × n_cont) 中位数聚合 ---")
    print(f"{'bt':>4} {'n_cont':>6} {'reuse_ttfb':>12} {'baseline_ttfb':>14} "
          f"{'speedup':>9} {'spd_e2e':>9} {'reuse_e2e':>12} {'saved_ratio':>12}")
    for bt, nc in keys:
        rs = [r for r in rec.rounds if r.get("exp") == "E4"
              and r.get("block_tokens") == bt and r.get("n_cont") == nc]
        row = {m: _median([r.get(m, float('nan')) for r in rs]) for m in metrics}
        print(f"{bt:>4} {nc:>6} {row['reuse_ttfb_ms']:>12.1f} {row['baseline_ttfb_ms']:>14.1f} "
              f"{row['speedup']:>9.2f} {row['speedup_e2e']:>9.2f} {row['reuse_e2e_ms']:>12.1f} "
              f"{row['saved_ratio']:>12.4f}")


def _overall_judge(rec):
    rounds = rec.rounds
    all_top1 = all(r.get("top1_equal") for r in rounds) if rounds else False
    if rounds:
        vals = sorted(r.get("logits_max_abs", 1.0) for r in rounds)
        p95 = vals[int(len(vals) * 0.95) - 1] if len(vals) > 1 else vals[0]
    else:
        p95 = float("inf")
    ok = all_top1 and p95 < 1e-4
    print("\n" + "=" * 72)
    print("判定 (判据: top1 全 True 且 logits_max_abs p95 < 1e-4)")
    print("=" * 72)
    print(f"  轮数: {len(rounds)}")
    print(f"  top1/序列一致: {'PASS' if all_top1 else 'FAIL'}")
    print(f"  logits_max_abs p95: {p95:.3e} (<1e-4: {'OK' if p95 < 1e-4 else 'FAIL'})")
    print(f"  Overall: {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="E1", choices=["E1", "E2", "E3", "E4", "smoke", "all"])
    ap.add_argument("--kinds", default="A,B,C,F", help="E1 场景(逗号分隔)")
    ap.add_argument("--samples", type=int, default=None, help="每组样本数(E1 默认20, 其余10)")
    ap.add_argument("--samples-e1", type=int, default=None, help="all 模式 E1 样本数(默认20)")
    ap.add_argument("--samples-other", type=int, default=None, help="all 模式 E2/E3/E4 每组样本数(默认10)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="exp17", help="exp name for recorder")
    ap.add_argument("--T", type=int, default=DEFAULT_T, help="E2/E3 固定总长")
    ap.add_argument("--rhos", default="0.1,0.25,0.5,0.75,0.9", help="E2 ROI 共享比扫描")
    ap.add_argument("--rho", type=float, default=0.5, help="E3/E4 共享比")
    ap.add_argument("--rtts", default="0,5,20,50,100", help="E3 RTT 扫描(ms)")
    ap.add_argument("--cont-lens", default="8,32,64", help="E4 cont 长度扫描")
    ap.add_argument("--shared", type=int, default=64, help="E4 共享前缀 token 数")
    ap.add_argument("--block-tokens", type=int, default=None, help="覆盖 BLOCK_TOKENS(需 cloud 以同粒度起)")
    ap.add_argument("--block-sizes", default="8,16,32", help="E4 block 粒度消融(逗号分隔)")
    ap.add_argument("--out-dir", default=os.getenv("EXP17_OUT_DIR"),
                    help="结果目录(默认 ROOT/results; 可用 EXP17_OUT_DIR 环境变量覆盖)")
    args = ap.parse_args()

    global SEED_BASE, BLOCK_TOKENS
    if args.seed is not None:
        SEED_BASE = args.seed
    if args.block_tokens is not None:
        BLOCK_TOKENS = args.block_tokens
    bt = BLOCK_TOKENS
    n_e1 = args.samples_e1 or args.samples or N_SAMPLES
    n_other = args.samples_other or args.samples or 10

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    first, third = _load_edge()
    _init_configs(first, third)
    rec = ExpRecorder(exp_name=args.out,
                      out_dir=args.out_dir or os.path.join(ROOT, "results"))
    rec.add_config(model=MODEL_DIR, weights=str(DTYPE), cut_first=CUT_FIRST,
                   cut_second=CUT_SECOND, n_layers=N_LAYERS, block_tokens=bt,
                   cloud_url=CLOUD_URL, exp=args.exp, kinds=args.kinds,
                   testset=os.getenv("CORPUS_NAME", TEST_DATASET), seed=SEED_BASE, samples=n_e1,
                   T=args.T, rhos=args.rhos, rho=args.rho, rtts=args.rtts,
                   cont_lens=args.cont_lens, shared=args.shared,
                   block_sizes=args.block_sizes,
                   sim_rtt_ms=SIM_RTT_MS)

    print("=" * 72)
    print(f"Exp17 ({args.exp}): 标准测试集(wikitext) KV 复用实验")
    print("=" * 72)
    print(f"cloud={CLOUD_URL} testset={TEST_DATASET} seed={SEED_BASE} bt={bt}")

    health = requests.get(f"{CLOUD_URL}/v2/health", timeout=10).json()
    print("cloud health:", health.get("ok"))

    corpus = _load_local_wikitext()
    rng = random.Random(SEED_BASE * 1000 + 7)
    rng.shuffle(corpus)
    n_texts = len(corpus)
    if n_texts == 0:
        print("no corpus available", flush=True)
        sys.exit(4)

    if args.exp == "E1":
        kinds = [x.strip() for x in args.kinds.split(",") if x.strip()]
        run_e1(tok, first, third, rec, kinds, n_e1, rng, corpus, bt)
    elif args.exp == "E2":
        rhos = [float(x) for x in args.rhos.split(",") if x.strip()]
        run_e2(tok, first, third, rec, rhos, args.T, n_other, rng, corpus, bt)
    elif args.exp == "E3":
        rtts = [float(x) for x in args.rtts.split(",") if x.strip()]
        run_e3(tok, first, third, rec, rtts, args.T, args.rho, n_other, rng, corpus, bt)
    elif args.exp == "E4":
        cont_lens = [int(x) for x in args.cont_lens.split(",") if x.strip()]
        run_e4(tok, first, third, rec, cont_lens, args.shared, n_other, rng, corpus, bt)
    elif args.exp == "all":
        # 全量一次性跑: E1(20) + E2(5ρ) + E3(5RTT) + E4(bt×cont 双消融), cloud 只起一次
        kinds = [x.strip() for x in args.kinds.split(",") if x.strip()]
        rhos = [float(x) for x in args.rhos.split(",") if x.strip()]
        rtts = [float(x) for x in args.rtts.split(",") if x.strip()]
        cont_lens = [int(x) for x in args.cont_lens.split(",") if x.strip()]
        block_sizes = [int(x) for x in args.block_sizes.split(",") if x.strip()]
        run_e1(tok, first, third, rec, kinds, n_e1, rng, corpus, bt)
        run_e2(tok, first, third, rec, rhos, args.T, n_other, rng, corpus, bt)
        run_e3(tok, first, third, rec, rtts, args.T, args.rho, n_other, rng, corpus, bt)
        for bsz in block_sizes:
            run_e4(tok, first, third, rec, cont_lens, args.shared, n_other, rng, corpus, bsz)
    elif args.exp == "smoke":
        # 快速冒烟: 覆盖全部路径, 样本数 2
        run_e1(tok, first, third, rec, ["A", "B", "C", "F"], 2, rng, corpus, bt)
        run_e2(tok, first, third, rec, [0.5], args.T, 2, rng, corpus, bt)
        run_e3(tok, first, third, rec, [50.0], args.T, 0.5, 2, rng, corpus, bt)
        run_e4(tok, first, third, rec, [32], 64, 2, rng, corpus, bt)

    if args.exp in ("E2", "E3"):
        key = "rho" if args.exp == "E2" else "sim_rtt_ms"
        _print_group_medians(rec, key,
                             ["reuse_ttfb_ms", "baseline_ttfb_ms", "speedup",
                              "speedup_e2e", "reuse_e2e_ms",
                              "saved_ratio", "total_network_ms"],
                             exp=args.exp)
    elif args.exp == "E4":
        _print_e4_medians(rec)
    elif args.exp == "all":
        _print_group_medians(rec, "rho",
                             ["reuse_ttfb_ms", "baseline_ttfb_ms", "speedup",
                              "speedup_e2e", "reuse_e2e_ms",
                              "saved_ratio", "total_network_ms"],
                             exp="E2")
        _print_group_medians(rec, "sim_rtt_ms",
                             ["reuse_ttfb_ms", "baseline_ttfb_ms", "speedup",
                              "speedup_e2e", "reuse_e2e_ms",
                              "saved_ratio", "total_network_ms"],
                             exp="E3")
        _print_e4_medians(rec)

    ok = _overall_judge(rec)
    saved_f = rec.save()
    print(f"\n[record] {saved_f['lines']}")
    print(f"[record] {saved_f['summary']}")
    sys.exit(0 if ok else 5)


if __name__ == "__main__":
    main()