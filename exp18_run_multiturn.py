# -*- coding: utf-8 -*-
"""Exp18 多轮 runner: edge 端 token 前缀 hash 索引 + 现有 cloud hidden 复用。

场景: 同一会话连续多轮, 每轮请求前缀 = 前几轮已缓存 token(前缀增长/共享),
edge 用 token 前缀 hash 索引跳过共享块的 First/Third 前向, cloud 用 hidden 链
命中已缓存 Second KV, 只续算增量。用于验证:
  - edge 索引正确性(m_edge == oracle)
  - 端侧命中率随轮数上升
  - 端到端 speedup_e2e vs 全量 baseline

依赖: exp17_testset_matrix 只被 import 其纯函数(不触发 main), 复用通路显式传参。
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

import torch
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from exp17_testset_matrix import (  # noqa: E402
    MODEL_DIR, CUT_FIRST, CUT_SECOND, N_LAYERS, BLOCK_TOKENS, SIM_RTT_MS,
    CLOUD_URL,
    _load_edge, _init_configs, _run_first, _run_third, _build_pair,
    _hash_chain_of, hash_chain_from, hex_id, segment_kv_by_blocks,
    cloud_warmup, cloud_probe, cloud_reuse,
    cloud_prefill, _cat_blocks, _baseline_full, _record,
    _sample_texts, _load_local_wikitext, MIN_PREFIX_TOKENS, MAX_PREFIX_TOKENS,
    config_first, config_third, ExpRecorder,
)
from exp18_edge_index import EdgeKVIndex, token_prefix_chain  # noqa: E402

DEFAULT_TURNS = 4
DEFAULT_SAMPLES = 10


def run_multiturn_session(tok, first, third, rec, index, rng, corpus,
                          n_turns, bt, sim_rtt=None, seed=42):
    """一条会话: 连续 n_turns 轮, 前缀逐轮增长(多轮历史累加), 全程同一 EdgeKVIndex。

    每轮构造(与 exp17 _build_pair 的 A 场景等价的"多轮版"):
      - 第 t 轮: 前缀 prefix_t = 前 t-1 轮 warmup 的完整请求(历史);
        warmup 请求 = prefix_t + tail_w_t; reuse 请求 = prefix_t + tail_r_t。
        expect_shared = len(prefix_t)(全共享前缀)。
      - 跑完后 prefix_{t+1} = prefix_t + tail_w_t(把本轮 warmup 并入历史)。
    这样 edge 索引逐轮积累: 轮次越靠后, 端侧命中共享块越多, 只续算新 tail。
    """
    rng2 = random.Random(seed + 7)
    n_t = len(corpus)
    made = 0
    base_text, base_idx = _sample_texts(rng2, corpus, n_t, 0)
    ids_base = tok.encode(base_text, add_special_tokens=False)
    # 需要前缀 p0 + n_turns*16 + 16 的长度余量
    need = MAX_PREFIX_TOKENS + n_turns * 16 + 16
    if len(ids_base) < need:
        # 换更长的文本(最多试 n_t 条)
        for k in range(1, min(n_t, 60)):
            t2, _ = _sample_texts(rng2, corpus, n_t, k)
            ids2 = tok.encode(t2, add_special_tokens=False)
            if len(ids2) >= need:
                ids_base = ids2
                base_text = t2
                break
    if len(ids_base) < need:
        print("  corpus too short for multiturn", flush=True)
        return 0

    p0 = rng2.randint(MIN_PREFIX_TOKENS, min(MAX_PREFIX_TOKENS, len(ids_base) - n_turns * 16 - 16))
    prefix = ids_base[:p0]

    for turn in range(n_turns):
        n_cont = 16
        base = p0 + turn * 16
        tail_w = ids_base[base:base + n_cont]
        tail_r = ids_base[base + n_cont:base + 2 * n_cont]
        if len(tail_w) < n_cont or len(tail_r) < n_cont:
            break
        full_w = prefix + tail_w
        full_r = prefix + tail_r
        expect_shared = len(prefix)

        name = f"E18_turn{turn}"
        ok = _run_turn(tok, first, third, rec, index, name, "E18", "A", 0.5,
                       len(full_r), base_idx, base_text[:40],
                       prefix, tail_w, prefix, tail_r, expect_shared,
                       bt, sim_rtt)
        if ok is None:
            print(f"  turn {turn} failed", flush=True)
            break
        # 多轮历史累加: 本轮 warmup 并入前缀
        prefix = prefix + tail_w
        made += 1
    return made


def _run_turn(tok, first, third, rec, index, name, exp, kind, rho, T_target,
              text_idx, text_preview, pfx_w, tail_w, pfx_r, tail_r, expect_shared,
              bt, sim_rtt):
    """单轮: warmup 全量 -> 入索引; reuse 查索引 -> 端侧复用 + cloud 复用。"""
    full_r = pfx_r + tail_r
    full_w = pfx_w + tail_w

    # ---- warmup: First 全量 -> hidden+KV, 上行 cloud 建 hidden 链缓存, 端侧入索引 ----
    # 注: 当前实现每轮 warmup 全量重算历史前缀, 上行 cloud 的 hidden 链(chain_w)是
    # 当轮自证; 首轮建缓存、后续轮零 warmup 直接复用已存 hidden 的增量路径未实现(exp19)。
    ids_w = torch.tensor([full_w], dtype=torch.long)
    h1_w, c1_w = _run_first(first, ids_w, past=None, use_cache=True)
    chain_w = _hash_chain_of(h1_w, bt)
    wk = cloud_warmup(h1_w, chain_w, bt, sim_rtt=sim_rtt)
    if not wk.get("ok"):
        print(f"  warmup fail: {wk.get('detail')}", flush=True)
        return None
    mid_w = torch.tensor(wk["mid_hidden"]).unsqueeze(0).float()
    _, c3_w = _run_third(third, mid_w, past=None, use_cache=True)
    ebf = segment_kv_by_blocks(c1_w, 0, CUT_FIRST, block_tokens=bt)
    ebt = segment_kv_by_blocks(c3_w, CUT_SECOND, N_LAYERS, block_tokens=bt)
    index.store(torch.tensor(full_w, dtype=torch.long), ebf, ebt, bt)

    # ---- reuse: token 前缀 hash 查索引(计算前!) ----
    m_edge, prefix_len, _, first_blocks, third_blocks = index.lookup(
        torch.tensor(pfx_r, dtype=torch.long), bt)
    assert m_edge == expect_shared // bt, f"edge index {m_edge} != expect {(expect_shared // bt)}"
    m = m_edge
    start_r = m * bt
    not_shared_r = pfx_r[start_r:] + tail_r

    # 端侧只续算未共享部分
    first_past = _cat_blocks(first_blocks, 0, CUT_FIRST, config_first)
    _t0 = time.perf_counter()
    h1_r, _ = _run_first(first, torch.tensor([not_shared_r], dtype=torch.long),
                         past=first_past, use_cache=True)
    edge_first_ms = (time.perf_counter() - _t0) * 1000

    # 上行 hidden 链: 复用 warmup 已算好的(同一 token 前缀 -> 同一份 hidden bytes)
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
        return None
    m2 = resp.get("matched_blocks", 0)
    assert m2 == m, f"cloud LCP {m2} != edge LCP {m}"
    mid_q = torch.tensor(resp["cont_mid_hidden"]).unsqueeze(0).float()

    third_past = _cat_blocks(third_blocks, CUT_SECOND, N_LAYERS, config_third)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=DEFAULT_TURNS)
    ap.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="exp18_multiturn")
    ap.add_argument("--out-dir", default=os.getenv("EXP17_OUT_DIR"),
                    help="结果目录(默认 ROOT/results; 可用 EXP17_OUT_DIR 覆盖)")
    ap.add_argument("--block-tokens", type=int, default=None)
    args = ap.parse_args()

    global BLOCK_TOKENS
    if args.block_tokens is not None:
        BLOCK_TOKENS = args.block_tokens
    bt = BLOCK_TOKENS

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    first, third = _load_edge()
    _init_configs(first, third)
    rec = ExpRecorder(exp_name=args.out,
                      out_dir=args.out_dir or os.path.join(ROOT, "results"))
    rec.add_config(model=MODEL_DIR, weights="float32", cut_first=CUT_FIRST,
                   cut_second=CUT_SECOND, n_layers=N_LAYERS, block_tokens=bt,
                   exp="E18", kinds="multi-turn",
                   testset=os.getenv("CORPUS_NAME", "wikitext-2-raw-v1"),
                   seed=args.seed, turns=args.turns, samples=args.samples,
                   sim_rtt_ms=SIM_RTT_MS)

    print("=" * 72)
    print(f"Exp18 multi-turn: edge token-prefix index + cloud hidden reuse (bt={bt})")
    print("=" * 72)
    corpus = _load_local_wikitext()
    rng = random.Random(args.seed * 1000 + 7)
    rng.shuffle(corpus)
    n_t = len(corpus)
    if n_t == 0:
        print("no corpus", flush=True)
        sys.exit(4)
    # health
    import requests
    try:
        health = requests.get(f"{CLOUD_URL}/v2/health", timeout=10).json()
    except Exception as e:
        print(f"cloud health request failed at {CLOUD_URL}: {e!r}", flush=True)
        sys.exit(3)
    print("cloud health:", health.get("ok"))

    total_turns = 0
    for s in range(args.samples):
        index = EdgeKVIndex(bt)
        made = run_multiturn_session(tok, first, third, rec, index, rng, corpus,
                                     args.turns, bt, sim_rtt=None, seed=args.seed + s)
        total_turns += made
        print(f"  session {s}: turns={made}", flush=True)

    # 判定: top1 全 True + p95
    rounds = rec.rounds
    all_top1 = all(r.get("top1_equal") for r in rounds) if rounds else False
    if rounds:
        vals = sorted(r.get("logits_max_abs", 1.0) for r in rounds)
        p95 = vals[max(0, int(len(vals) * 0.95) - 1)]
    else:
        p95 = float("inf")
    print("\n" + "=" * 72)
    print(f"判定: top1={all_top1} p95={p95:.3e} (<1e-4: {p95 < 1e-4})")
    print(f"  turns_total={total_turns}")
    print("=" * 72)
    saved = rec.save()
    print("[record]", saved["lines"])
    sys.exit(0 if (all_top1 and p95 < 1e-4) else 5)


if __name__ == "__main__":
    main()
