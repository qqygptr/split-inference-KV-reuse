# -*- coding: utf-8 -*-
"""论文实验数据记录器(U 型推理 KV 复用)。

采集维度(按论文章节组织):
  A. 正确性(Correctness):  reuse vs baseline 的 logits 一致性
      - exact / max_abs / rmse / n_diff / top1 一致率
      - 另存每 token 的 logits 以及 top1 token id,支持后续离线分析
  B. 延迟(TTFB 分解):     首 token 应答延迟按时段拆解
      - edge_prefill / cloud_prefill / edge_third / sample / network 各段
      - warmup(冷启动)单独记
  C. 传输开销(Transfer):  端到端 bytes(JSON 序列化后),按方向记
      - edge->cloud first_hidden bytes,cloud->edge mid_hidden bytes
      - 复用 vs baseline 的传输量对比
  D. 缓存度量(Cache):     KV cache 条数、占用字节、命中率、前缀 token 节省
  E. 扩展实验:            多前缀 / 多轮续写 / 不同 cont 长度
数据落盘: JSON lines(每轮一行)+ 汇总 JSON,便于 pandas 分析。

用法:
    from exp_record import ExpRecorder
    rec = ExpRecorder(exp_name="exp14", out_dir="results")
    rec.add_config(...)            # 记录实验配置
    rec.record_round(round_name, metrics_dict)   # 每轮记录
    rec.save()                     # 落盘
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict


class ExpRecorder:
    def __init__(self, exp_name: str = "exp", out_dir: str = "results", run_id: str = None):
        self.exp_name = exp_name
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
        self.lock = threading.Lock()
        self.meta = {
            "exp_name": exp_name,
            "run_id": self.run_id,
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": {},
            "env": {},
        }
        self.rounds = []          # 每轮一条记录
        self.aggregates = defaultdict(list)  # 指标聚合(名称 -> 值列表)

    def add_config(self, **kwargs):
        with self.lock:
            self.meta["config"].update(kwargs)

    def add_env(self, **kwargs):
        with self.lock:
            self.meta["env"].update(kwargs)

    def round(self, **metrics) -> dict:
        """记录一轮实验数据,返回带公共字段的字典。"""
        rec = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S") + f".{int(time.perf_counter() * 1000) % 1000:03d}",
            "t_wall": round(time.perf_counter(), 6),
        }
        rec.update(metrics)
        with self.lock:
            self.rounds.append(rec)
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    self.aggregates[k].append(v)
        return rec

    def aggregate(self):
        """对数值型指标做 min/max/mean/std/count。"""
        agg = {}
        for k, vals in self.aggregates.items():
            n = len(vals)
            if n == 0:
                continue
            mean = sum(vals) / n
            var = sum((x - mean) ** 2 for x in vals) / n
            agg[k] = {
                "n": n,
                "mean": round(mean, 6),
                "min": round(min(vals), 6),
                "max": round(max(vals), 6),
                "std": round(var ** 0.5, 6),
            }
        return agg

    def save(self) -> dict:
        """落盘: rounds.jsonl(逐轮) + summary.json(汇总)。返回文件路径。"""
        lines_path = os.path.join(self.out_dir, f"{self.exp_name}_{self.run_id}_rounds.jsonl")
        summary_path = os.path.join(self.out_dir, f"{self.exp_name}_{self.run_id}_summary.json")
        with self.lock:
            with open(lines_path, "w", encoding="utf-8") as f:
                for r in self.rounds:
                    f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            summary = {
                "meta": self.meta,
                "aggregates": self.aggregate(),
                "n_rounds": len(self.rounds),
                "end_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "rounds": self.rounds,  # 全量逐轮(实验规模小, 不截断; 避免 summary 与 n_rounds 不一致)
            }
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
        return {"lines": lines_path, "summary": summary_path}


# ----------------------------------------------------------------------
# 传输量统计工具: 记录 JSON 请求/响应体大小(序列化后 bytes)
# ----------------------------------------------------------------------
def json_request_bytes(payload: dict) -> int:
    """返回 payload 序列化后的字节数(UTF-8)。"""
    return len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))


def tensor_bytes_for_payload(shape, dtype_size=4) -> int:
    """估算 tensor payload 的纯数据字节(不含 JSON 结构开销)。"""
    n = 1
    for s in shape:
        n *= int(s)
    return n * dtype_size
