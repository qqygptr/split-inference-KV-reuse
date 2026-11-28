# -*- coding: utf-8 -*-
"""Exp18 正式数据绘图: 命中率/speedup vs 轮次(多轮累积收益)。"""
import io, json, glob, os, statistics, itertools
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
def _pick_rounds():
    import sys
    if len(sys.argv) > 1:
        return sys.argv[1]  # 显式传 rounds.jsonl 路径
    fs = sorted(glob.glob(os.path.join(OUT, "exp18_*_rounds.jsonl")),
                key=os.path.getmtime)
    if not fs:
        raise SystemExit("no exp18_*_rounds.jsonl found in " + OUT)
    return fs[-1]  # 最新一次运行
P = _pick_rounds()
print("using:", P)
rows = [json.loads(l) for l in io.open(P, encoding="utf-8") if l.strip()]

MED = statistics.median
# 按 session(text_idx) 分组
sess = {}
for r in rows:
    sess.setdefault(r["text_idx"], []).append(r)

# 轮次 = scenario E18_turnN
def turn_no(r):
    return int(r["scenario"].split("turn")[1])

# 每轮聚合(所有 session 同一轮次的中位数)
by_turn = {}
for sid, rs in sess.items():
    for r in rs:
        t = turn_no(r)
        by_turn.setdefault(t, []).append(r)

turns = sorted(by_turn)
med_match  = [MED(r["matched_blocks"] for r in by_turn[t]) for t in turns]
med_tok    = [MED(r["matched_tokens"] for r in by_turn[t]) for t in turns]
med_spd    = [MED(r["speedup_e2e"] for r in by_turn[t]) for t in turns]
med_proto  = [MED(r["speedup"] for r in by_turn[t]) for t in turns]
med_ratio  = [MED(r["saved_ratio"] for r in by_turn[t]) for t in turns]

for f in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
    try:
        matplotlib.rcParams["font.sans-serif"] = [f]
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False

# 图1: 命中(共享)块数 + saved_ratio vs 轮次
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(turns, med_match, "-o", color="#2c7fb8", label="shared blocks (edge index hit)")
ax.set_xlabel("Turn"); ax.set_ylabel("Shared blocks (bt=16)", color="#2c7fb8")
ax.tick_params(axis="y", labelcolor="#2c7fb8")
ax2 = ax.twinx()
ax2.plot(turns, med_ratio, "--s", color="#d95f0e", label="saved ratio")
ax2.set_ylabel("Saved ratio", color="#d95f0e"); ax2.tick_params(axis="y", labelcolor="#d95f0e")
ax.set_title("Exp18: edge token-prefix index, shared blocks per turn (N=10 sessions, median)")
h1,l1 = ax.get_legend_handles_labels(); h2,l2 = ax2.get_legend_handles_labels()
ax.legend(h1+h2, l1+l2, loc="upper left", fontsize=9); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp18_hit_vs_turn.png"), dpi=200); plt.close(fig)

# 图2: speedup e2e + protocol vs 轮次
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(turns, med_spd, "-o", color="#2c7fb8", label="speedup_e2e")
ax.plot(turns, med_proto, "--s", color="#d95f0e", label="protocol TTFB")
ax.axhline(1.0, color="k", lw=0.8, ls=":")
ax.set_xlabel("Turn"); ax.set_ylabel("Speedup")
ax.set_title("Exp18: end-to-end speedup grows with shared history (median)")
ax.legend(loc="upper left", fontsize=9); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp18_speedup_vs_turn.png"), dpi=200); plt.close(fig)

print("saved:")
for f in ["exp18_hit_vs_turn.png", "exp18_speedup_vs_turn.png"]:
    p = os.path.join(OUT, f); print(" ", p, os.path.getsize(p), "bytes")

# 打印聚合表
print("\nturn | shared_blocks | saved_ratio | spd_e2e | proto")
for t, mb, sr, sp, pp in zip(turns, med_match, med_ratio, med_spd, med_proto):
    print(f"  {t}  | {mb:>4} | {sr:.3f} | {sp:.2f}x | {pp:.2f}x")
