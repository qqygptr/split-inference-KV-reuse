# -*- coding: utf-8 -*-
"""Exp17 全量结果绘图: 从 results/exp17_full_*_rounds.jsonl 直接读原始数据,
生成 E1 场景 / E2 ROI / E3 RTT / E4 消融 四张图 + 总图。
全部主口径 speedup_e2e (= baseline_e2e_ms / reuse_e2e_ms)。"""
import json, io, glob, os, statistics
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MED = statistics.median

def load_full(tag):
    fs = [f for f in glob.glob(os.path.join(OUT, f"exp17_full_{tag}*_summary.json"))]
    best = max(fs, key=lambda f: len(json.load(io.open(f, encoding="utf-8")).get("rounds", [])))
    return json.load(io.open(best, encoding="utf-8"))

def p95(xs):
    s = sorted(xs); return s[max(0, int(len(s)*0.95)-1)]

# 中文字体
for f in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]:
    try:
        matplotlib.rcParams["font.sans-serif"] = [f]
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False

# ---------- 数据 ----------
d1 = load_full("E1_")
g1 = defaultdict(list)
for r in d1["rounds"]: g1[r["kind"]].append(r)

d2 = load_full("E2_")
g2 = defaultdict(list)
for r in d2["rounds"]: g2[r["rho"]].append(r)

d3 = load_full("E3_")
g3 = defaultdict(list)
for r in d3["rounds"]: g3[r["sim_rtt_ms"]].append(r)

e4 = {}
for bt in ["8", "16", "32"]:
    d4 = load_full(f"E4_bt{bt}_")
    g4 = defaultdict(list)
    for r in d4["rounds"]: g4[r["n_cont"]].append(r)
    e4[bt] = g4

# ---------- 图 1: E1 场景 ----------
fig, ax = plt.subplots(figsize=(7, 4.5))
kinds = ["A", "B", "C", "F"]
labels = ["A full-share", "B partial", "C prefix-grow", "F miss\\nfallback"]
vals = [MED(x["speedup_e2e"] for x in g1[k]) for k in kinds]
prot = [MED(x["speedup"] for x in g1[k]) for k in kinds]
xs = range(len(kinds))
b1 = ax.bar([i-0.18 for i in xs], vals, width=0.36, label="speedup_e2e", color="#2c7fb8")
b2 = ax.bar([i+0.18 for i in xs], prot, width=0.36, label="protocol TTFB", color="#d95f0e", alpha=0.7)
for i, (v, p) in enumerate(zip(vals, prot)):
    ax.text(i-0.18, v+0.06, f"{v:.2f}x", ha="center", fontsize=9)
    ax.text(i+0.18, p+0.06, f"{p:.2f}x", ha="center", fontsize=9, color="#d95f0e")
ax.set_xticks(list(xs)); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Speedup (vs full baseline)"); ax.set_ylim(0, max(vals)*1.25)
ax.set_title("E1: correctness scenarios - e2e speedup (N=20/kind, seed=42)")
ax.legend(loc="upper left", fontsize=9); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp17_E1_speedup.png"), dpi=200); plt.close(fig)

# ---------- 图 2: E2 ROI ----------
fig, ax = plt.subplots(figsize=(7, 4.5))
rhos = sorted(g2)
y = [MED(x["speedup_e2e"] for x in g2[r]) for r in rhos]
yp = [MED(x["speedup"] for x in g2[r]) for r in rhos]
ax.plot(rhos, y, "-o", color="#2c7fb8", label="speedup_e2e")
ax.plot(rhos, yp, "--s", color="#d95f0e", label="protocol TTFB", alpha=0.8)
ax.axhline(1.0, color="k", lw=0.8, ls=":", label="break-even (1.0x)")
ax.axvline(0.0, color="0.4", lw=0.9, ls="--", alpha=0.6)
ax.annotate("$\\rho^* \\approx 0^+$", xy=(0.1, 1.0), xytext=(0.16, 1.42), fontsize=10, color="k", arrowprops=dict(arrowstyle="->", lw=1.0, color="0.3"))
ax.set_xlabel("Shared-prefix ratio $\\rho$ (T=128)"); ax.set_ylabel("Speedup")
ax.set_title("E2: ROI curve - speedup vs shared ratio (median, N=10/point, seed=42)")
ax.legend(loc="upper left", fontsize=9); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp17_E2_roi.png"), dpi=200); plt.close(fig)

# ---------- 图 3: E3 RTT 双轴 ----------
fig, ax = plt.subplots(figsize=(7, 4.5))
rtts = sorted(g3)
y = [MED(x["speedup_e2e"] for x in g3[r]) for r in rtts]
ynet = [MED(x.get("total_network_ms", float("nan")) for x in g3[r]) for r in rtts]
ax.plot(rtts, y, "-o", color="#2c7fb8", label="speedup_e2e")
ax.set_xlabel("Simulated RTT (ms)"); ax.set_ylabel("Speedup (e2e)", color="#2c7fb8")
ax.tick_params(axis="y", labelcolor="#2c7fb8")
ax2 = ax.twinx()
ax2.plot(rtts, ynet, "--s", color="#d95f0e", label="total_network_ms")
ax2.set_ylabel("Total network time (ms)", color="#d95f0e")
ax2.tick_params(axis="y", labelcolor="#d95f0e")
ax.set_title("E3: RTT sensitivity (T=128, $\\rho$=0.5, N=10/point, seed=42)")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1+h2, l1+l2, loc="upper right", fontsize=9); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp17_E3_rtt.png"), dpi=200); plt.close(fig)

# ---------- 图 4: E4 消融热力图 ----------
fig, ax = plt.subplots(figsize=(6.5, 4.5))
bts = ["8", "16", "32"]; conts = [8, 32, 64]
M = [[MED(x["speedup_e2e"] for x in e4[bt][c]) for c in conts] for bt in bts]
im = ax.imshow(M, cmap="YlGnBu", aspect="auto")
ax.set_xticks(range(len(conts))); ax.set_xticklabels([f"cont={c}" for c in conts])
ax.set_yticks(range(len(bts))); ax.set_yticklabels([f"bt={b}" for b in bts])
for i in range(len(bts)):
    for j in range(len(conts)):
        ax.text(j, i, f"{M[i][j]:.2f}x", ha="center", va="center", fontsize=10)
ax.set_title("E4: ablation - speedup_e2e by block granularity $\\times$ cont len")
fig.colorbar(im, ax=ax, shrink=0.8, label="speedup_e2e")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp17_E4_ablation.png"), dpi=200); plt.close(fig)

# ---------- 总图 2x2 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
ax = axes[0][0]
ax.bar([i-0.18 for i in xs], vals, width=0.36, color="#2c7fb8", label="speedup_e2e")
ax.bar([i+0.18 for i in xs], prot, width=0.36, color="#d95f0e", alpha=0.7, label="protocol")
ax.set_xticks(list(xs)); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Speedup"); ax.set_title("E1 scenarios (N=20)")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
ax = axes[0][1]
ax.plot(rhos, y, "-o", color="#2c7fb8", label="speedup_e2e")
ax.plot(rhos, yp, "--s", color="#d95f0e", label="protocol", alpha=0.8)
ax.axhline(1.0, color="k", lw=0.8, ls=":")
ax.set_xlabel("$\\rho$"); ax.set_ylabel("Speedup"); ax.set_title("E2 ROI (T=128)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax = axes[1][0]
ax.plot(rtts, y, "-o", color="#2c7fb8", label="speedup_e2e")
ax.set_xlabel("RTT (ms)"); ax.set_ylabel("Speedup (e2e)", color="#2c7fb8")
ax.tick_params(axis="y", labelcolor="#2c7fb8")
ax2 = ax.twinx(); ax2.plot(rtts, ynet, "--s", color="#d95f0e", label="total_net")
ax2.set_ylabel("Network (ms)", color="#d95f0e"); ax2.tick_params(axis="y", labelcolor="#d95f0e")
ax.set_title("E3 RTT sensitivity"); ax.grid(alpha=0.3)
ax = axes[1][1]
im = ax.imshow(M, cmap="YlGnBu", aspect="auto")
ax.set_xticks(range(len(conts))); ax.set_xticklabels([f"C{c}" for c in conts])
ax.set_yticks(range(len(bts))); ax.set_yticklabels([f"bt{b}" for b in bts])
for i in range(len(bts)):
    for j in range(len(conts)):
        ax.text(j, i, f"{M[i][j]:.2f}", ha="center", va="center", fontsize=9)
ax.set_title("E4 ablation (speedup_e2e)")
fig.colorbar(im, ax=ax, shrink=0.8)
fig.suptitle("Exp17 full results (wikitext-2, seed=42, Qwen2.5-1.5B float32)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(OUT, "exp17_overview.png"), dpi=200); plt.close(fig)

print("saved:")
for f in ["exp17_E1_speedup.png", "exp17_E2_roi.png", "exp17_E3_rtt.png",
          "exp17_E4_ablation.png", "exp17_overview.png"]:
    p = os.path.join(OUT, f)
    print(" ", p, os.path.getsize(p), "bytes")