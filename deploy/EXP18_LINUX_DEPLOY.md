# Exp18 Linux 双机（edge / cloud）部署清单

> 适用：`text_generation_single_machine_toy` 里的 exp18 分离双端测试。
> 结论先行：**代码不用改架构，exp18 已经是 client–server 拓扑**；双机 = 两台机器各放一份
> "对称目录"，cloud 起 FastAPI，edge 跑 `exp18_run_multiturn.py` 并让 `CLOUD_URL` 指向 cloud。
> 镜像**不是必须的**，但比手工装环境省事；本文件给出"打镜像"和"手工装"两条路。

---

## 0. 现状核对（已实测，2026-11-02）

| 项目 | 实测值 | 出处 |
|---|---|---|
| 进程拓扑 | edge 客户端（`exp18_run_multiturn.py`）+ cloud 服务（`fastapi_u_cloud_v2.py`，HTTP 8002） | 代码 |
| 两端是否都要模型权重 | **是**，各需一份完整 Qwen2.5-1.5B-Instruct | `_load_edge()` 加载 First/Third，cloud 加载 Second |
| 权重体积 | `model.safetensors` 3,087,467,144 B（2.88 GiB） | 本机 |
| 峰值内存（双机单机模拟）| cloud 8.99 GB，edge（driver）5.90 GB | 本机 1×2 轮冒烟 |
| 80 轮全量耗时（CPU，i7-13700H，20 线程）| 约 7 分 56 秒（10:15:02 → 10:22:58） | `exp18_full_20261102_101502_summary.json` |
| 传输量 | baseline 约 62 KB/token，reuse 约 62 KB/**新算** token（JSON 十六进制，见 §7） | 80 轮 jsonl 中位数 |
| 数据集 | wikitext-2 **test** arrow，1,306,200 B，1,814 条 ≥24 词文本 | 本机 HF 缓存 |
| 判定口径 | `top1_equal` 全 True 且 `logits_max_abs` p95 < 1e-4 | `exp18_run_multiturn.py` |

**最容易被忽略的两条硬约束：**

1. **两端目录必须对称**：`u_kv_protocol.py` 会向上找 `<根>/Qwen2.5-1.5B/ucache/hashing.py`，
   所以 toy 目录与 `Qwen2.5-1.5B/` 必须同级，且两台机器完全相同。
2. **没有 wikitext arrow 就无法跑 exp18**：内置回退语料最长只有 33 token，而 exp18 单轮需要
   `MAX_PREFIX_TOKENS(128) + turns*16 + 16` token（4 轮 = 208），会直接打印
   `corpus too short for multiturn` 并做出 0 轮。必须把 arrow 文件带过去。

---

## 1. 需要搜集的信息（按"不问就会卡住"排序）

### A. 两台机器的账号与硬件

| 信息 | 为什么需要 | 参考下限 |
|---|---|---|
| A/B 的 IP、SSH 用户名、端口、密钥/口令 | 部署与联调入口 | — |
| 两机是否**互通**、是否同机房 | 决定真实 RTT 与端口策略 | 同机房优先；跨公网需测 RTT |
| CPU 型号 / 核数 | 决定单轮耗时（本机 20 逻辑核） | ≥8 物理核 |
| 内存 | 实测 cloud 8.99 GB、edge 5.90 GB 峰值 | **每台 ≥16 GB**（含 OS 余量；8 GB 会 OOM） |
| 磁盘 | 权重 2.88 GiB + 环境（torch CPU wheel 约 200 MB，装完约 1 GB） | **每台 ≥15 GB 空闲** |
| 是否有 GPU、CUDA 版本 | 当前代码写死 float32、**无 `.to("cuda")`**，纯 CPU | 不适用；有 GPU 也不会被用上 |
| glibc / 发行版版本 | 决定 torch wheel 标签（`manylinux_2_28` 需 glibc≥2.28） | Ubuntu 20.04+/Debian 11+/RHEL 9 |
| 时区 / NTP | 日志与 `ts` 对时，跨机对比 | 统一 UTC+8 或 UTC |

### B. 网络与端口

| 信息 | 说明 |
|---|---|
| cloud→edge 是否需要连（反向）| **不需要**。只需 edge→cloud 单向 8002 |
| 防火墙/安全组 | 放行 edge→cloud 的 TCP 8002；若用 Docker，还要放行宿主机端口映射 |
| 是否允许出网 | 手工安装需要 PyPI；镜像方案只需把镜像/文件搬过去 |
| 实测 RTT | `ping` + `curl -w` 双重确认；论文里 RTT 曲线要用真实值，不要用 `SIM_RTT_MS` 假冒 |

### C. 软件环境

| 信息 | 说明 |
|---|---|
| Python 版本 | 本机验证组合：3.10.19 + torch 2.10.0+cpu + transformers 5.1.0 |
| 能否 `pip install` / 是否有内网源 | 影响装 torch 的方式 |
| conda / venv / 系统 Python | 任选，但两台必须一致 |
| 是否已装 Docker / 有无镜像仓库 | 决定用 §6 还是 §5 |

### D. 数据与模型

| 信息 | 说明 |
|---|---|
| 是否有 Qwen2.5-1.5B-Instruct 权重 | 没有就下载（约 2.88 GiB） |
| 权重是否与训练/前序实验同一版本 | 两端**必须同一份**，否则 hidden 哈希对不上，全部 miss |
| wikitext-2 test arrow | 必须；见 §0 第 2 条 |
| 结果目录可写路径 | `EXP17_OUT_DIR` / `EXP18_SCRATCH` |

### E. 实验口径（写论文前必须定）

| 信息 | 说明 |
|---|---|
| samples / turns / seed | 复现正式结果用 `10 × 8 × 42` |
| block_tokens | 默认 16；换粒度必须两端一致并重启 cloud |
| 是否要真实 RTT 曲线 | 若要，跑 exp17 E3，且用 `total_network_ms` |
| 是否要与单机数值对比 | 跨机不可直接比；必须标注机器/网络 |

---

## 2. 最小文件清单（两台机器完全一致）

```
exp18_linux/                          # 任意目录名，但两台保持一致
├── Qwen2.5-1.5B/
│   └── ucache/                       # __init__.py hashing.py store.py hidden_extract.py
├── src/
│   ├── split_models.py
│   └── log_utils.py
├── u_kv_protocol.py
├── exp17_testset_matrix.py           # exp18 复用其工具函数，必须带
├── exp_record.py
├── exp18_edge_index.py
├── exp18_run_multiturn.py            # edge 入口
├── fastapi_u_cloud_v2.py             # cloud 入口
├── plot_exp18.py                     # 出图（可只放 edge）
└── data/
    └── wikitext-test.arrow           # 约 1.25 MB
```

两端都要 `exp17_testset_matrix.py` 与 `u_kv_protocol.py`：
前者被 `exp18_run_multiturn.py` import（复用 `_load_edge` / `_record` / HTTP 封装），
后者被 cloud 与 edge 同时 import。

不要整包拷贝：`results/`、`_exp17_out/`、`__pycache__/`、`.idea/` 都是噪音（约 10 MB）。

### 校验用哈希（本机当前版本，SHA256 前 16 位）

```
exp18_run_multiturn.py      3059A8AAC859E90D
exp18_edge_index.py         FEDD4C5F798DCACB
exp17_testset_matrix.py     4A708FBB2DC3A443
exp_record.py               6719B1DECE410B5F
u_kv_protocol.py            690C72EA0C800760
fastapi_u_cloud_v2.py       4D92D4652D89EA21
plot_exp18.py               12B94608C1E7417D
src/split_models.py         1980DFC37F12CE4D
src/log_utils.py            E16171AA8020D842
ucache/__init__.py          8427BF581B90C2AE
ucache/hashing.py           9F328939CE235399
ucache/store.py             4D30818CC0533F91
ucache/hidden_extract.py    18461C1A56931AE1
wikitext-test.arrow         2B8A3EFAC7B468CB   (1,306,200 B)
model.safetensors           DD924A11B4C220F3   (3,087,467,144 B)
```

两端 `sha256sum -c` 结果必须一致，尤其 `ucache/hashing.py` 与 `split_models.py`：
哈希方案或层切分任何一处不同，双端结果都会静默错位（不是崩溃，而是全 miss 或 logits 偏差）。

---

## 3. 部署步骤（手工装环境版）

### 3.1 准备两台机器

```bash
# 两台都执行
sudo apt-get update && sudo apt-get install -y python3.10 python3.10-venv rsync
mkdir -p /data/u_shaped && cd /data/u_shaped
```

### 3.2 打包并传文件（推荐用脚本）

在任意一台装了 bash 的 Linux 机器（或 WSL）上，把仓库放在 `text_generation_single_machine_toy/`
同级，然后：

```bash
cd /path/to/U-shape\ inference/text_generation_single_machine_toy
export WIKITEXT_ARROW=/path/to/wikitext-test.arrow
bash deploy/pack_linux.sh /tmp/exp18_linux          # 产出 /tmp/exp18_linux.tgz + SHA256SUMS

scp /tmp/exp18_linux.tgz <userA>@<A-IP>:/data/u_shaped/
scp /tmp/exp18_linux.tgz <userB>@<B-IP>:/data/u_shaped/
```

脚本会自动带上 `Qwen2.5-1.5B/ucache`、`src`、7 个 py 文件与 arrow，并生成 `SHA256SUMS`；
目标机上 `sha256sum -c SHA256SUMS` 即可确认两端一致。

若只能在 Windows 上操作，用 `scp`/`rsync` 按 §2 清单逐个传，注意 **`Qwen2.5-1.5B/ucache` 必须与
`exp18_run_multiturn.py` 同级**。

权重：若内网有共享盘，直接 `rsync -a` 一份过去；否则每台各自下载同一版本。

### 3.3 建环境（两台相同）

```bash
cd /data/u_shaped
python3.10 -m venv .venv
. .venv/bin/activate
pip install -U pip
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install "transformers==5.1.0" "fastapi==0.128.5" "uvicorn==0.40.0" \
            "numpy==2.2.6" "requests==2.32.5" "datasets==5.1.0" \
            "matplotlib==3.10.8" "pyarrow==25.0.1"
python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
```

> 版本务必照抄。本机 `transformers 5.1.0` 下 `split_models.py` 直接 import
> `transformers.modeling_attn_mask_utils` 与 `Qwen2Model` 的内部签名；5.x 的其他小版本
> 有再改内部结构的风险。若 pip 装不上，先 `pip index versions` 确认该组合存在。

### 3.4 解包并校验（两台）

```bash
cd /data/u_shaped && tar -xzf exp18_linux.tgz
ln -sfn /data/models/Qwen2.5-1.5B-Instruct ./model     # 仅方便查看，不参与 import
sha256sum exp18_*.py exp17_*.py u_kv_protocol.py exp_record.py fastapi_u_cloud_v2.py \
          src/*.py Qwen2.5-1.5B/ucache/*.py
```

### 3.5 预检（两台，不起服务也能跑）

```bash
export MODEL_DIR=/data/models/Qwen2.5-1.5B-Instruct
export WIKITEXT_ARROW=/data/u_shaped/data/wikitext-test.arrow

# cloud 机
bash deploy/preflight.sh cloud

# edge 机（cloud 起来之后再跑这一步）
export CLOUD_URL=http://<B-IP>:8002
bash deploy/preflight.sh edge
```

预检覆盖：目录对称、依赖、`transformers` 版本、权重、arrow 条数、import 链、cloud 健康、内存/核数。
退出码 `0` 全过，`5` 有 FAIL。

手动版等价命令：

```bash
python -c "import src.split_models, u_kv_protocol, exp18_edge_index, exp18_run_multiturn; print('imports OK')"
python -c "from exp18_run_multiturn import _load_local_wikitext as f; c=f(); print('corpus', len(c))"
```

### 3.6 起 cloud（B 机）

```bash
cd /data/u_shaped && . .venv/bin/activate
export BASE_MODEL=/data/models/Qwen2.5-1.5B-Instruct
export HOST=0.0.0.0 PORT=8002
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8          # 按核数调，避免跨核抢线程
nohup uvicorn fastapi_u_cloud_v2:app --host 0.0.0.0 --port 8002 \
      > cloud.log 2>&1 &
```

**注意：`/v2/health` 返回 ok 只代表端口通了，模型是懒加载。** 必须先打一次 warmup 把权重真正载入：

```bash
curl -s -X POST http://127.0.0.1:8002/v2/warmup \
  -H 'Content-Type: application/json' \
  -d '{"first_feature":[[0.0,0.0]],"hash_chain":[],"block_tokens":16}' | head -c 200
```

耗时约 7–15 秒（本机首次 warmup 6896 ms）。之后从 A 机确认：

```bash
curl -s http://<B-IP>:8002/v2/health
```

### 3.7 跑 exp18（A 机）

```bash
cd /data/u_shaped && . .venv/bin/activate
export MODEL_DIR=/data/models/Qwen2.5-1.5B-Instruct
export WIKITEXT_ARROW=/data/u_shaped/data/wikitext-test.arrow
export CLOUD_URL=http://<B-IP>:8002
export EXP17_OUT_DIR=/data/u_shaped/results

# 先冒烟：1 会话 × 1 轮，确认链路
python exp18_run_multiturn.py --samples 1 --turns 1 --seed 42 --out exp18_smoke

# 正式：10 会话 × 8 轮
python exp18_run_multiturn.py --samples 10 --turns 8 --seed 42 --out exp18_dual
```

**不要用 `run_exp18_selfcontained.py`**：它会在本机 127.0.0.1:8002 再起一个 cloud，
双机场景下既占端口又用错服务。

### 3.8 出图与判读（A 机）

```bash
python plot_exp18.py results/exp18_dual_<runid>_rounds.jsonl
```

退出码语义：`0` 判据通过；`5` top1 或 p95 不达标；`4` 无语料。
`plot_exp18.py` 里的 `saved_ratio` 只在 `matched_blocks` 与 oracle 一致时才可信，
双机跑完先看 jsonl 里 `top1_equal` 是否全 true。

---

## 4. 双机验收清单

- [ ] 两端 `sha256sum` 一致（§2 全部 15 项）
- [ ] 两端都能 `import exp18_run_multiturn` 且 `corpus` 条数正常（非内置 5 条）
- [ ] cloud warmup 预触发成功（`mid_hidden` 非空）
- [ ] A 机 `curl http://<B-IP>:8002/v2/health` 通
- [ ] 冒烟 1×1 输出 `top1_eq=True`，且 `matched_blocks=4`
- [ ] 正式 10×8 输出 `80` 轮、`rc=0`、`p95 < 1e-4`
- [ ] jsonl 里 `cloud_url` / `model` 字段指向 B 机与正确权重路径
- [ ] 记录 B 机 `nproc`、内存、`ping` RTT、`cloud.log` 中的 `compute_ms` 中位数

---

## 5. 打镜像会不会更容易？

**对你这个场景：会更省事，但不是"必须"，而且有一个容易踩的坑。**

### 5.1 镜像能解决的

| 痛点 | 镜像 |
|---|---|
| 两台机器装同一套 torch/transformers | 一次构建，两台复用 |
| 版本漂移导致 `split_models.py` 内部 API 报错 | 固化在 image 里 |
| 权重与 arrow 的搬运 | 直接打进 image（体积大但最省心） |
| 目录对称要求 | `WORKDIR` + `COPY` 结构固定，天然对称 |

### 5.2 镜像不能解决的

| 问题 | 说明 |
|---|---|
| 内存 | 镜像不改变 16 GB 下限 |
| 真实 RTT | 镜像不改变网络；跨机数值仍不可与单机对比 |
| 模型懒加载 | 仍要 warmup 预热 |
| 写入结果 | 必须挂 volume，否则容器删了数据没了 |
| 权重版本一致性 | 两台必须用**同一个 image tag**（或同一个 digest） |

### 5.3 坑：`torch` 的 manylinux 标签

本机能装到的 CPU wheel 是 `torch-2.10.0+cpu-cp310-cp310-manylinux_2_28_x86_64.whl`，
**要求 glibc ≥ 2.28**。也就是说：

- Ubuntu 20.04（glibc 2.31）、Debian 11、RHEL 9：没问题；
- CentOS 7（glibc 2.17）、老版 Amazon Linux 2 的某些镜像：**装不上**。

先确认 `ldd --version` 再决定基础镜像。若目标机是 CentOS 7，建议换 `ubuntu:22.04` 基础镜像
（容器内 glibc 由镜像提供，与宿主机无关）。

### 5.4 建议：**一个镜像，两种启动方式**

用一个 image 同时装 edge/cloud 依赖，靠 `command` 区分角色。这样只需构建/分发一次。

`deploy/Dockerfile`：

```dockerfile
FROM python:3.10-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=8 \
    MKL_NUM_THREADS=8 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl tini && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip && \
    pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu && \
    pip install "transformers==5.1.0" "fastapi==0.128.5" "uvicorn==0.40.0" \
                "numpy==2.2.6" "requests==2.32.5" "datasets==5.1.0" \
                "matplotlib==3.10.8" "pyarrow==25.0.1"

WORKDIR /app

# 目录结构必须保持: /app/Qwen2.5-1.5B/ucache 与 /app/*.py 同级
COPY Qwen2.5-1.5B/ucache/ /app/Qwen2.5-1.5B/ucache/
COPY src/ /app/src/
COPY u_kv_protocol.py exp17_testset_matrix.py exp_record.py \
     exp18_edge_index.py exp18_run_multiturn.py fastapi_u_cloud_v2.py plot_exp18.py /app/

# wikitext arrow 只有 1.25MB, 但不烤进镜像; 运行时挂载到 /app/data
#   -v /data/u_shaped/data:/app/data:ro

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "-c", "print('override CMD: cloud or edge')"]
```

权重**不建议**打进镜像（2.88 GiB，每次改代码都要重推）。用挂载：

```bash
# 构建上下文必须是 text_generation_single_machine_toy/（Dockerfile 引用 deploy/ 与 src/）
docker build -t ushape-exp18:20261102 -f deploy/Dockerfile .
docker save ushape-exp18:20261102 -o ushape-exp18.tgz   # 拷到两台机器
docker load -i ushape-exp18.tgz
```

（或者推到内网 registry，两台各 `docker pull`。）

### 5.5 两台机器的启动命令

B 机（cloud）：

```bash
docker run -d --name exp18-cloud \
  -p 8002:8002 \
  -v /data/models:/app/models:ro \
  -v /data/u_shaped/data:/app/data:ro \
  -v /data/u_shaped/results:/app/results \
  -e BASE_MODEL=/app/models/Qwen2.5-1.5B-Instruct \
  -e HOST=0.0.0.0 -e PORT=8002 \
  ushape-exp18:20261102 \
  uvicorn fastapi_u_cloud_v2:app --host 0.0.0.0 --port 8002
```

A 机（edge）：

```bash
docker run --rm --name exp18-edge \
  -v /data/models:/app/models:ro \
  -v /data/u_shaped/data:/app/data:ro \
  -v /data/u_shaped/results:/app/results \
  -e MODEL_DIR=/app/models/Qwen2.5-1.5B-Instruct \
  -e WIKITEXT_ARROW=/app/data/wikitext-test.arrow \
  -e CLOUD_URL=http://<B-IP>:8002 \
  -e EXP17_OUT_DIR=/app/results \
  ushape-exp18:20261102 \
  python exp18_run_multiturn.py --samples 10 --turns 8 --seed 42 --out exp18_dual
```

冒烟把最后一行换成 `--samples 1 --turns 1 --out exp18_smoke`。

### 5.6 镜像方案的注意事项

- **A 机（edge）只需要出网到 B:8002**，不需要 `-p` 映射任何端口；
- 容器内 `OMP_NUM_THREADS=8` 是写死的，若宿主机核数不同，用 `-e OMP_NUM_THREADS=$(nproc)` 覆盖；
- `HF_HUB_OFFLINE=1` 是为了避免 transformers 联网探测；若你不用 datasets 的在线下载，这个环境变量可以保留；
- **不要给 cloud 容器加 `--memory=8g`**：实测峰值 8.99 GB，会被 OOM killer 杀掉，表现为
  客户端 `ConnectionResetError 10054` / `RemoteProtocolError`；
- 结果文件在容器内写 `/app/results`，必须挂 volume；`plot_exp18.py` 可以再起一个一次性容器跑，
  或直接在宿主机 `pip install matplotlib` 后跑。

### 5.7 结论建议

- **只有两台机器、只跑一两次**：手工装（§3）更快，镜像构建要 10–20 分钟且要先搬 200 MB torch。
- **要反复跑 / 机器会重装 / 要给同门复用**：打镜像，收益主要在"版本一致 + 目录对称"。
- **不要为了让镜像变小而删权重或 arrow**：权重与 arrow 都用 volume 挂载（本 Dockerfile 不 COPY data/），镜像保持可复用。

---

## 6. 常见故障对照

| 现象 | 原因 | 处理 |
|---|---|---|
| `corpus too short for multiturn`，0 轮 | 没有 wikitext arrow，回退到 33 token 内置语料 | 设 `WIKITEXT_ARROW` 或放对缓存路径 |
| `ModuleNotFoundError: ucache` | 目录不对称，`Qwen2.5-1.5B/ucache` 不在 toy 同级 | 按 §2 结构摆放 |
| `ImportError: transformers.modeling_attn_mask_utils` | transformers 版本不对 | 锁 5.1.0 |
| `Connection refused` (edge) | cloud 未起 / 防火墙 / `CLOUD_URL` 写错 | 先在 B 机 `curl 127.0.0.1:8002/v2/health` |
| `ConnectionResetError 10054` | cloud 正在加载权重时收到大请求，或内存被 OOM | 先 warmup；检查内存 |
| 首轮耗时 7–15 s | 正常，cloud 懒加载权重 | 用 warmup 预热后再计时 |
| `probe 0 != edge LCP m` 断言失败 | 两端 `block_tokens` 或哈希实现不一致 | 两端同 bt、同 `hashing.py` |
| 所有轮 `matched_blocks=0` | 权重版本不同 / 哈希不一致 | 比对 `model.safetensors` 与 `hashing.py` 哈希 |
| `plot_exp18.py` 报 no rounds | 结果目录不是 `results/` 或没传路径 | 显式传 jsonl 路径 |
| 端口 8002 被占（手工 cloud + selfcontained） | 同时起了两个 cloud | 双机只用 §3.6 的常驻 cloud |

---

## 7. 论文口径提醒（双机特有）

1. **传输量被 JSON 十六进制放大**：实测 baseline 约 62 KB/token，reuse 约 62 KB/新算 token。
   这是 `req.first_feature` 直接传 float 列表 + cloud 端 `np.asarray(...).tobytes().hex()` 的结果，
   **不是**协议设计的 32 B/block。论文里若要讲"中间只传 hash + 新增段 hidden"，
   必须区分"协议语义"与"当前实现编码开销"。
2. **每轮 warmup 全量重算**：`speedup_e2e` 只比"本轮 reuse vs 本轮全量"，
   warmup 成本不计入；双机 RTT 越大，这个保守下界越明显。
3. **cloud 命中是当轮自证**：`chain_r[:m]` 来自当轮 warmup，必然命中；
   跨轮累积命中未被独立验证（见 `EXP18_SUMMARY.md` 的"口径/文档问题"）。
4. **跨机不要与单机数值直接比**：必须标注机器型号、核数、内存、RTT、是否容器。
5. **RTT 曲线**用 `total_network_ms`（probe + reuse 两次往返），不要用 `reuse_network_ms`。

### 5.8 镜像内的冒烟命令

```bash
# B 机: 预热 cloud(容器内)
docker exec exp18-cloud curl -s -X POST http://127.0.0.1:8002/v2/warmup \
  -H 'Content-Type: application/json' \
  -d '{"first_feature":[[0.0,0.0]],"hash_chain":[],"block_tokens":16}' | head -c 120

# A 机: 1 会话 × 1 轮
docker run --rm --name exp18-smoke \
  -v /data/models:/app/models:ro \
  -v /data/u_shaped/data:/app/data:ro \
  -v /data/u_shaped/results:/app/results \
  -e MODEL_DIR=/app/models/Qwen2.5-1.5B-Instruct \
  -e CLOUD_URL=http://<B-IP>:8002 \
  ushape-exp18:20261102 \
  python exp18_run_multiturn.py --samples 1 --turns 1 --seed 42 --out exp18_dual_smoke

# A 机: 正式 + 出图(容器内已装 matplotlib)
docker run --rm -v /data/u_shaped/results:/app/results ushape-exp18:20261102 \
  python plot_exp18.py /app/results/exp18_dual_<runid>_rounds.jsonl
```

镜像内 `EXP17_OUT_DIR=/app/results` 已在 Dockerfile 里设好，因此 `--out` 只需给名字；
若不挂 volume，结果随容器删除而丢失。
