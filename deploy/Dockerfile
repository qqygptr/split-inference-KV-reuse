# Exp18 Linux 双机镜像: edge / cloud 共用同一镜像, 靠 CMD 区分角色。
# 构建上下文 = text_generation_single_machine_toy/ 目录 (不是 deploy/)。
#   docker build -t ushape-exp18:20261102 -f deploy/Dockerfile .
# 权重与 wikitext arrow 不打进镜像, 运行时挂载 (见 EXP18_LINUX_DEPLOY.md §5.5)。
FROM python:3.10-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=8 \
    MKL_NUM_THREADS=8 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl tini \
    && rm -rf /var/lib/apt/lists/*

# 依赖清单来自构建上下文, 必须排在 pip install 之前
COPY deploy/requirements-exp18.txt /tmp/requirements-exp18.txt

# torch 用 CPU wheel; 该 wheel 标签为 manylinux_2_28, 需要 glibc>=2.28 (bookworm 为 2.36)
RUN pip install --upgrade pip \
    && pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r /tmp/requirements-exp18.txt

WORKDIR /app

# 目录结构必须保持对称: /app/Qwen2.5-1.5B/ucache 与 /app/*.py 同级
COPY Qwen2.5-1.5B/ucache/ /app/Qwen2.5-1.5B/ucache/
COPY src/ /app/src/
COPY u_kv_protocol.py exp17_testset_matrix.py exp_record.py \
     exp18_edge_index.py exp18_run_multiturn.py fastapi_u_cloud_v2.py plot_exp18.py /app/

ENV MODEL_DIR=/app/model \
    BASE_MODEL=/app/model \
    WIKITEXT_ARROW=/app/data/wikitext-test.arrow \
    EXP17_OUT_DIR=/app/results

RUN mkdir -p /app/results /app/data

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "-c", "print('override CMD: cloud -> uvicorn fastapi_u_cloud_v2:app --host 0.0.0.0 --port 8002 ; edge -> python exp18_run_multiturn.py --samples 10 --turns 8')"]