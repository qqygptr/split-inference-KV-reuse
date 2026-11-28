#!/usr/bin/env bash
# Exp18 双机预检: 在 edge 与 cloud 两台机器上分别执行, 不启动服务。
#   bash deploy/preflight.sh cloud   # 需要 MODEL_DIR
#   bash deploy/preflight.sh edge    # 需要 MODEL_DIR / WIKITEXT_ARROW / CLOUD_URL
# 退出码: 0 全过; 5 有 FAIL; 3 目录不对
set -u

ROLE="${1:-edge}"
PY="${PYTHON:-python3}"
FAIL=0
WARN=0

say()  { printf '%-52s %s\n' "$1" "$2"; }
ok()   { say "$1" "OK"; }
bad()  { say "$1" "FAIL"; FAIL=$((FAIL+1)); }
warn() { say "$1" "WARN"; WARN=$((WARN+1)); }

cd "$(dirname "$0")/.." 2>/dev/null || { echo "cannot cd to repo"; exit 3; }

echo "== role=$ROLE  cwd=$(pwd) =="
echo "== $($PY -V 2>&1) =="

# 1) 目录对称性 (u_kv_protocol.py 向上找 Qwen2.5-1.5B/ucache)
for p in Qwen2.5-1.5B/ucache/hashing.py src/split_models.py src/log_utils.py \
         u_kv_protocol.py exp17_testset_matrix.py exp_record.py exp18_edge_index.py; do
  if [ -f "$p" ]; then ok "$p"; else bad "$p"; fi
done
if [ "$ROLE" = "cloud" ]; then
  if [ -f fastapi_u_cloud_v2.py ]; then ok "fastapi_u_cloud_v2.py"; else bad "fastapi_u_cloud_v2.py"; fi
else
  if [ -f exp18_run_multiturn.py ]; then ok "exp18_run_multiturn.py"; else bad "exp18_run_multiturn.py"; fi
fi

# 2) 依赖 (逐项报告, 不提前退出)
for m in torch transformers fastapi uvicorn numpy requests datasets pyarrow; do
  if $PY -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('$m') else 1)" 2>/dev/null; then
    ok "module $m"
  else
    bad "module $m"
  fi
done

$PY -c "import torch,transformers;print('  torch',torch.__version__,'| transformers',transformers.__version__)" 2>/dev/null
if $PY -c "import transformers,sys; sys.exit(0 if transformers.__version__.startswith('5.1.') else 1)" 2>/dev/null; then
  ok "transformers 5.1.x"
else
  warn "transformers 不是 5.1.x (split_models 依赖其内部 API)"
fi

# 3) 模型权重
if [ -z "${MODEL_DIR:-}" ]; then
  bad "MODEL_DIR 未设置"
elif [ -f "$MODEL_DIR/model.safetensors" ]; then
  ok "weights $MODEL_DIR ($(du -h "$MODEL_DIR/model.safetensors" | cut -f1))"
else
  bad "weights $MODEL_DIR/model.safetensors"
fi

# 4) 语料: 内置回退只有 33 token, exp18 会 0 轮
if [ "$ROLE" = "edge" ]; then
  if [ -z "${WIKITEXT_ARROW:-}" ]; then
    bad "WIKITEXT_ARROW 未设置 (无 arrow 只能跑 0 轮)"
  elif [ -f "$WIKITEXT_ARROW" ]; then
    ok "arrow $WIKITEXT_ARROW"
  else
    bad "arrow $WIKITEXT_ARROW 不存在"
  fi
fi

# 5) 导入链 + 语料条数 (依赖齐全时才可能通过)
if [ -n "${MODEL_DIR:-}" ]; then
  export MODEL_DIR
  [ -n "${WIKITEXT_ARROW:-}" ] && export WIKITEXT_ARROW
  if $PY -c "import fastapi_u_cloud_v2" 2>/dev/null; then
    ok "import fastapi_u_cloud_v2"
  else
    bad "import fastapi_u_cloud_v2"
  fi
  if [ "$ROLE" = "edge" ]; then
    if $PY -c "import exp18_run_multiturn" 2>/dev/null; then
      ok "import exp18_run_multiturn"
    else
      bad "import exp18_run_multiturn"
    fi
    if $PY -c "
import sys
from exp18_run_multiturn import _load_local_wikitext
c = _load_local_wikitext()
print('  corpus', len(c), '| longest', max((len(x) for x in c), default=0))
sys.exit(0 if len(c) > 10 else 1)
" 2>/dev/null; then
      ok "wikitext corpus"
    else
      bad "wikitext corpus (条数<=10, 多半是内置回退)"
    fi
  fi
fi

# 6) 连通性
if [ "$ROLE" = "edge" ]; then
  if [ -z "${CLOUD_URL:-}" ]; then
    bad "CLOUD_URL 未设置"
  elif curl -fsS -m 10 "$CLOUD_URL/v2/health" >/dev/null 2>&1; then
    ok "cloud health $CLOUD_URL"
  else
    bad "cloud health $CLOUD_URL"
  fi
fi

# 7) 资源
CORES=$(nproc 2>/dev/null || echo 0)
MEM_G=$(awk '/MemTotal/ {printf "%.1f", $2/1024/1024}' /proc/meminfo 2>/dev/null || echo 0)
echo "== cores=$CORES mem=${MEM_G}GB =="
awk -v m="${MEM_G:-0}" 'BEGIN{exit !(m>=14)}' && ok "mem >= 14GB" || warn "mem < 14GB (实测 cloud 9.0GB / edge 5.9GB)"
if [ "${CORES:-0}" -ge 8 ]; then ok "cores >= 8"; else warn "cores < 8"; fi

echo "== FAIL=$FAIL WARN=$WARN =="
if [ "$FAIL" -eq 0 ]; then exit 0; else exit 5; fi
