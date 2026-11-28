#!/usr/bin/env bash
# 在 Linux 目标机上执行: 生成 exp18 双机最小包 + 校验清单。
#   bash deploy/pack_linux.sh /tmp/exp18_linux
# 产出:
#   /tmp/exp18_linux.tgz         传给两台机器
#   /tmp/exp18_linux/SHA256SUMS  两端 sha256sum -c SHA256SUMS
set -euo pipefail

OUT="${1:-/tmp/exp18_linux}"
TOY="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$TOY/.." && pwd)"           # 仓库根, 与 text_generation_single_machine_toy 同级
UCACHE="$ROOT/Qwen2.5-1.5B/ucache"       # u_kv_protocol.py 会向上找这个位置
ARROW="${WIKITEXT_ARROW:-}"

if [ ! -f "$UCACHE/hashing.py" ]; then
  echo "ERROR: 找不到 $UCACHE/hashing.py" >&2
  echo "       Qwen2.5-1.5B/ucache 必须与 text_generation_single_machine_toy/ 同级" >&2
  exit 3
fi
if [ -z "$ARROW" ] || [ ! -f "$ARROW" ]; then
  echo "ERROR: export WIKITEXT_ARROW=/path/to/wikitext-test.arrow" >&2
  echo "       没有它 exp18 会回退到 33 token 内置语料并跑出 0 轮" >&2
  exit 4
fi

rm -rf "$OUT"
mkdir -p "$OUT/Qwen2.5-1.5B/ucache" "$OUT/src" "$OUT/data"

cp "$UCACHE"/*.py "$OUT/Qwen2.5-1.5B/ucache/"
cp "$TOY"/src/split_models.py "$TOY"/src/log_utils.py "$OUT/src/"
cp "$TOY"/u_kv_protocol.py "$TOY"/exp17_testset_matrix.py "$TOY"/exp_record.py \
   "$TOY"/exp18_edge_index.py "$TOY"/exp18_run_multiturn.py \
   "$TOY"/fastapi_u_cloud_v2.py "$TOY"/plot_exp18.py "$OUT/"
mkdir -p "$OUT/deploy"
cp "$TOY"/deploy/preflight.sh "$OUT/deploy/"
cp "$ARROW" "$OUT/data/wikitext-test.arrow"

( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | \
    xargs -0 sha256sum > SHA256SUMS )

tar -czf "$OUT.tgz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
echo "packed: $OUT.tgz"
echo "files :"
( cd "$OUT" && find . -type f | sort | sed 's/^/  /' )
echo
echo "next  : scp $OUT.tgz <user>@<host>:/data/u_shaped/"
echo "verify: cd /data/u_shaped && tar -xzf $(basename "$OUT").tgz"
echo "        cd $(basename "$OUT") && sha256sum -c SHA256SUMS"
