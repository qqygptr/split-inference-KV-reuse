"""核心哈希:quantize -> serialize -> 前缀链式 SHA256。

block_hash = SHA256( parent_hash || serialize(quantized_hidden_block) )

设计要点:
- 父哈希前缀链式:与 vLLM 等传统 token-hash 前缀复用一致,保证
  两个内容相同但前文不同的 block 不会被错误复用。
- 量化在序列化前完成,量化是确定性函数,故 same input -> same bytes -> same hash。
- INT8 量化时 scale/min 必须纳入序列化(参与哈希),否则两个
  数值不同但量化索引相同的 block 会被误判为同一 block(假碰撞)。
- 所有 numpy 数组统一使用显式小端序 dtype(<f4, <f2, <i1, <u1),
  保证跨平台字节序一致。
- bfloat16 通过 torch 原生实现(numpy 无 bf16 类型),不再用 fp16 代理。
- INT8 minmax 使用 uint8(0-255)而非 int8(-128-127),避免溢出。
- 序列化 header 包含 scheme 标识,使 fp16 与 bfloat16 产生不同 payload。

注意:哈希相同只表示量化后的规范化表示相同(量化碰撞),
不等价于原始 hidden states 完全相同,也不保证 KV cache 可安全复用。
复用正确性需要独立的 KV 一致性验证,不能只依赖哈希。
"""
from __future__ import annotations
import hashlib
import numpy as np
import torch

GENESIS_PARENT = b"\x00" * 32  # 链首:全零父哈希,等价于传统方案里的空前缀


def _validate_input(hidden: torch.Tensor):
    """检查输入合法性:非空、无 NaN/Inf。"""
    if hidden.numel() == 0:
        raise ValueError("hidden tensor is empty")
    if torch.isnan(hidden).any():
        raise ValueError("hidden contains NaN")
    if torch.isinf(hidden).any():
        raise ValueError("hidden contains Inf")


def quantize(hidden: torch.Tensor, scheme: str,
             int8_scheme: str = "minmax") -> tuple[np.ndarray, dict]:
    """把 (T, H) 的 hidden state 量化为 numpy 数组 + 反量化参数。

    返回 (quantized_array, params):
      - fp32:       q=<f4, params={}
      - fp16:       q=<f2, params={}
      - bfloat16:   q=<i2 (bf16 bit pattern via torch), params={"raw_dtype":"bfloat16"}
      - int8 sym:   q=<i1, params={"scale":<f4, "scheme":"symmetric"}
      - int8 minmax:q=<u1, params={"scale":<f4, "min":<f4, "scheme":"minmax"}

    所有 dtype 强制小端序,保证跨平台一致。
    量化是确定性的:同一输入 -> 同一输出,bit 级稳定。
    """
    _validate_input(hidden)

    if hidden.dtype != torch.float32:
        hidden = hidden.to(torch.float32)  # 量化基准统一在 fp32 上做
    arr = hidden.detach().cpu().numpy()

    if scheme == "fp32":
        return arr.astype("<f4"), {}

    if scheme == "fp16":
        return arr.astype("<f2"), {}

    if scheme == "bfloat16":
        # numpy 无原生 bf16;通过 torch 做真正的 bf16 cast
        # bf16 -> fp32(lossless) -> bf16(lossless) -> raw bytes
        bf16 = hidden.detach().to(torch.bfloat16)
        # view as int16 提取 2-byte 原始位模式
        raw = bf16.contiguous().view(torch.int16).cpu().numpy()
        return raw.astype("<i2"), {"raw_dtype": "bfloat16"}

    if scheme == "int8":
        if int8_scheme == "symmetric":
            # 对称量化:范围 [-128, 127],用 int8
            amax = np.max(np.abs(arr), axis=-1, keepdims=True)
            scale = amax / 127.0
            scale = np.where(scale == 0, 1.0, scale)
            q = np.round(arr / scale).clip(-128, 127).astype("<i1")
            return q, {"scale": scale.astype("<f4"), "scheme": "symmetric"}
        # minmax 非对称量化:范围 [0, 255],用 uint8(不是 int8!)
        mn = arr.min(axis=-1, keepdims=True)
        mx = arr.max(axis=-1, keepdims=True)
        rng = (mx - mn)
        rng = np.where(rng == 0, 1.0, rng)
        scale = rng / 255.0
        q = np.round((arr - mn) / scale).clip(0, 255).astype("<u1")
        return q, {"scale": scale.astype("<f4"), "min": mn.astype("<f4"),
                    "scheme": "minmax"}
    raise ValueError(f"unknown quant scheme: {scheme}")


def _scheme_label(params: dict, q: np.ndarray) -> str:
    """从 params 和 q.dtype 推导 scheme 标识,写入 header。"""
    if "raw_dtype" in params:
        return params["raw_dtype"]
    if "scheme" in params:
        return f"int8_{params['scheme']}"
    if q.dtype == np.dtype("<f4"):
        return "fp32"
    if q.dtype == np.dtype("<f2"):
        return "fp16"
    return str(q.dtype)


def serialize(q: np.ndarray, params: dict | None = None) -> bytes:
    """量化数组 + 参数序列化为字节流,作为 SHA256 输入。

    字节流结构(全部小端序):
      header:  scheme_label|dtype_str|shape|  (ASCII)
      params:  对每个数值参数:key_ascii + '=' + 4B_count(little-endian uint32) + data(<f4)
      body:    q.tobytes()

    scheme 标识写入 header 使 fp16(<f2)与 bfloat16(<i2 bf16 bits)产生不同 payload。
    每个参数有 4 字节长度前缀,避免多维参数的边界歧义。
    """
    if params is None:
        params = {}

    label = _scheme_label(params, q)
    header = f"{label}|{q.dtype.str}|{','.join(map(str, q.shape))}|".encode()

    body = np.ascontiguousarray(q).tobytes()

    # 参数区:每个数值参数编码为 key + '=' + 4B element count + data
    param_bytes = b""
    for key in sorted(params.keys()):
        if key in ("raw_dtype", "scheme"):
            continue  # 字符串元数据,已体现在 header 的 scheme_label
        val = np.ascontiguousarray(params[key]).astype("<f4")
        param_bytes += key.encode() + b"="
        param_bytes += np.array([val.size], dtype="<u4").tobytes()  # 4B 长度前缀
        param_bytes += val.tobytes()

    return header + param_bytes + body


def dequantize(q: np.ndarray, params: dict) -> np.ndarray:
    """从量化数组 + 参数反量化回近似的 fp32 值。

    用于实验中计算量化误差(RMSE):dequantize 后的值 vs 原始 bf16 基线值。
      - fp32/fp16:直接 cast 回 fp32
      - bfloat16:  int16 位模式 -> torch.bfloat16 -> float32
      - int8 sym:  deq = q * scale
      - int8 minmax:deq = q * scale + min  (q 为 uint8,需先转 float32)
    """
    if not params:
        return q.astype(np.float32)

    if params.get("raw_dtype") == "bfloat16":
        # int16 位模式 -> torch.bfloat16 -> float32
        t = torch.from_numpy(q.astype(np.int16)).view(torch.bfloat16)
        return t.float().numpy()

    if params.get("scheme") == "symmetric":
        return (q.astype(np.float32) * params["scale"]).astype(np.float32)

    # minmax: q 是 uint8,先转 float32 再乘加
    return (q.astype(np.float32) * params["scale"] + params["min"]).astype(np.float32)


def block_hash(parent_hash: bytes, hidden_block: torch.Tensor,
               scheme: str = "bfloat16", int8_scheme: str = "minmax") -> bytes:
    """计算单个 block 的 32 字节 SHA256。

    hidden_block: (T, H) 的单 block hidden state。
    返回 32 字节 digest。
    """
    q, params = quantize(hidden_block, scheme, int8_scheme)
    payload = serialize(q, params)
    h = hashlib.sha256(parent_hash + payload).digest()
    return h


def hash_chain(hidden_seq: torch.Tensor, scheme: str = "bfloat16",
               int8_scheme: str = "minmax", block_tokens: int = 16):
    """对一整条 (T, H) hidden state 序列按 block 切分,生成前缀链式哈希列表。

    返回 (num_blocks, 32) 的 bytes 列表,与每 block 起止 token 索引列表。
    最后一个 block 若不足 block_tokens,仍独立成块(传统方案同样如此)。
    """
    if block_tokens <= 0:
        raise ValueError("block_tokens must be positive")
    assert hidden_seq.dim() == 2, f"expect (T,H), got {tuple(hidden_seq.shape)}"
    T = hidden_seq.shape[0]
    parent = GENESIS_PARENT
    hashes = []
    ranges = []
    for s in range(0, T, block_tokens):
        e = min(s + block_tokens, T)
        bh = block_hash(parent, hidden_seq[s:e], scheme, int8_scheme)
        hashes.append(bh)
        ranges.append((s, e))
        parent = bh
    return hashes, ranges


def hex_id(b: bytes) -> str:
    return b.hex()
