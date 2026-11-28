# src/log_utils.py
import time

# ====== ANSI 颜色定义 ======
RESET = "\033[0m"

RED = "\033[31m"          # 设备 / 维度信息
GREEN = "\033[32m"        # FirstQwen2ForCausalLM
BLUE = "\033[34m"         # SecondQwen2ForCausalLM
DARK_BLUE = "\033[94m"    # ThirdQwen2ForCausalLM（深一点的蓝）

YELLOW = "\033[33m"       # Attention 相关提示
MAGENTA = "\033[35m"      # RMSNorm 相关提示
CYAN = "\033[36m"         # MLP / Linear 相关提示


def fmt_ms(t_start: float, t_end: float) -> str:
    return f"{(t_end - t_start) * 1000:.3f} ms"


def log_colored(prefix: str, msg: str, color: str = RESET):
    print(f"{color}{prefix} {msg}{RESET}")


def log_block_start(tag: str, color: str = RESET):
    """标记一个 block 的开始（可选用）"""
    print(f"{color}[{tag}] START{RESET}")


def log_block_end(tag: str, t_start: float, color: str = RESET):
    """标记一个 block 的结束并打印耗时"""
    t_end = time.perf_counter()
    print(f"{color}[{tag}] END, cost={fmt_ms(t_start, t_end)}{RESET}")
    return t_end

