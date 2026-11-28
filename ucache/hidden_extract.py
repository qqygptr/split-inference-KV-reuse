"""加载模型、做 prefill、抽取 hidden states 并按 block 切分。

U 型推理中,边缘端跑的就是这部分:把 prompt 喂进模型、取最终 hidden states,
发往云端。云端用这些 hidden states 去匹配已存的 KV cache。
"""
from __future__ import annotations
import functools
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@functools.lru_cache(maxsize=1)
def load_model_and_tokenizer(model_dir: str):
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()
    model.to("cpu")
    return model, tok


def prefill_hidden(prompt: str, model_dir: str, layer: int = -1,
                   batch_size: int = 1) -> torch.Tensor:
    """对单条 prompt 做 prefill,返回指定层的 hidden states。

    layer: 取第几层 hidden state。-1 = 最后一层(post-norm,LM head 输入)。
    batch_size=1 时直接返回 (T, H);用于跨 batch 漂移测试时可 >1。
    """
    model, tok = load_model_and_tokenizer(model_dir)
    enc = tok(prompt, return_tensors="pt")
    input_ids = enc["input_ids"]
    if batch_size > 1:
        # 把同一条 prompt 复制成 batch(用于测试 batch 是否改变 hidden)
        input_ids = input_ids.expand(batch_size, -1)
        attention_mask = enc["attention_mask"].expand(batch_size, -1)
    else:
        attention_mask = enc["attention_mask"]
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask,
                    output_hidden_states=True, use_cache=False)
    hs = out.hidden_states  # tuple, len = num_layers+1
    if layer == -1:
        h = hs[-1][0]   # 去掉 batch 维
    else:
        h = hs[layer + 1][0]
    return h.detach()


def prefill_hidden_batched(prompts: list[str], model_dir: str,
                            layer: int = -1):
    """对多条 prompt 一次性 batch prefill(左 padding)。

    返回 list[(T_i, H)] —— 每条按自身长度切出。
    用于跨 batch 漂移测试:把同一条 prompt 在 batch=1 与 batch>1 下分别 prefill,
    比较二者的 hidden state 是否 bit 一致。
    """
    model, tok = load_model_and_tokenizer(model_dir)
    # 右 padding 不会改变已有 token 的 hidden(注意力 mask 把 pad 排除),更干净
    enc = tok(prompts, return_tensors="pt", padding=True, padding_side="right")
    with torch.no_grad():
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                    output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    layer_h = hs[-1] if layer == -1 else hs[layer + 1]
    results = []
    for i in range(len(prompts)):
        L = enc["attention_mask"][i].sum().item()
        results.append(layer_h[i, :L].detach())
    return results
