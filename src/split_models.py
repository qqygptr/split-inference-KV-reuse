# coding=utf-8
# 本文件是基于 transformers.models.qwen2.modeling_qwen2 中的 Qwen2Model / Qwen2ForCausalLM
# 进行的“三段拆分推理（First / Second / Third）”实现。
#
# 设计目标：
#   - 保留 Qwen2 官方 forward 的大部分逻辑（attention mask、Cache、sliding_window、flash_attn 等）
#   - 只改动「decoder layers 的执行范围」以及「是否在本段执行最终 norm / lm_head」
#   - 提供和原 LLaMA 版 split_models.py 功能上等价的三个子模型：
#       FirstQwen2ForCausalLM  : 负责 0 ~ first_split_layer_index-1 层
#       SecondQwen2ForCausalLM : 负责 first_split_layer_index ~ second_split_layer_index-1 层
#       ThirdQwen2ForCausalLM  : 负责 second_split_layer_index ~ last 层 + final norm + lm_head

from typing import Optional, Tuple, Union

import torch
from torch import nn
from torch.nn import CrossEntropyLoss

from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_attn_mask_utils import (
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
)
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.utils import logging

from transformers.models.qwen2.modeling_qwen2 import Qwen2Model, Qwen2ForCausalLM

from src.log_utils import (
    GREEN, BLUE, DARK_BLUE, RED, YELLOW, MAGENTA, CYAN,
    log_colored, fmt_ms,
)
import time





logger = logging.get_logger(__name__)


# ======================================================================
# 工具层：ExtendedIdentity
# ======================================================================


class ExtendedIdentity(torch.nn.Identity):
    """
    一个“带吃参能力”的 Identity。保持函数签名兼容 decoder layer / embed / norm / lm_head：
      - 接受任意 *args / **kwargs
      - 但只返回 input 本身
    """

    def forward(self, input, *args, **kwargs):
        return input


def _max_cached_seq_len(cache, layer_start: int = 0, layer_end: int = None) -> int:
    """
    max sequence length across non-empty cache layers in [layer_start, layer_end).
    For split models, each segment only owns a contiguous slice of layers (first:
    [0,cut1), mid: [cut1,cut2), third: [cut2,n)); other layers may be empty or may
    have been updated by another segment, so we must only look at our own layers.
    """
    if layer_end is None:
        layer_end = len(cache.layers)
    try:
        best = 0
        for li in range(layer_start, min(layer_end, len(cache.layers))):
            layer = cache.layers[li]
            k = getattr(layer, "keys", None)
            if k is None or k.numel() == 0:
                continue
            best = max(best, k.shape[-2])
        return best
    except Exception:
        return 0


def _get_attn_impl(module: nn.Module) -> Optional[str]:
    """
    兼容不同 transformers 版本：
      - 有的用 _attn_implementation
      - 有的用 attn_implementation
    """
    return getattr(module, "_attn_implementation", getattr(module, "attn_implementation", None))


# ======================================================================
# 第一段：FirstQwen2Model / FirstQwen2ForCausalLM
# ======================================================================


class FirstQwen2Model(Qwen2Model):
    """
    First 段的 Qwen2Model：
      - 完全继承 Qwen2Model 的结构，只在 forward 里：
          * 新增 first_split_layer_index 参数
          * decoder 层循环只跑 [0, first_split_layer_index) 范围
          * 不做 final norm
    """

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        first_split_layer_index: int = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, Tuple[Tuple[torch.Tensor]]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        sub_sample_lengths=None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        # ----------------- 开关逻辑（照抄官方） -----------------
        output_attentions = (
            output_attentions if output_attentions is not None else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        past_key_values = past_key_values
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # ----------------- input_ids / inputs_embeds 形状 -----------------
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape
        elif inputs_embeds is not None:
            batch_size, seq_length, _ = inputs_embeds.shape
        else:
            raise ValueError("You have to specify either decoder_input_ids or decoder_inputs_embeds")

        # ----------------- gradient checkpointing 与 cache 不兼容 -----------------
        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        # ----------------- Cache 处理（新老两种格式） -----------------
        # 先确定本段层范围,再算 past 长度
        _num_layers = len(self.layers)
        if first_split_layer_index is None:
            first_split_layer_index = _num_layers
        first_split_layer_index = max(0, min(first_split_layer_index, _num_layers))
        past_key_values_length = 0
        use_legacy_cache = False
        if use_cache:
            use_legacy_cache = not isinstance(past_key_values, Cache)
            if use_legacy_cache and past_key_values is not None:
                past_key_values = DynamicCache.from_legacy_cache(past_key_values)

            if past_key_values is None:
                past_key_values = DynamicCache(config=self.config)
                past_key_values_length = 0
            elif hasattr(past_key_values, "get_usable_length"):
                past_key_values_length = past_key_values.get_usable_length(seq_length)
            elif hasattr(past_key_values, "get_seq_length"):
                past_key_values_length = _max_cached_seq_len(past_key_values, 0, first_split_layer_index)
            elif isinstance(past_key_values, (tuple, list)):
                if len(past_key_values) == 0:
                    past_key_values_length = 0
                else:
                    kv = past_key_values[0]
                    key = kv[0]
                    if key.ndim < 4:
                        raise RuntimeError(
                            f"Unexpected KV shape: expected [B, H, S, D], got {key.shape}"
                        )
                    past_key_values_length = key.shape[-2]
            else:
                raise TypeError(
                    f"Unsupported past_key_values type: {type(past_key_values)}. "
                    f"Expected Cache or tuple(list) structure."
                )

        # ----------------- position_ids -----------------
        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length,
                seq_length + past_key_values_length,
                dtype=torch.long,
                device=device,
            )
            position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
        else:
            position_ids = position_ids.view(-1, seq_length).long()

        # ----------------- inputs_embeds -----------------
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)






        hidden_states = inputs_embeds


        




        attn_impl = _get_attn_impl(self)

        if attn_impl in ("flash_attention_2", "flash_attention_2_packing"):
            if attention_mask is not None:
                if attention_mask.dtype != torch.long:
                    attention_mask = attention_mask if (0 in attention_mask) else None
        elif attn_impl == "sdpa" and not output_attentions:
            attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                attention_mask,
                (batch_size, seq_length),
                hidden_states,
                past_key_values_length,
            )
        else:
            attention_mask = _prepare_4d_causal_attention_mask(
                attention_mask,
                (batch_size, seq_length),
                hidden_states,
                past_key_values_length,
                sliding_window=self.config.sliding_window,
            )

        # ----------------- rotary position_embeddings -----------------

        t_rope_start = time.perf_counter()
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        t_rope_end = time.perf_counter()




        # ----------------- 真正开始走层 -----------------
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache: Optional[Cache] = past_key_values if use_cache else None

        # 5.x 需要 cache_position(由 past 长度 + 新 seq 构造)
        cache_position = torch.arange(
            past_key_values_length,
            past_key_values_length + seq_length,
            dtype=torch.long,
            device=hidden_states.device,
        )

        num_layers = len(self.layers)
        if first_split_layer_index is None:
            first_split_layer_index = num_layers
        first_split_layer_index = max(0, min(first_split_layer_index, num_layers))

        for layer_idx in range(0, first_split_layer_index):
            decoder_layer = self.layers[layer_idx]

            #检查点，每个layer 加计时
            t_layer_start = time.perf_counter()


            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    position_embeddings,
                    past_key_values,
                    sub_sample_lengths,
                    output_attentions,
                    use_cache,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    sub_sample_lengths=sub_sample_lengths,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )


            t_layer_end = time.perf_counter()

            if isinstance(layer_outputs, tuple):
                hidden_states = layer_outputs[0]
                if output_attentions and len(layer_outputs) >= 2:
                    all_self_attns += (layer_outputs[1],)
                if use_cache and len(layer_outputs) >= (3 if output_attentions else 2):
                    next_decoder_cache = layer_outputs[2] if output_attentions else layer_outputs[1]
                    past_key_values = next_decoder_cache
            else:
                hidden_states = layer_outputs

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = None
        if use_cache:
            # transformers 5.x 已移除 to_legacy_cache;本平台统一用 DynamicCache
            next_cache = next_decoder_cache

        if not return_dict:
            return tuple(
                v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None
            )

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class FirstQwen2ForCausalLM(Qwen2ForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self.model = FirstQwen2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def replace_unused_layers_with_identity(
        self,
        max_first_split_layer_index: int = None,
    ) -> None:
        if max_first_split_layer_index is None:
            return

        num_layers = len(self.model.layers)
        max_first_split_layer_index = max(0, min(max_first_split_layer_index, num_layers))

        for i in range(max_first_split_layer_index, num_layers):
            self.model.layers[i] = ExtendedIdentity()

        self.model.norm = ExtendedIdentity()
        self.lm_head = ExtendedIdentity()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        first_split_layer_index: int = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, Tuple[Tuple[torch.Tensor]]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,  # 只保持签名兼容
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        sub_sample_lengths=None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        outputs = self.model(
            input_ids=input_ids,
            first_split_layer_index=first_split_layer_index,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            sub_sample_lengths=sub_sample_lengths,
        )
        return outputs


# ======================================================================
# 第二段：SecondQwen2Model / SecondQwen2ForCausalLM
# ======================================================================


class SecondQwen2Model(Qwen2Model):
    """
    Second 段 Qwen2Model：
      - 接收上一段的中间特征（inputs_embeds），不再做词嵌入
      - 只跑 [first_split_layer_index, second_split_layer_index) 这部分 decoder layers
      - 不做最终 self.norm
    """

    def forward(
        self,
        inputs_embeds: torch.FloatTensor,
        first_split_layer_index: int = None,
        second_split_layer_index: int = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, Tuple[Tuple[torch.Tensor]]]] = None,
        input_ids: Optional[torch.Tensor] = None,  # 为兼容签名
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        sub_sample_lengths=None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        # ----------------- 参数开关 -----------------
        output_attentions = (
            output_attentions if output_attentions is not None else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        #先不用kv了， 
        #use_cache = False
        #past_key_values = None
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # ----------------- shape -----------------
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("SecondQwen2Model expects `inputs_embeds` as input.")
            batch_size, seq_length = input_ids.shape
            inputs_embeds = self.embed_tokens(input_ids)
        else:
            batch_size, seq_length, _ = inputs_embeds.shape

        hidden_states = inputs_embeds
        # 检查点， 第二段收到的 hidden stated , 接下来进入second input

        


        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        # ----------------- Cache -----------------
        # 先确定本段层范围,再算 past 长度
        _num_layers = len(self.layers)
        if first_split_layer_index is None:
            first_split_layer_index = 0
        if second_split_layer_index is None:
            second_split_layer_index = _num_layers
        first_split_layer_index = max(0, min(first_split_layer_index, _num_layers))
        second_split_layer_index = max(first_split_layer_index, min(second_split_layer_index, _num_layers))
        past_key_values_length = 0
        use_legacy_cache = False
        if use_cache:
            if past_key_values is not None:    
                use_legacy_cache = not isinstance(past_key_values, Cache)
            if use_legacy_cache and past_key_values is not None:
                print("past_key_values is changed")
                past_key_values = DynamicCache.from_legacy_cache(past_key_values)

            if past_key_values is None:
                past_key_values = DynamicCache(config=self.config)
                past_key_values_length = 0
            elif hasattr(past_key_values, "get_usable_length"):
                past_key_values_length = past_key_values.get_usable_length(seq_length)
            elif hasattr(past_key_values, "get_seq_length"):
                past_key_values_length = _max_cached_seq_len(past_key_values, first_split_layer_index, second_split_layer_index)
            elif isinstance(past_key_values, (tuple, list)):
                if len(past_key_values) == 0:
                    past_key_values_length = 0
                else:
                    kv = past_key_values[0]
                    key = kv[0]
                    if key.ndim < 4:
                        raise RuntimeError(
                            f"Unexpected KV shape: expected [B, H, S, D], got {key.shape}"
                        )
                    past_key_values_length = key.shape[-2]
            else:
                raise TypeError(
                    f"Unsupported past_key_values type: {type(past_key_values)}. "
                    f"Expected Cache or tuple(list) structure."
                )

        # ----------------- position_ids -----------------
        if position_ids is None:
            device = hidden_states.device
            position_ids = torch.arange(
                past_key_values_length,
                seq_length + past_key_values_length,
                dtype=torch.long,
                device=device,
            )
            position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
        else:
            position_ids = position_ids.view(-1, seq_length).long()

        # ----------------- attention_mask -----------------
        attn_impl = _get_attn_impl(self)

        if attn_impl in ("flash_attention_2", "flash_attention_2_packing"):
            if attention_mask is not None:
                if attention_mask.dtype != torch.long:
                    attention_mask = attention_mask if (0 in attention_mask) else None
        elif attn_impl == "sdpa" and not output_attentions:
            attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                attention_mask,
                (batch_size, seq_length),
                hidden_states,
                past_key_values_length,
            )
        else:
            attention_mask = _prepare_4d_causal_attention_mask(
                attention_mask,
                (batch_size, seq_length),
                hidden_states,
                past_key_values_length,
                sliding_window=self.config.sliding_window,
            )

        # ----------------- rotary position_embeddings -----------------
        # 第二段的position embedding
        t_rope_start = time.perf_counter()
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        t_rope_end = time.perf_counter()


        # ----------------- 层执行范围 -----------------
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache: Optional[Cache] = past_key_values if use_cache else None

        # 5.x 需要 cache_position(由 past 长度 + 新 seq 构造)
        cache_position = torch.arange(
            past_key_values_length,
            past_key_values_length + seq_length,
            dtype=torch.long,
            device=hidden_states.device,
        )

        num_layers = len(self.layers)
        if first_split_layer_index is None:
            first_split_layer_index = 0
        if second_split_layer_index is None:
            second_split_layer_index = num_layers

        first_split_layer_index = max(0, min(first_split_layer_index, num_layers))
        second_split_layer_index = max(first_split_layer_index, min(second_split_layer_index, num_layers))

        for layer_idx in range(first_split_layer_index, second_split_layer_index):
            decoder_layer = self.layers[layer_idx]


            t_layer_start = time.perf_counter()



            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    position_embeddings,
                    past_key_values,
                    sub_sample_lengths,
                    output_attentions,
                    use_cache,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    sub_sample_lengths=sub_sample_lengths,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

            # 检查点 检查 second layer 状态
            t_layer_end = time.perf_counter()

            if isinstance(layer_outputs, tuple):
                hidden_states = layer_outputs[0]
                if output_attentions and len(layer_outputs) >= 2:
                    all_self_attns += (layer_outputs[1],)
                if use_cache and len(layer_outputs) >= (3 if output_attentions else 2):
                    next_decoder_cache = layer_outputs[2] if output_attentions else layer_outputs[1]
                    past_key_values = next_decoder_cache
            else:
                hidden_states = layer_outputs

        # 第二段不做 norm
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = None
        if use_cache:
            # transformers 5.x 已移除 to_legacy_cache;本平台统一用 DynamicCache
            next_cache = next_decoder_cache

        if not return_dict:
            return tuple(
                v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None
            )
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class SecondQwen2ForCausalLM(Qwen2ForCausalLM):

    def __init__(self, config):
        super().__init__(config)
        self.model = SecondQwen2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def replace_unused_layers_with_identity(
        self,
        min_first_split_layer_index: int = None,
        max_second_split_layer_index: int = None,
    ) -> None:
        num_layers = len(self.model.layers)
        if min_first_split_layer_index is None:
            min_first_split_layer_index = 0
        if max_second_split_layer_index is None:
            max_second_split_layer_index = num_layers

        min_first_split_layer_index = max(0, min(min_first_split_layer_index, num_layers))
        max_second_split_layer_index = max(min_first_split_layer_index, min(max_second_split_layer_index, num_layers))

        for i in range(0, min_first_split_layer_index):
            self.model.layers[i] = ExtendedIdentity()
        for i in range(max_second_split_layer_index, num_layers):
            self.model.layers[i] = ExtendedIdentity()

        self.model.norm = ExtendedIdentity()
        self.lm_head = ExtendedIdentity()

    def forward(
        self,
        inputs_embeds: torch.FloatTensor = None,
        first_split_layer_index: int = None,
        second_split_layer_index: int = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, Tuple[Tuple[torch.Tensor]]]] = None,
        input_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,  # 不用于 loss
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        sub_sample_lengths=None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        outputs = self.model(
            inputs_embeds=inputs_embeds,
            first_split_layer_index=first_split_layer_index,
            second_split_layer_index=second_split_layer_index,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            input_ids=input_ids,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            sub_sample_lengths=sub_sample_lengths,
        )
        return outputs


# ======================================================================
# 第三段：ThirdQwen2Model / ThirdQwen2ForCausalLM
# ======================================================================


class ThirdQwen2Model(Qwen2Model):

    def forward(
        self,
        inputs_embeds: torch.FloatTensor,
        second_split_layer_index: int = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, Tuple[Tuple[torch.Tensor]]]] = None,
        input_ids: Optional[torch.Tensor] = None,  # 兼容签名
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        sub_sample_lengths=None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:

        # ----------------- 参数开关 -----------------
        output_attentions = (
            output_attentions if output_attentions is not None else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        #use_cache = use_cache if use_cache is not None else self.config.use_cache
        #先关上
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        past_key_values = past_key_values
  
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # ----------------- shape -----------------
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("ThirdQwen2Model expects `inputs_embeds` as input.")
            batch_size, seq_length = input_ids.shape
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds
            batch_size, seq_length, _ = hidden_states.shape


        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                )
                use_cache = False

        # ----------------- Cache -----------------
        # 先确定本段层范围,再算 past 长度
        _num_layers = len(self.layers)
        if second_split_layer_index is None:
            second_split_layer_index = 0
        second_split_layer_index = max(0, min(second_split_layer_index, _num_layers))
        past_key_values_length = 0
        use_legacy_cache = False
        if use_cache:
            use_legacy_cache = not isinstance(past_key_values, Cache)
            if use_legacy_cache and past_key_values is not None:
                past_key_values = DynamicCache.from_legacy_cache(past_key_values)

            if past_key_values is None:
                past_key_values = DynamicCache(config=self.config)
                past_key_values_length = 0
            elif hasattr(past_key_values, "get_usable_length"):
                past_key_values_length = past_key_values.get_usable_length(seq_length)
            elif hasattr(past_key_values, "get_seq_length"):
                past_key_values_length = _max_cached_seq_len(past_key_values, second_split_layer_index, None)
            elif isinstance(past_key_values, (tuple, list)):
                if len(past_key_values) == 0:
                    past_key_values_length = 0
                else:
                    kv = past_key_values[0]
                    key = kv[0]
                    if key.ndim < 4:
                        raise RuntimeError(
                            f"Unexpected KV shape: expected [B, H, S, D], got {key.shape}"
                        )
                    past_key_values_length = key.shape[-2]
            else:
                raise TypeError(
                    f"Unsupported past_key_values type: {type(past_key_values)}. "
                    f"Expected Cache or tuple(list) structure."
                )

        # ----------------- position_ids -----------------
        if position_ids is None:
            device = hidden_states.device
            position_ids = torch.arange(
                past_key_values_length,
                seq_length + past_key_values_length,
                dtype=torch.long,
                device=device,
            )
            position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
        else:
            position_ids = position_ids.view(-1, seq_length).long()

        # ----------------- attention_mask -----------------
        attn_impl = _get_attn_impl(self)

        if attn_impl in ("flash_attention_2", "flash_attention_2_packing"):
            if attention_mask is not None:
                if attention_mask.dtype != torch.long:
                    attention_mask = attention_mask if (0 in attention_mask) else None
        elif attn_impl == "sdpa" and not output_attentions:
            attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                attention_mask,
                (batch_size, seq_length),
                hidden_states,
                past_key_values_length,
            )
        else:
            attention_mask = _prepare_4d_causal_attention_mask(
                attention_mask,
                (batch_size, seq_length),
                hidden_states,
                past_key_values_length,
                sliding_window=self.config.sliding_window,
            )

        # ----------------- rotary position_embeddings -----------------

        t_rope_start = time.perf_counter()
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        t_rope_end = time.perf_counter()





        # ----------------- 层执行范围 -----------------
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache: Optional[Cache] = past_key_values if use_cache else None

        # 5.x 需要 cache_position(由 past 长度 + 新 seq 构造)
        cache_position = torch.arange(
            past_key_values_length,
            past_key_values_length + seq_length,
            dtype=torch.long,
            device=hidden_states.device,
        )

        num_layers = len(self.layers)
        if second_split_layer_index is None:
            second_split_layer_index = 0
        second_split_layer_index = max(0, min(second_split_layer_index, num_layers))

        # 对于 [0, second_split_layer_index) 视为“已经在前几段执行过”
        for _ in range(0, second_split_layer_index):
            if output_hidden_states:
                all_hidden_states += (None,)
            if output_attentions:
                all_self_attns += (None,)

        for layer_idx in range(second_split_layer_index, num_layers):
            decoder_layer = self.layers[layer_idx]
            t_layer_start = time.perf_counter()
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    position_embeddings,
                    past_key_values,
                    sub_sample_lengths,
                    output_attentions,
                    use_cache,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                    sub_sample_lengths=sub_sample_lengths,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

            t_layer_end = time.perf_counter()

            if isinstance(layer_outputs, tuple):
                hidden_states = layer_outputs[0]
                if output_attentions and len(layer_outputs) >= 2:
                    all_self_attns += (layer_outputs[1],)
                if use_cache and len(layer_outputs) >= (3 if output_attentions else 2):
                    next_decoder_cache = layer_outputs[2] if output_attentions else layer_outputs[1]
                    past_key_values = next_decoder_cache
            else:
                hidden_states = layer_outputs

        # 第三段要做最终 norm
        # 最终的norm , 检查点
        t_norm_start = time.perf_counter()
        hidden_states = self.norm(hidden_states)
        t_norm_end = time.perf_counter()



        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = None
        if use_cache:
            # transformers 5.x 已移除 to_legacy_cache;本平台统一用 DynamicCache
            next_cache = next_decoder_cache

        if not return_dict:
            return tuple(
                v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None
            )

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )



class ThirdQwen2ForCausalLM(Qwen2ForCausalLM):

    def __init__(self, config):
        super().__init__(config)
        self.model = ThirdQwen2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def replace_unused_layers_with_identity(
        self,
        min_second_split_layer_index: int = None,
    ) -> None:
        # 兜个底
        num_layers = len(self.model.layers)
        if min_second_split_layer_index is None:
            min_second_split_layer_index = 0
        min_second_split_layer_index = max(0, min(min_second_split_layer_index, num_layers))

        for i in range(0, min_second_split_layer_index):
            self.model.layers[i] = ExtendedIdentity()

    def forward(
        self,
        inputs_embeds: torch.FloatTensor = None,
        second_split_layer_index: int = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, Tuple[Tuple[torch.Tensor]]]] = None,
        input_ids: Optional[torch.Tensor] = None,  # 兼容签名，通常不用
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        sub_sample_lengths=None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        # 关键：先把 return_dict 规范化，而不是直接拿 None 去 if not return_dict
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # ----------------- 先跑第三段 Transformer -----------------
        outputs: BaseModelOutputWithPast = self.model(
            inputs_embeds=inputs_embeds,
            second_split_layer_index=second_split_layer_index,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            input_ids=input_ids,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            # 单纯为了样式统一
            return_dict=return_dict,
            sub_sample_lengths=sub_sample_lengths,
        )

        hidden_states = outputs.last_hidden_state
        
       
        t_lm_start = time.perf_counter()
        logits = self.lm_head(hidden_states)
        logits = logits.float()
        t_lm_end = time.perf_counter()



        loss = None
        if labels is not None:
            # 和官方 Qwen2ForCausalLM 保持一致：shift one token
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits, outputs.past_key_values, outputs.hidden_states, outputs.attentions)
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


