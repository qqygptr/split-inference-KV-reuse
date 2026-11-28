import io
import random
from typing import List, Union
import gc

import numpy as np
import torch
from peft import PeftModel

from src.split_models import (
    FirstQwen2ForCausalLM,
    SecondQwen2ForCausalLM,
    ThirdQwen2ForCausalLM,
)

from src.utils import SplitComputingConfig, LlmConfig


class Base:
    def __init__(
        self,
        split_computing_config: SplitComputingConfig,
        llm_config: LlmConfig,
    ) -> None:
        self.split_computing_config = split_computing_config

        # first / second split layer index 的整理：去重 + 排序
        self.first_split_layer_indices = sorted(list(set(split_computing_config.first_split_layer_indices)))
        self.second_split_layer_indices = sorted(list(set(split_computing_config.second_split_layer_indices)))

        self.min_first_split_layer_index = min(self.first_split_layer_indices)
        self.max_first_split_layer_index = max(self.first_split_layer_indices)

        self.min_second_split_layer_index = min(self.second_split_layer_indices)
        self.max_second_split_layer_index = max(self.second_split_layer_indices)

        self.num_first_split_layer_indices = len(self.first_split_layer_indices)
        self.num_second_split_layer_indices = len(self.second_split_layer_indices)

        self.llm_config = llm_config

        # 合法性检查：切分点必须在 [0, num_decoder_layers] 范围内
        assert 0 <= self.min_first_split_layer_index
        assert self.max_first_split_layer_index <= self.llm_config.num_decoder_layers

        assert 0 <= self.min_second_split_layer_index
        assert self.max_second_split_layer_index <= self.llm_config.num_decoder_layers

        if split_computing_config.is_max_first_less_than_min_second:
            assert self.max_first_split_layer_index <= self.min_second_split_layer_index

        self.do_replace_unused_layers_with_identity = split_computing_config.do_replace_unused_layers_with_identity

        self.device = split_computing_config.device
        self.dtype = torch.float if split_computing_config.device == "cpu" else torch.half

        self.random_seed = self.split_computing_config.random_seed
        self.rng = np.random.default_rng(self.split_computing_config.random_seed)

        if "cuda" in self.device:
            assert torch.cuda.is_available()
        elif self.device == "mps":
            assert torch.backends.mps.is_available()

    def load_model(
        self,
        position: str,
    ) -> Union[FirstQwen2ForCausalLM, SecondQwen2ForCausalLM, ThirdQwen2ForCausalLM, PeftModel]:
        assert position in ["first", "second", "third"]

        if position == "first":
            position_model = FirstQwen2ForCausalLM
        elif position == "second":
            position_model = SecondQwen2ForCausalLM
        elif position == "third":
            position_model = ThirdQwen2ForCausalLM

        if self.device == "cuda":
            model = position_model.from_pretrained(
                self.llm_config.base_model,
                torch_dtype=self.dtype,
                device_map={"": self.device},
            )
            if self.llm_config.lora_weights is not None:
                model = PeftModel.from_pretrained(
                    model,
                    self.llm_config.lora_weights,
                    torch_dtype=self.dtype,
                    device_map={"": self.device},
                )
        elif self.device == "mps":
            model = position_model.from_pretrained(
                self.llm_config.base_model,
                device_map={"": self.device},
                torch_dtype=self.dtype,
            )
            if self.llm_config.lora_weights is not None:
                model = PeftModel.from_pretrained(
                    model,
                    self.llm_config.lora_weights,
                    device_map={"": self.device},
                    torch_dtype=self.dtype,
                )
        else:
            model = position_model.from_pretrained(
                self.llm_config.base_model,
                device_map={"": self.device},
                low_cpu_mem_usage=True,
            )
            if self.llm_config.lora_weights is not None:
                model = PeftModel.from_pretrained(
                    model,
                    self.llm_config.lora_weights,
                    device_map={"": self.device},
                )

        model.tie_weights()

        model.config.pad_token_id = 0  # unk
        model.config.bos_token_id = 1
        model.config.eos_token_id = 2

        model.eval()


        # 如果配置要求，把不参与本段计算的层替换成 Identity
        if self.do_replace_unused_layers_with_identity:
            if position == "first":
                # 第一段：屏蔽 first_split_layer_indices 之后的层
                model.replace_unused_layers_with_identity(
                    max_first_split_layer_index=self.max_first_split_layer_index,
                )
            elif position == "second":
                # 第二段：只保留 [min_first, max_second] 的中间范围
                model.replace_unused_layers_with_identity(
                    min_first_split_layer_index=self.min_first_split_layer_index,
                    max_second_split_layer_index=self.max_second_split_layer_index,
                )
            elif position == "third":
                # 第三段：屏蔽 second_split_layer 之前的层
                model.replace_unused_layers_with_identity(
                    min_second_split_layer_index=self.min_second_split_layer_index,
                )

        return model

    def free_memory(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def fix_seed(self):
        # Python random
        random.seed(self.random_seed)
        # Numpy
        np.random.seed(self.random_seed)
        # Pytorch
        torch.manual_seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.random_seed)
        # 一些确定性开关
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)

