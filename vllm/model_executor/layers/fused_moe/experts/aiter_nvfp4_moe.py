# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 weights x BF16/FP16 activations MoE on gfx950 (`aiter.ops.moe_nvfp4`).

The kernel decodes the E2M1 codes with their E4M3 block scales in registers and
runs FP16 MFMAs with FP32 accumulation, so the checkpoint weights are used
exactly, without requantization to another format.
"""

from importlib.util import find_spec

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4Static,
)
from vllm.platforms import current_platform

# The SwiGLU-OAI constants the kernel's activation epilogue is built with.
_SWIGLU_ALPHA, _SWIGLU_BETA, _SWIGLU_LIMIT = 1.702, 1.0, 7.0


def aiter_nvfp4_moe_shape_reason(hidden_dim: int, intermediate: int) -> str | None:
    """Why `aiter.ops.moe_nvfp4` has no kernels for this shape, or None."""
    if hidden_dim % 256:
        return f"hidden size {hidden_dim} (needs a multiple of 256)"
    if intermediate % 128 or (intermediate // 128 % 2 and intermediate != 384):
        return (
            f"intermediate size per partition {intermediate} (needs an even "
            "multiple of 128, or 384)"
        )
    return None


def shuffle_nvfp4_moe_weights(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weights and E4M3 block scales in the `aiter.ops.moe_nvfp4` layout."""
    from aiter.ops.shuffle import shuffle_scale_nvfp4_moe, shuffle_weight

    return (
        shuffle_weight(w13.view(torch.uint8), (16, 32)),
        shuffle_scale_nvfp4_moe(w13_scale),
        shuffle_weight(w2.view(torch.uint8), (16, 32)),
        shuffle_scale_nvfp4_moe(w2_scale),
    )


class AiterNvFp4Experts(mk.FusedMoEExpertsModular):
    """`g1_alphas` are the [E, 2] gate / up and `g2_alphas` the [E] down
    global-scale multipliers (dequantized weight = code x block scale x alpha)."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from aiter.ops.moe_nvfp4 import NvFp4MoeWeights

        assert self.quant_config.g1_alphas is not None
        assert self.quant_config.g2_alphas is not None
        # Wraps the layer tensors (no copy).
        self.weights = NvFp4MoeWeights(
            layer.w13_weight,
            self.quant_config.w1_scale,
            layer.w2_weight,
            self.quant_config.w2_scale,
            self.quant_config.g1_alphas,
            self.quant_config.g2_alphas,
            shuffled=True,
        )

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        swiglu = (
            moe_config.swiglu_alpha,
            moe_config.swiglu_beta,
            moe_config.swiglu_limit,
        )
        if swiglu != (_SWIGLU_ALPHA, _SWIGLU_BETA, _SWIGLU_LIMIT):
            return False, (
                f"kernel does not support SwiGLU (alpha, beta, limit)={swiglu}"
            )
        if moe_config.has_bias:
            return False, "kernel does not support bias"
        if moe_config.is_fused_shared_expert_requested:
            return False, "kernel does not support fused shared experts"
        reason = aiter_nvfp4_moe_shape_reason(
            moe_config.hidden_dim, moe_config.intermediate_size_per_partition
        )
        if reason is not None:
            return False, f"kernel does not support {reason}"
        return mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    @staticmethod
    def _supports_current_device() -> bool:
        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_gfx950

        return (
            on_gfx950()
            and rocm_aiter_ops.is_fused_moe_enabled()
            and find_spec("aiter.ops.moe_nvfp4") is not None
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> QuantKey | None:
        return None

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key == kNvfp4Static and activation_key is None

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        # Gate rows first in w13.
        return activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not moe_parallel_config.use_ep

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return (0,), (0,), (M, K)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        from aiter.ops.moe_nvfp4 import moe_nvfp4

        assert not apply_router_weight_on_input
        moe_nvfp4(self.weights, hidden_states, topk_ids, topk_weights, out=output)
