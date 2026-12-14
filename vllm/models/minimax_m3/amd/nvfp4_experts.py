# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 routed experts of MiniMax-M3 checkpoints on the AITER HIP kernels.

MiniMax-M3.1 ships compressed-tensors NVFP4 experts (`moe_quant_algo: NVFP4`);
ModelOpt checkpoints (e.g. `MIXED_PRECISION` with NVFP4 experts) store the same
packed codes and E4M3 block-16 scales plus a decode multiplier. Without
`--quantization-config.moe`, gfx950 feeds the checkpoint NVFP4 weights to
`aiter.ops.moe_nvfp4` for every T; no modular kernel, so SP prefill is off.
`--quantization-config.moe mxfp4|mxfp8` re-quantizes them online instead.

The kernels return the unscaled routed sum (the runner applies the routed
scaling) and hard-code SwiGLU-OAI with alpha 1.702, beta 1 and limit 7.
"""

from typing import NamedTuple

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
    CompressedTensorsW4A4Nvfp4MoEMethod,
)
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE
from vllm.platforms.rocm import on_gfx950

logger = init_logger(__name__)

_SWIGLU_ALPHA = 1.702
_SWIGLU_BETA = 1.0
_SWIGLU_LIMIT = 7.0


class _Layout(NamedTuple):
    """Checkpoint parameter suffixes of an NVFP4 MoE method."""

    codes: str
    scale: str
    global_scale: str
    input_scale: str
    # Compressed-tensors stores the encode scale (dequant = q * s / g); ModelOpt
    # stores the decode multiplier (dequant = q * s * g).
    invert_global: bool


_LAYOUTS = {
    "compressed-tensors": _Layout(
        codes="weight_packed",
        scale="weight_scale",
        global_scale="weight_global_scale",
        input_scale="input_global_scale",
        invert_global=True,
    ),
    "modelopt": _Layout(
        codes="weight",
        scale="weight_scale",
        global_scale="weight_scale_2",
        input_scale="input_scale",
        invert_global=False,
    ),
}


def nvfp4_moe_tensors(layer, layout: str) -> tuple[torch.Tensor, ...]:
    """(w13 codes, w13 scales, w2 codes, w2 scales, w13 multiplier, w2
    multiplier) of `layer`, with dequant = code * scale * multiplier."""
    lo = _LAYOUTS[layout]

    def param(w: str, name: str) -> torch.Tensor:
        return getattr(layer, f"{w}_{name}").data

    def multiplier(w: str) -> torch.Tensor:
        g = param(w, lo.global_scale).float()
        return 1.0 / g if lo.invert_global else g

    return (
        param("w13", lo.codes),
        param("w13", lo.scale),
        param("w2", lo.codes),
        param("w2", lo.scale),
        multiplier("w13"),
        multiplier("w2"),
    )


def nvfp4_moe_supported() -> bool:
    if not on_gfx950():
        return False
    try:
        import aiter.ops.moe_nvfp4  # noqa: F401
    except ImportError:
        return False
    return True


def _check_layer(layer) -> None:
    cfg = layer.moe_config
    if cfg.moe_parallel_config.use_ep:
        raise NotImplementedError("MiniMax-M3 NVFP4 HIP MoE: EP is unsupported")
    if layer.expert_map_manager.num_fused_shared_experts:
        raise NotImplementedError(
            "MiniMax-M3 NVFP4 HIP MoE: fused shared experts are unsupported"
        )
    if (
        cfg.hidden_dim != cfg.hidden_dim_unpadded
        or cfg.intermediate_size_per_partition
        != cfg.intermediate_size_per_partition_unpadded
    ):
        raise NotImplementedError("MiniMax-M3 NVFP4 HIP MoE: padded MoE sizes")
    if (
        layer.activation != MoEActivation.SWIGLUOAI_UNINTERLEAVE
        or layer.swiglu_alpha != _SWIGLU_ALPHA
        or layer.swiglu_limit != _SWIGLU_LIMIT
        or layer.swiglu_beta not in (None, _SWIGLU_BETA)
        or layer.apply_router_weight_on_input
    ):
        raise NotImplementedError(
            f"MiniMax-M3 NVFP4 HIP MoE: needs SwiGLU-OAI (alpha {_SWIGLU_ALPHA}, beta "
            f"{_SWIGLU_BETA}, limit {_SWIGLU_LIMIT}) and router weights on the output"
        )


class _NvFp4HipMoEMixin:
    """Checkpoint NVFP4 experts on `aiter.ops.moe_nvfp4` (methods copied into
    single-inheritance subclasses by `_hip_method`)."""

    nvfp4_weights = None
    _layout: str

    @property
    def is_monolithic(self) -> bool:
        return False

    @property
    def mk_can_overlap_shared_experts(self) -> bool:
        return False

    def get_fused_moe_quant_config(self, layer):
        return FUSED_MOE_UNQUANTIZED_CONFIG

    def process_weights_after_loading(self, layer) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        from aiter.ops.moe_nvfp4 import NvFp4MoeWeights

        _check_layer(layer)
        self.nvfp4_weights = NvFp4MoeWeights(*nvfp4_moe_tensors(layer, self._layout))
        # NvFp4MoeWeights holds shuffled copies.
        for w in ("w13", "w2"):
            for name in _LAYOUTS[self._layout][:4]:
                if hasattr(layer, f"{w}_{name}"):
                    delattr(layer, f"{w}_{name}")
        self.moe_quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
        layer._already_called_process_weights_after_loading = True

    def apply(
        self,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input,
    ) -> torch.Tensor:
        from aiter.ops.moe_nvfp4 import moe_nvfp4

        return moe_nvfp4(self.nvfp4_weights, x, topk_ids, topk_weights)


def _hip_method(base, layout: str) -> type:
    # Single inheritance: keep_nvfp4_experts swaps __class__ on a live object,
    # which a second base class would reject (different object layout).
    attrs = {k: v for k, v in vars(_NvFp4HipMoEMixin).items() if not k.startswith("__")}
    return type(f"MiniMaxM3{base.__name__}Hip", (base,), {**attrs, "_layout": layout})


MiniMaxM3NvFp4HipMoEMethod = _hip_method(
    CompressedTensorsW4A4Nvfp4MoEMethod, "compressed-tensors"
)
MiniMaxM3ModelOptNvFp4HipMoEMethod = _hip_method(ModelOptNvFp4FusedMoE, "modelopt")


_HIP_METHODS = {
    CompressedTensorsW4A4Nvfp4MoEMethod: MiniMaxM3NvFp4HipMoEMethod,
    ModelOptNvFp4FusedMoE: MiniMaxM3ModelOptNvFp4HipMoEMethod,
}


def is_checkpoint_nvfp4_moe(experts) -> bool:
    return type(experts.routed_experts.quant_method) in _HIP_METHODS


def keep_nvfp4_experts(experts) -> None:
    """Route `experts` (a `FusedMoEFactory` runner with checkpoint NVFP4
    experts) through the HIP kernels. Call before weight loading."""
    qm = experts.routed_experts.quant_method
    if type(qm) not in _HIP_METHODS:
        raise ValueError(f"MiniMax-M3 NVFP4 HIP MoE: unexpected {type(qm).__name__}")
    if getattr(qm, "csf_scales", False):
        raise NotImplementedError("MiniMax-M3 NVFP4 HIP MoE: CSF-compressed scales")
    qm.__class__ = _HIP_METHODS[type(qm)]
    logger.info_once(
        "MiniMax-M3 NVFP4 routed experts: AITER moe_nvfp4 for every T. Prefill "
        "(large T) may be slower than with --quantization-config.moe mxfp4"
    )


class NvFp4GlueMoe:
    """The MiniMax-M3 glue's routed-MoE interface (`glue.aiter_moe.AiterMoe`)
    on checkpoint NVFP4 experts: the glue's fused decode step hands in its
    normed bf16 rows and top-k (routed scaling already in the weights), and
    `aiter.ops.moe_nvfp4` sorts and runs both stages itself. The shared expert
    stays separate (the NVFP4 stages take no extra dense expert); SP prefill
    all-gathers the normed bf16 rows (`sp_input`) and runs `run_bf16`."""

    # SP prefill all-gathers the normed bf16 rows (no prequantized FP4 input)
    sp_input = "bf16"

    def __init__(self, quant_method, topk: int) -> None:
        self.qm = quant_method
        self.topk = topk

    @classmethod
    def from_moe_module(cls, moe) -> "NvFp4GlueMoe":
        qm = moe.experts.routed_experts.quant_method
        if getattr(qm, "nvfp4_weights", None) is None:
            raise ValueError("NVFP4 HIP experts without weights")
        return cls(qm, moe.experts.routed_experts.moe_config.experts_per_token)

    def metadata(self, m: int, exact: bool = False):
        return None, torch.bfloat16

    def describe(self, m: int, exact: bool = False) -> str:
        return f"M={m} AITER moe_nvfp4 (W4A16, own sort)"

    def decode_refusal(self, m: int, exact: bool = False) -> str | None:
        return None

    def sp_refusal(self, m: int) -> str | None:
        import os

        if os.environ.get("VLLM_MINIMAX_NVFP4_GLUE_SP", "1") != "1":
            return "VLLM_MINIMAX_NVFP4_GLUE_SP=0"
        return None

    def scatter_deferrable(self, m: int) -> bool:
        return False

    def run_sorted(
        self,
        md,
        q_dtype_a,
        hidden,
        sorted7,
        ids,
        w,
        a1=None,
        a1_scale=None,
        shared=None,
        scatter=None,
    ) -> torch.Tensor:
        from aiter.ops.moe_nvfp4 import moe_nvfp4

        if shared is not None or scatter is not None or a1 is not None:
            raise ValueError(
                "NVFP4 glue MoE: no fused shared expert / scatter / FP4 rows"
            )
        return moe_nvfp4(self.qm.nvfp4_weights, hidden, ids, w)

    def run_prequant(self, *args, **kwargs):
        raise ValueError("NVFP4 glue MoE: SP prefill takes bf16 rows (run_bf16)")

    def run_bf16(self, x, ids, w) -> torch.Tensor:
        """SP prefill: all-gathered normed bf16 rows [S, H] and top-k with the
        routed scale folded in -> the routed partial [S, H]."""
        from aiter.ops.moe_nvfp4 import moe_nvfp4

        return moe_nvfp4(self.qm.nvfp4_weights, x, ids, w)
