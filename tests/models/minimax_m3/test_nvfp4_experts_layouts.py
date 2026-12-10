# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compressed-tensors and ModelOpt NVFP4 MoE checkpoints reach the AITER HIP
kernels with the same decode multiplier: one stores the encode scale, the other
its reciprocal, and both must dequantize to the same weights."""

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    dequantize_nvfp4_moe_weights,
)
from vllm.models.minimax_m3.amd.nvfp4_experts import (
    _HIP_METHODS,
    _LAYOUTS,
    nvfp4_moe_tensors,
)

E, N, K = 2, 64, 128  # experts, w13 rows (2 x intermediate), hidden


def _experts(layout: str, codes13, scale13, codes2, scale2, mult13, mult2):
    lo = _LAYOUTS[layout]
    g13 = 1.0 / mult13 if lo.invert_global else mult13
    g2 = 1.0 / mult2 if lo.invert_global else mult2
    layer = torch.nn.Module()
    tensors = {"w13": (codes13, scale13, g13), "w2": (codes2, scale2, g2)}
    for w, ts in tensors.items():
        for name, t in zip((lo.codes, lo.scale, lo.global_scale), ts):
            layer.register_parameter(
                f"{w}_{name}", torch.nn.Parameter(t, requires_grad=False)
            )
    return layer


@pytest.fixture
def nvfp4_weights():
    g = torch.Generator().manual_seed(0)
    codes13 = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, generator=g)
    codes2 = torch.randint(0, 256, (E, K, N // 4), dtype=torch.uint8, generator=g)
    scale13 = (torch.rand(E, N, K // 16, generator=g) + 0.5).to(torch.float8_e4m3fn)
    scale2 = (torch.rand(E, K, N // 32, generator=g) + 0.5).to(torch.float8_e4m3fn)
    # Powers of two so the reciprocal of the encode scale is exact.
    mult13 = torch.tensor([[2.0**-3, 2.0**-3], [2.0**-5, 2.0**-5]])
    mult2 = torch.tensor([2.0**-4, 2.0**-6])
    return codes13, scale13, codes2, scale2, mult13, mult2


def _dequantized(layer, layout: str):
    lo = _LAYOUTS[layout]
    params = [
        getattr(layer, f"{w}_{name}")
        for w in ("w13", "w2")
        for name in (lo.codes, lo.scale, lo.global_scale)
    ]
    return list(
        dequantize_nvfp4_moe_weights(
            *params, torch.float32, invert_global_scales=lo.invert_global
        )
    )


def test_layouts_give_the_same_decode_multiplier_and_weights(nvfp4_weights):
    ct = _experts("compressed-tensors", *nvfp4_weights)
    mo = _experts("modelopt", *nvfp4_weights)
    for a, b in zip(
        nvfp4_moe_tensors(ct, "compressed-tensors"), nvfp4_moe_tensors(mo, "modelopt")
    ):
        assert torch.equal(a.float(), b.float())
    ct_deq = _dequantized(ct, "compressed-tensors")
    mo_deq = _dequantized(mo, "modelopt")
    for (_, ct13, ct2), (_, mo13, mo2) in zip(ct_deq, mo_deq):
        assert torch.equal(ct13, mo13)
        assert torch.equal(ct2, mo2)


@pytest.mark.parametrize("base", list(_HIP_METHODS))
def test_checkpoint_method_can_be_swapped_to_hip_method(base):
    # keep_nvfp4_experts swaps __class__ on the live quant method object.
    method = object.__new__(base)
    method.__class__ = _HIP_METHODS[base]
    assert isinstance(method, base)
