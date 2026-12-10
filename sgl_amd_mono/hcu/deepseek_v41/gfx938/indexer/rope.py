# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Use the portable RoPE/FP4 kernel for gfx938 index queries and keys."""

import torch

from ....common.device import is_gfx938
from ....common.lightop import log_dispatch


def indexer_rope(original, x, freqs, rope_dim, *, compressed_kv=False, positions=None):
    if (
        positions is None
        and not compressed_kv
        and x.ndim in (2, 3)
        and x.shape[-1] == 128
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and rope_dim == 64
        and freqs.device == x.device
        and freqs.dtype == torch.complex64
        and freqs.shape == (x.shape[0], 32)
        and is_gfx938(x.device)
    ):
        from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import rope_tail_fake_quant_fp4

        result = rope_tail_fake_quant_fp4(x, freqs, rope_dim)
        log_dispatch("K2i", "indexer_rope_fake_quant_fp4", x.device.index)
        return result
    return original(x, freqs, rope_dim, compressed_kv=compressed_kv, positions=positions)
