# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Small-batch mHC post, collapse and RMSNorm for gfx938."""

import torch
import triton
import triton.language as tl


@triton.jit
def _post_combine_rmsnorm(
    Y, Residual, Post, Mix, Pre, Weight, Updated, Normalized,
    post_stride: tl.constexpr, mix_stride: tl.constexpr, pre_stride: tl.constexpr,
    eps: tl.constexpr, hidden: tl.constexpr, block: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    valid = col < hidden
    output_offset = row * hidden + col
    residual_offset = row * 4 * hidden + col
    values = tl.load(Y + output_offset, valid, 0).to(tl.float32)
    combined = tl.full((block,), 0.0, tl.float32)
    for output_stream in tl.static_range(4):
        multiplier = tl.load(Post + row * post_stride + output_stream)
        updated = multiplier * values
        for input_stream in tl.static_range(4):
            previous = tl.load(
                Residual + residual_offset + input_stream * hidden, valid, 0,
            ).to(tl.float32)
            coefficient = tl.load(Mix + row * mix_stride + input_stream * 4 + output_stream)
            updated = tl.fma(coefficient, previous, updated)
        # AITER's gfx938 mHC post stores BF16 by truncating the FP32 result.
        rounded = updated.to(tl.bfloat16, fp_downcast_rounding="rtz")
        tl.store(Updated + residual_offset + output_stream * hidden, rounded, valid)
        coefficient = tl.load(Pre + row * pre_stride + output_stream)
        combined = tl.fma(coefficient, rounded.to(tl.float32), combined)

    rounded_combined = combined.to(tl.bfloat16).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(rounded_combined * rounded_combined, 0) / hidden + eps)
    weight = tl.load(Weight + col, valid, 0).to(tl.float32)
    tl.store(Normalized + output_offset, rounded_combined * inverse * weight, valid)


def post_combine_rmsnorm(y, residual, post, mix, pre, weight, eps):
    updated = torch.empty_like(residual)
    normalized = torch.empty_like(y)
    rows, hidden = y.shape
    _post_combine_rmsnorm[(rows,)](
        y, residual, post, mix, pre, weight, updated, normalized,
        post.stride(0), mix.stride(0), pre.stride(0), eps, hidden,
        triton.next_power_of_2(hidden), num_warps=4,
    )
    return updated, normalized
