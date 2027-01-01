"""Fused interleaved->NeoX RoPE + tail copy for Ling CSA indexer queries/keys.
Replaces 4 kernels (transpose-copy, empty_like, rope, cat) with 1 Triton launch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _ling_csa_rotary_kernel(
    X,
    POS,
    COS_SIN,
    OUT,
    stride_xr,
    stride_xh,
    stride_or,
    stride_oh,
    HEADS,
    HALF_R: tl.constexpr,   # 32 (rotary_dim = 64)
    TAIL_D: tl.constexpr,   # 64 (128 - 64)
):
    row = tl.program_id(0)
    h = tl.program_id(1)
    pos = tl.load(POS + row).to(tl.int64)
    offs = tl.arange(0, HALF_R)
    cos = tl.load(COS_SIN + pos * (2 * HALF_R) + offs).to(tl.float32)
    sin = tl.load(COS_SIN + pos * (2 * HALF_R) + HALF_R + offs).to(tl.float32)

    base_x = X + row * stride_xr + h * stride_xh
    base_o = OUT + row * stride_or + h * stride_oh

    # Interleaved input (2*i, 2*i+1) -> NeoX output (i, i + HALF_R)
    x0 = tl.load(base_x + 2 * offs).to(tl.float32)
    x1 = tl.load(base_x + 2 * offs + 1).to(tl.float32)
    tl.store(base_o + offs, (x0 * cos - x1 * sin).to(tl.bfloat16))
    tl.store(base_o + HALF_R + offs, (x1 * cos + x0 * sin).to(tl.bfloat16))

    # Copy tail [2*HALF_R : 2*HALF_R + TAIL_D]
    t_offs = tl.arange(0, TAIL_D)
    tail = tl.load(base_x + 2 * HALF_R + t_offs)
    tl.store(base_o + 2 * HALF_R + t_offs, tail)


def try_ling_csa_rotary_fused(x, positions, cos_sin_cache, rotary_dim: int, input_layout: str):
    if (
        input_layout != "interleaved"
        or rotary_dim != 64
        or x.shape[-1] != 128
        or x.dtype != torch.bfloat16
        or positions.ndim != 1
        or positions.shape[0] != x.shape[0]
        or cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.shape[1] != 64
        or x.ndim not in (2, 3)
        or x.shape[0] == 0
    ):
        return None
    if x.ndim == 2:
        rows, heads = x.shape[0], 1
        sxr, sxh = x.stride(0), 0
        out = torch.empty_like(x)
        sor, soh = out.stride(0), 0
    else:
        rows, heads = x.shape[0], x.shape[1]
        sxr, sxh = x.stride(0), x.stride(1)
        out = torch.empty_like(x)
        sor, soh = out.stride(0), out.stride(1)
    _ling_csa_rotary_kernel[(rows, heads)](
        x, positions, cos_sin_cache, out,
        sxr, sxh, sor, soh, heads,
        HALF_R=32, TAIL_D=64, num_warps=2,
    )
    return out
