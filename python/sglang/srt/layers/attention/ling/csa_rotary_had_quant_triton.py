"""Fused interleaved->NeoX RoPE (1D or 3-axis mRoPE) + tail copy + 128-pt Walsh-Hadamard + per-128 FP8 quant
for Ling CSA indexer queries/keys.
Replaces 3 kernels (LingCSARotary + fast_hadamard_transform + act_quant) with 1 Triton launch!
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _ling_csa_rotary_had_quant_kernel(
    X,
    POS,
    COS_SIN,
    OUT_Q,
    OUT_S,
    stride_xr,
    stride_xh,
    stride_qr,
    stride_qh,
    stride_sr,
    stride_sh,
    stride_pa,
    stride_pr,
    HEADS,
    ROUND_SCALE_UE8M0: tl.constexpr,
    IS_MROPE: tl.constexpr,
    MROPE_S0: tl.constexpr,
    MROPE_S1: tl.constexpr,
    MROPE_INTERLEAVED: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.program_id(1)
    o32 = tl.arange(0, 32)
    o64 = tl.arange(0, 64)

    if IS_MROPE:
        p0 = tl.load(POS + 0 * stride_pa + row * stride_pr).to(tl.int64)
        p1 = tl.load(POS + 1 * stride_pa + row * stride_pr).to(tl.int64)
        p2 = tl.load(POS + 2 * stride_pa + row * stride_pr).to(tl.int64)
        if MROPE_INTERLEAVED:
            # 3-way interleaved: 0,1,2,0,1,2... up to 3*S2, then axis 0/1
            mod3 = o32 % 3
            pos_vec = tl.where(
                (mod3 == 1) & (o32 < MROPE_S1 * 3), p1,
                tl.where((mod3 == 2) & (o32 < (32 - MROPE_S0 - MROPE_S1) * 3), p2, p0),
            )
        else:
            pos_vec = tl.where(o32 < MROPE_S0, p0, tl.where(o32 < MROPE_S0 + MROPE_S1, p1, p2))
        cos = tl.load(COS_SIN + pos_vec * 64 + o32).to(tl.float32)
        sin = tl.load(COS_SIN + pos_vec * 64 + 32 + o32).to(tl.float32)
    else:
        pos = tl.load(POS + row * stride_pr).to(tl.int64)
        cos = tl.load(COS_SIN + pos * 64 + o32).to(tl.float32)
        sin = tl.load(COS_SIN + pos * 64 + 32 + o32).to(tl.float32)

    base_x = X + row * stride_xr + h * stride_xh
    x0 = tl.load(base_x + 2 * o32).to(tl.float32)
    x1 = tl.load(base_x + 2 * o32 + 1).to(tl.float32)
    y0 = (x0 * cos - x1 * sin).to(tl.bfloat16).to(tl.float32)
    y1 = (x1 * cos + x0 * sin).to(tl.bfloat16).to(tl.float32)
    tail = tl.load(base_x + 64 + o64).to(tl.bfloat16).to(tl.float32)

    rot64 = tl.reshape(tl.trans(tl.join(y0, y1), (1, 0)), (64,))
    v = tl.reshape(tl.trans(tl.join(rot64, tail), (1, 0)), (128,))

    # Exact 128-point Walsh-Hadamard Transform (7 butterfly stages in registers)
    a, b = tl.split(tl.trans(tl.reshape(v, (2, 64)), (1, 0)))
    v = tl.reshape(tl.trans(tl.join(a + b, a - b), (1, 0)), (128,))
    a, b = tl.split(tl.trans(tl.reshape(v, (2, 2, 32)), (0, 2, 1)))
    v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (128,))
    a, b = tl.split(tl.trans(tl.reshape(v, (4, 2, 16)), (0, 2, 1)))
    v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (128,))
    a, b = tl.split(tl.trans(tl.reshape(v, (8, 2, 8)), (0, 2, 1)))
    v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (128,))
    a, b = tl.split(tl.trans(tl.reshape(v, (16, 2, 4)), (0, 2, 1)))
    v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (128,))
    a, b = tl.split(tl.trans(tl.reshape(v, (32, 2, 2)), (0, 2, 1)))
    v = tl.reshape(tl.trans(tl.join(a + b, a - b), (0, 2, 1)), (128,))
    a, b = tl.split(tl.reshape(v, (64, 2)))
    v = tl.reshape(tl.join(a + b, a - b), (128,))

    v = (v * (128.0 ** -0.5)).to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(v), axis=0), 1e-4)
    scale = amax / 448.0
    if ROUND_SCALE_UE8M0:
        scale = tl.exp2(tl.ceil(tl.log2(scale)))
    q = (v / scale).to(tl.float8e4nv)

    o128 = tl.arange(0, 128)
    tl.store(OUT_Q + row * stride_qr + h * stride_qh + o128, q)
    tl.store(OUT_S + row * stride_sr + h * stride_sh, scale)


def try_ling_csa_rotary_had_quant(
    x: torch.Tensor,
    positions: torch.Tensor,
    rotary_emb,
    rotary_dim: int,
    input_layout: str,
    scale_fmt: str | None = None,
):
    cos_sin_cache = getattr(rotary_emb, "cos_sin_cache", None)
    if (
        cos_sin_cache is None
        or input_layout != "interleaved"
        or rotary_dim != 64
        or x.shape[-1] != 128
        or x.dtype != torch.bfloat16
        or cos_sin_cache.dtype != torch.float32
        or cos_sin_cache.shape[1] != 64
        or x.ndim not in (2, 3)
        or x.shape[0] == 0
        or scale_fmt not in (None, "ue8m0")
    ):
        return None
    if positions.ndim == 1 and positions.shape[0] == x.shape[0]:
        is_mrope = False
        s0, s1, m_itlv = 0, 0, False
        stride_pa, stride_pr = 0, positions.stride(0)
    elif positions.ndim == 2 and positions.shape in ((3, x.shape[0]), (x.shape[0], 3)):
        ms = getattr(rotary_emb, "mrope_section", None)
        if ms is None or len(ms) != 3 or sum(ms) != 32:
            return None
        is_mrope = True
        s0, s1 = int(ms[0]), int(ms[1])
        m_itlv = bool(getattr(rotary_emb, "mrope_interleaved", False))
        if positions.shape[0] == 3:
            stride_pa, stride_pr = positions.stride(0), positions.stride(1)
        else:
            stride_pa, stride_pr = positions.stride(1), positions.stride(0)
    else:
        return None

    squeeze = x.ndim == 2
    x3 = x.unsqueeze(1) if squeeze else x
    rows, heads, _ = x3.shape
    out_q = torch.empty((rows, heads, 128), dtype=torch.float8_e4m3fn, device=x.device)
    out_s = torch.empty((rows, heads, 1), dtype=torch.float32, device=x.device)
    _ling_csa_rotary_had_quant_kernel[(rows, heads)](
        x3, positions, cos_sin_cache, out_q, out_s,
        x3.stride(0), x3.stride(1),
        out_q.stride(0), out_q.stride(1),
        out_s.stride(0), out_s.stride(1),
        stride_pa, stride_pr,
        heads,
        ROUND_SCALE_UE8M0=(scale_fmt == "ue8m0"),
        IS_MROPE=is_mrope,
        MROPE_S0=s0,
        MROPE_S1=s1,
        MROPE_INTERLEAVED=m_itlv,
        num_warps=2,
    )
    if squeeze:
        return out_q.squeeze(1), out_s.squeeze(1)
    return out_q, out_s
