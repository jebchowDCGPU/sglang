"""Fast gfx950 FP32 router matvec (E=512, K=4096, M<=8) and direct EP block_size=16 sort+append+zero (M<=7)."""

from __future__ import annotations

import ctypes
import logging
import os

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.hipcc import (
    HipKernel,
    build_gfx950_module,
    check_hip,
    hip_lib,
)

logger = logging.getLogger(__name__)
_SRC = os.path.join(os.path.dirname(__file__), "ling_router_gfx950.hip")
_mod = None
_k_router = None
_k_sort = None
_disabled = False
_PREQUANT_A1 = None
# Set by topk.py when it defers shared-expert append to ling_sort9_zero_m16.
# Cleared by aiter.py, which MUST append via fused_append_shared_experts if
# the custom sorting kernel does not run for that exact topk_ids tensor.
# Format: (topk_ids_ptr, scale_factor, base_shared_id, num_token_non_padded)
_SKIPPED_SHARED_APPEND = None


def _ensure_loaded() -> bool:
    global _mod, _k_router, _k_sort, _disabled
    if _disabled:
        return False
    if _k_router is not None:
        return True
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx950":
        _disabled = True
        return False
    try:
        _mod = build_gfx950_module(_SRC, "sglang_ling_router6_")
        _k_router = HipKernel(_mod, "ling_r512_w4").fn
        _k_sort = HipKernel(_mod, "ling_sort9_zero_m16").fn
        logger.info("ling_router_gfx950: enabled r512_w4 + sort9_zero_m16 (padding-safe, 8 or 9 slots)")
        return True
    except Exception as e:
        logger.warning("ling_router_gfx950 disabled: %s", e)
        _disabled = True
        return False


def try_ling_router_fp32(
    x: torch.Tensor, w: torch.Tensor
) -> torch.Tensor | None:
    if (
        _disabled
        or x.dtype != torch.bfloat16
        or w.dtype != torch.float32
        or x.ndim != 2
        or w.shape != (512, 4096)
        or x.shape[1] != 4096
        or not (1 <= x.shape[0] <= 8)
        or not x.is_contiguous()
        or not w.is_contiguous()
        or torch.compiler.is_compiling()
    ):
        return None
    if not _ensure_loaded():
        return None
    M = x.shape[0]
    out = torch.empty((M, 512), dtype=torch.float32, device=x.device)
    p_out = ctypes.c_void_p(out.data_ptr())
    p_x = ctypes.c_void_p(x.data_ptr())
    p_w = ctypes.c_void_p(w.data_ptr())
    p_m = ctypes.c_int32(M)
    params = (ctypes.c_void_p * 4)(
        ctypes.addressof(p_out),
        ctypes.addressof(p_x),
        ctypes.addressof(p_w),
        ctypes.addressof(p_m),
    )
    stream = torch.cuda.current_stream().cuda_stream
    rc = hip_lib().hipModuleLaunchKernel(
        _k_router, 512, 1, 1, 256, 1, 1, 0, stream, params, None
    )
    check_hip(rc, "ling_r512_w4")
    return out


def try_ling_sort9_zero_m16(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    expert_mask: torch.Tensor | None,
    E_local: int,
    ep_rank: int,
    hidden_dim: int = 4096,
    shared_weight: float | None = None,
    shared_global_id: int = 512,
    num_token_non_padded: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    M = topk_ids.shape[0]
    in_slots = topk_ids.shape[1]
    if (
        _disabled
        or not (1 <= M <= 7)
        or in_slots not in (8, 9)
        or topk_ids.dtype != torch.int32
        or topk_weights.dtype != torch.float32
        or not topk_ids.is_contiguous()
        or not topk_weights.is_contiguous()
        or hidden_dim != 4096
        or E_local > 257
        or torch.compiler.is_compiling()
    ):
        return None
    if expert_mask is not None and (
        expert_mask.shape != (513,)
        or expert_mask.dtype != torch.int32
        or not expert_mask.is_contiguous()
    ):
        return None
    if num_token_non_padded is not None and (
        num_token_non_padded.dtype != torch.int32
        or num_token_non_padded.numel() < 1
        or not num_token_non_padded.is_contiguous()
    ):
        return None
    if in_slots == 8 and (shared_weight is None or shared_global_id != 512):
        return None
    if not _ensure_loaded():
        return None
    sw_val = float(shared_weight) if shared_weight is not None else (0.5 if E_local == 257 else 0.25)
    max_blks = (M * 9 + 15) // 16 + E_local
    si = torch.empty(max_blks * 16, dtype=torch.int32, device=topk_ids.device)
    sw = torch.empty(max_blks * 16, dtype=torch.float32, device=topk_ids.device)
    se = torch.empty(max_blks, dtype=torch.int32, device=topk_ids.device)
    nvi = torch.empty(2, dtype=torch.int32, device=topk_ids.device)
    moe_out = torch.empty((M, hidden_dim), dtype=torch.bfloat16, device=topk_ids.device)
    p_i = ctypes.c_void_p(topk_ids.data_ptr())
    p_w = ctypes.c_void_p(topk_weights.data_ptr())
    p_em = ctypes.c_void_p(expert_mask.data_ptr() if expert_mask is not None else 0)
    p_si = ctypes.c_void_p(si.data_ptr())
    p_sw = ctypes.c_void_p(sw.data_ptr())
    p_se = ctypes.c_void_p(se.data_ptr())
    p_nv = ctypes.c_void_p(nvi.data_ptr())
    p_mo = ctypes.c_void_p(moe_out.data_ptr())
    p_np = ctypes.c_void_p(num_token_non_padded.data_ptr() if num_token_non_padded is not None else 0)
    i_m = ctypes.c_int32(M)
    i_el = ctypes.c_int32(E_local)
    i_base = ctypes.c_int32(ep_rank * (E_local - 1) if expert_mask is not None else 0)
    i_sh = ctypes.c_int32(shared_global_id)
    i_in = ctypes.c_int32(in_slots)
    f_sw = ctypes.c_float(sw_val)
    vals = [p_i, p_w, p_em, p_si, p_sw, p_se, p_nv, p_mo, p_np, i_m, i_el, i_base, i_sh, i_in, f_sw]
    params = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
    stream = torch.cuda.current_stream().cuda_stream
    rc = hip_lib().hipModuleLaunchKernel(
        _k_sort, 1, 1, 1, 64, 1, 1, 0, stream, params, None
    )
    check_hip(rc, "ling_sort9_zero_m16")
    return si, sw, se, nvi, moe_out
