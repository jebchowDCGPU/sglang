"""Bit-exact overlapped KDA qkvfg (FP8 MFMA) + b_proj (BF16) launch for Ling-3.3-flash on gfx950."""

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
_SRC = os.path.join(os.path.dirname(__file__), "ling_k1a_gfx950.hip")
_mod = None
_k = None
_disabled = False


def _ensure_loaded() -> bool:
    global _mod, _k, _disabled
    if _disabled:
        return False
    if _k is not None:
        return True
    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx950":
        _disabled = True
        return False
    try:
        _mod = build_gfx950_module(_SRC, "sglang_ling_k1a2_")
        _k = HipKernel(_mod, "ling_k1a_qkvfg_b").fn
        logger.info("ling_k1a_gfx950: enabled overlapped qkvfg+b_proj (176 CTAs)")
        return True
    except Exception as e:
        logger.warning("ling_k1a_gfx950 disabled: %s", e)
        _disabled = True
        return False


def try_ling_k1a_qkvfg_b(
    x: torch.Tensor,
    w_qkvfg: torch.Tensor,
    s_qkvfg: torch.Tensor,
    w_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        _disabled
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or not (1 <= x.shape[0] <= 16)
        or x.shape[1] != 4096
        or not x.is_contiguous()
        or x.data_ptr() % 16 != 0
        or w_qkvfg.shape != (10240, 4096)
        or w_qkvfg.dtype != torch.float8_e4m3fn
        or not getattr(w_qkvfg, "is_shuffled", False)
        or s_qkvfg.shape != (80, 32)
        or s_qkvfg.dtype != torch.float32
        or not s_qkvfg.is_contiguous()
        or w_b.shape != (16, 4096)
        or w_b.dtype != torch.bfloat16
        or not w_b.is_contiguous()
        or torch.compiler.is_compiling()
    ):
        return None
    if not _ensure_loaded():
        return None
    M = x.shape[0]
    oq = torch.empty((M, 10240), dtype=torch.bfloat16, device=x.device)
    ob = torch.empty((M, 16), dtype=torch.bfloat16, device=x.device)
    px = ctypes.c_void_p(x.data_ptr())
    pwq = ctypes.c_void_p(w_qkvfg.data_ptr())
    psq = ctypes.c_void_p(s_qkvfg.data_ptr())
    pwb = ctypes.c_void_p(w_b.data_ptr())
    poq = ctypes.c_void_p(oq.data_ptr())
    pob = ctypes.c_void_p(ob.data_ptr())
    pm = ctypes.c_int32(M)
    params = (ctypes.c_void_p * 7)(
        ctypes.addressof(px),
        ctypes.addressof(pwq),
        ctypes.addressof(psq),
        ctypes.addressof(pwb),
        ctypes.addressof(poq),
        ctypes.addressof(pob),
        ctypes.addressof(pm),
    )
    stream = torch.cuda.current_stream().cuda_stream
    rc = hip_lib().hipModuleLaunchKernel(
        _k, 176, 1, 1, 1024, 1, 1, 0, stream, params, None
    )
    check_hip(rc, "ling_k1a_qkvfg_b")
    return oq, ob
