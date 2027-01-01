// ling_router_gfx950.hip -- Fast gfx950 FP32 router matvec (E=512, K=4096, M<=8)
// and direct EP block_size=16 sort + optional shared-expert append (padding-safe!) + zero moe_out!
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bf2f(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

// 1 expert per block, GRID=512, 256 threads (4 wave64s). ~4.33 us vs router_gate_matvec 9.10 us!
extern "C" __global__ __launch_bounds__(256) void ling_r512_w4(
    float* __restrict__ out,
    const uint16_t* __restrict__ x,
    const float* __restrict__ w,
    int M) {
    const int tid = threadIdx.x, lane = tid & 63, warp = tid >> 6, e = blockIdx.x;
    const int k0 = warp * 1024;
    const float* wr = w + (size_t)e * 4096 + k0;
    f32x4 wv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
        wv[k] = __builtin_nontemporal_load((const f32x4*)(wr + (k * 64 + lane) * 4));
    __shared__ float sh[4][8];
    for (int m = 0; m < M; ++m) {
        const uint16_t* xr = x + (size_t)m * 4096 + k0;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint2 xu = *(const uint2*)(xr + (k * 64 + lane) * 4);
            s = fmaf(wv[k][0], bf2f((uint16_t)(xu.x & 0xffffu)), s);
            s = fmaf(wv[k][1], bf2f((uint16_t)(xu.x >> 16)), s);
            s = fmaf(wv[k][2], bf2f((uint16_t)(xu.y & 0xffffu)), s);
            s = fmaf(wv[k][3], bf2f((uint16_t)(xu.y >> 16)), s);
        }
        s += __shfl_xor(s, 32);
        s += __shfl_xor(s, 16);
        s += __shfl_xor(s, 8);
        s += __shfl_xor(s, 4);
        s += __shfl_xor(s, 2);
        s += __shfl_xor(s, 1);
        if (lane == 0) sh[warp][m] = s;
    }
    __syncthreads();
    if (tid < M)
        out[tid * 512 + e] = sh[0][tid] + sh[1][tid] + sh[2][tid] + sh[3][tid];
}

// Direct EP block_size=16 sort from topk_ids[M, in_slots] (8 or 9) + append shared + zero moe_out[M, 4096].
// When in_slots == 8: appends shared_global_id with weight shared_weight (or 0.0f when tok >= *num_token_non_padded).
extern "C" __global__ __launch_bounds__(64) void ling_sort9_zero_m16(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ emask,
    int32_t* __restrict__ sorted_ids,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ sorted_expert_ids,
    int32_t* __restrict__ num_valid_ids,
    uint16_t* __restrict__ moe_out,
    const int32_t* __restrict__ num_token_non_padded,
    int32_t M,
    int32_t E_local,
    int32_t ep_base,
    int32_t shared_global_id,
    int32_t in_slots,
    float shared_weight) {
    const int lane = threadIdx.x;
    const int nslot = M * 9;
    const int non_pad = (num_token_non_padded != nullptr) ? num_token_non_padded[0] : M;
    __shared__ int32_t s_cnt[260];
    __shared__ int32_t s_off[260];
    __shared__ int32_t s_cur[260];

    for (int i = lane; i < 260; i += 64) { s_cnt[i] = 0; s_cur[i] = 0; }

    int my_lid = -1;
    float my_wt = 0.0f;
    if (lane < nslot) {
        const int tok = lane / 9;
        const int sl = lane % 9;
        int gid;
        if (in_slots == 8 && sl == 8) {
            gid = shared_global_id;
            my_wt = (tok < non_pad) ? shared_weight : 0.0f;
        } else {
            const int src = tok * in_slots + sl;
            gid = topk_ids[src];
            my_wt = (tok < non_pad) ? topk_weights[src] : 0.0f;
        }
        if (emask == nullptr) {
            my_lid = gid;
        } else if (gid >= 0 && gid <= shared_global_id && emask[gid] != 0) {
            my_lid = (gid == shared_global_id) ? (E_local - 1) : (gid - ep_base);
        }
        if (my_lid >= 0 && my_lid < E_local)
            atomicAdd(&s_cnt[my_lid], 1);
    }

    int base = 0;
#pragma unroll
    for (int ch0 = 0; ch0 < 256; ch0 += 64) {
        const int idx = ch0 + lane;
        const int c = (idx < E_local) ? s_cnt[idx] : 0;
        const int nb = (c + 15) >> 4;
        int v = nb;
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) {
            int n = __shfl_up(v, o);
            if (lane >= o) v += n;
        }
        const int excl = base + v - nb;
        s_off[idx] = excl;
        if (nb > 0 && idx < E_local) {
            for (int b = 0; b < nb; ++b) sorted_expert_ids[excl + b] = idx;
        }
        base += __shfl(v, 63);
    }
    if (E_local == 257) {
        if (lane == 0) {
            const int c = s_cnt[256];
            const int nb = (c + 15) >> 4;
            s_off[256] = base;
            for (int b = 0; b < nb; ++b) sorted_expert_ids[base + b] = 256;
            base += nb;
        }
        base = __shfl(base, 0);
    }
    const int total_valid = base * 16;
    if (lane == 0) {
        num_valid_ids[0] = total_valid;
        num_valid_ids[1] = M;
    }
    const int pad_id = (9 << 24) | M;
    for (int i = lane; i < total_valid; i += 64) {
        sorted_ids[i] = pad_id;
        sorted_weights[i] = 0.0f;
    }
    if (lane < nslot && my_lid >= 0 && my_lid < E_local) {
        const int pos = atomicAdd(&s_cur[my_lid], 1);
        const int dst = s_off[my_lid] * 16 + pos;
        sorted_ids[dst] = ((lane % 9) << 24) | (lane / 9);
        sorted_weights[dst] = my_wt;
    }

    const u32x4 z = {0u, 0u, 0u, 0u};
    u32x4* mo = (u32x4*)moe_out;
    const int nvec = M * (4096 / 8);
    for (int i = lane; i < nvec; i += 64) mo[i] = z;
}
