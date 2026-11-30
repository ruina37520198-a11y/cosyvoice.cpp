#pragma once

#include "rdna_cv3_isa.cuh"
#include "rdna_cv3_format.hpp"

// ============================================================================
// 1. Dynamic Per-Group-64 Activation Quantizer (FP32 -> INT8 + FP32 scale)
//    X_f32 [N, K] -> X_i8 [N, K], X_sc [K/64, N] (K % 64 == 0)
//    1 warp (32 lanes) per group-64 (2 elements per lane) -> 0 LDS, 0 atomics!
// ============================================================================
__global__ __launch_bounds__(128, 8)
void quantize_f32_to_i8_g64_kernel(
        const float* __restrict__ src_x,
        int8_t* __restrict__ dst_i8,
        float* __restrict__ dst_sc,
        int K, int N) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kg = blockIdx.x * 4 + wid;
    int t  = blockIdx.y;
    int n_kg = K >> 6;
    if (kg >= n_kg || t >= N) return;

    int base = kg * 64;
    const float* xr = src_x + (size_t)t * K + base;
    float a = xr[lane];
    float b = xr[32 + lane];
    float amax = warp_reduce_max32(fmaxf(fabsf(a), fabsf(b)));
    float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;

    int8_t* yr = dst_i8 + (size_t)t * K + base;
    yr[lane]      = (int8_t)max(-127, min(127, (int)rintf(a * inv)));
    yr[32 + lane] = (int8_t)max(-127, min(127, (int)rintf(b * inv)));
    if (lane == 0) dst_sc[(size_t)kg * N + t] = d;
}

// ============================================================================
// 2. Single-Token Decode GEMV Kernels (100% FP32 Accumulation!)
// ============================================================================

// 2a. Q8I-G64 Wave32 GEMV (16x dp4a_ss / group-64, exact FP32 scale d_w * d_x)
//     Single-pass zero-atomic deterministic reduction!
template <int K_WARPS, bool ADD_RESIDUAL>
__global__ __launch_bounds__(32 * K_WARPS, 4)
void gemv_q8i_g64_kernel(
        const uint32_t* __restrict__ w_soa,
        const int8_t* __restrict__ x_i8,
        const float* __restrict__ x_sc,
        const float* __restrict__ bias,
        float* __restrict__ dst,
        int n_kg, int M) {
    int tile = blockIdx.x;
    int w = threadIdx.y;
    int lane = threadIdx.x;
    int row = (tile << 5) + lane;
    if (row >= M) return;

    float acc = 0.0f;
    size_t tile_base = (size_t)tile * n_kg * (17 * 32) + lane;

#pragma unroll 1
    for (int kg = w; kg < n_kg; kg += K_WARPS) {
        const uint32_t* wp = w_soa + tile_base + (size_t)kg * (17 * 32);
        const int32_t* xq = reinterpret_cast<const int32_t*>(x_i8 + kg * 64);
        int s = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int4 qv = *(const int4*)(xq + c * 4);
            s = dp4a_ss((int)wp[(c * 4 + 0) * 32], qv.x, s);
            s = dp4a_ss((int)wp[(c * 4 + 1) * 32], qv.y, s);
            s = dp4a_ss((int)wp[(c * 4 + 2) * 32], qv.z, s);
            s = dp4a_ss((int)wp[(c * 4 + 3) * 32], qv.w, s);
        }
        float dw = __uint_as_float(wp[16 * 32]);
        float dx = x_sc[kg];
        acc = __fmaf_rn((float)s, dw * dx, acc);
    }

    if constexpr (K_WARPS > 1) {
        __shared__ float red[K_WARPS][32];
        red[w][lane] = acc;
        __syncthreads();
        if (w != 0) return;
        acc = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) acc += red[k][lane];
    }
    if (bias) acc += bias[row];
    if constexpr (ADD_RESIDUAL) dst[row] += acc;
    else dst[row] = acc;
}

// 2b. Native FP16 GEMV (Audio-Lossless, 128-bit uint4 = 8 halfs/load, 100% FP32 FMA accumulation!)
//     Multi-row-per-warp shares x[k] across 4 rows in registers (4x less x bandwidth + 4x memory ILP, 0-ULP exact!)
__device__ __forceinline__ float cv3_f16_mac8(uint4 wv, float4 xa, float4 xb, float a) {
    const __half2* h2 = reinterpret_cast<const __half2*>(&wv);
    float2 f0 = __half22float2(h2[0]);
    float2 f1 = __half22float2(h2[1]);
    float2 f2 = __half22float2(h2[2]);
    float2 f3 = __half22float2(h2[3]);
    a = __fmaf_rn(xa.x, f0.x, __fmaf_rn(xa.y, f0.y, __fmaf_rn(xa.z, f1.x, __fmaf_rn(xa.w, f1.y, a))));
    a = __fmaf_rn(xb.x, f2.x, __fmaf_rn(xb.y, f2.y, __fmaf_rn(xb.z, f3.x, __fmaf_rn(xb.w, f3.y, a))));
    return a;
}

template <int WARPS_PER_CTA, bool ADD_RESIDUAL>
__global__ __launch_bounds__(32 * WARPS_PER_CTA, 4)
void gemv_f16_f32acc_r4_kernel(
        const __half* __restrict__ W,
        const float* __restrict__ x,
        const float* __restrict__ bias,
        float* __restrict__ dst,
        int M, int K) {
    int r0 = (blockIdx.x * WARPS_PER_CTA + threadIdx.y) * 4;
    int lane = threadIdx.x;
    if (r0 >= M) return;

    const int k8 = K >> 3;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint4* w0 = reinterpret_cast<const uint4*>(W + (size_t)(r0 + 0) * K);
    const uint4* w1 = reinterpret_cast<const uint4*>(W + (size_t)(r0 + 1) * K);
    const uint4* w2 = reinterpret_cast<const uint4*>(W + (size_t)(r0 + 2) * K);
    const uint4* w3 = reinterpret_cast<const uint4*>(W + (size_t)(r0 + 3) * K);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        float4 xa = x4[2 * i + 0];
        float4 xb = x4[2 * i + 1];
        uint4 v0 = w0[i], v1 = w1[i], v2 = w2[i], v3 = w3[i];
        acc0 = cv3_f16_mac8(v0, xa, xb, acc0);
        acc1 = cv3_f16_mac8(v1, xa, xb, acc1);
        acc2 = cv3_f16_mac8(v2, xa, xb, acc2);
        acc3 = cv3_f16_mac8(v3, xa, xb, acc3);
    }

    acc0 = warp_reduce_sum32(acc0);
    acc1 = warp_reduce_sum32(acc1);
    acc2 = warp_reduce_sum32(acc2);
    acc3 = warp_reduce_sum32(acc3);
    if (lane == 0) {
        if (bias) { acc0 += bias[r0 + 0]; acc1 += bias[r0 + 1]; acc2 += bias[r0 + 2]; acc3 += bias[r0 + 3]; }
        if constexpr (ADD_RESIDUAL) {
            dst[r0 + 0] += acc0; dst[r0 + 1] += acc1; dst[r0 + 2] += acc2; dst[r0 + 3] += acc3;
        } else {
            dst[r0 + 0] = acc0; dst[r0 + 1] = acc1; dst[r0 + 2] = acc2; dst[r0 + 3] = acc3;
        }
    }
}

// 2b-ii. K-Split 4-Row FP16 GEMV for wide-K low-M projections (e.g. down_proj 896x4864):
//        4 K-warps per 4-row block = 896 waves across 56 CUs + 4x x-reuse + 4x memory ILP!
template <int K_WARPS, bool ADD_RESIDUAL>
__global__ __launch_bounds__(32 * K_WARPS, 4)
void gemv_f16_f32acc_r4_ksplit_kernel(
        const __half* __restrict__ W,
        const float* __restrict__ x,
        const float* __restrict__ bias,
        float* __restrict__ dst,
        int M, int K) {
    int r0 = blockIdx.x * 4;
    int w  = threadIdx.y;
    int lane = threadIdx.x;
    if (r0 >= M) return;

    const int k8 = K >> 3;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const uint4* w0 = reinterpret_cast<const uint4*>(W + (size_t)(r0 + 0) * K);
    const uint4* w1 = reinterpret_cast<const uint4*>(W + (size_t)(r0 + 1) * K);
    const uint4* w2 = reinterpret_cast<const uint4*>(W + (size_t)(r0 + 2) * K);
    const uint4* w3 = reinterpret_cast<const uint4*>(W + (size_t)(r0 + 3) * K);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int i = w * 32 + lane; i < k8; i += K_WARPS * 32) {
        float4 xa = x4[2 * i + 0];
        float4 xb = x4[2 * i + 1];
        uint4 v0 = w0[i], v1 = w1[i], v2 = w2[i], v3 = w3[i];
        acc0 = cv3_f16_mac8(v0, xa, xb, acc0);
        acc1 = cv3_f16_mac8(v1, xa, xb, acc1);
        acc2 = cv3_f16_mac8(v2, xa, xb, acc2);
        acc3 = cv3_f16_mac8(v3, xa, xb, acc3);
    }

    acc0 = warp_reduce_sum32(acc0);
    acc1 = warp_reduce_sum32(acc1);
    acc2 = warp_reduce_sum32(acc2);
    acc3 = warp_reduce_sum32(acc3);

    __shared__ float red[K_WARPS][4];
    if (lane == 0) {
        red[w][0] = acc0;
        red[w][1] = acc1;
        red[w][2] = acc2;
        red[w][3] = acc3;
    }
    __syncthreads();
    if (w == 0 && lane < 4) {
        float tot = 0.0f;
#pragma unroll
        for (int k = 0; k < K_WARPS; ++k) tot += red[k][lane];
        int r = r0 + lane;
        if (bias) tot += bias[r];
        if constexpr (ADD_RESIDUAL) dst[r] += tot;
        else dst[r] = tot;
    }
}

template <int ROWS_PER_CTA, bool ADD_RESIDUAL>
__global__ __launch_bounds__(32 * ROWS_PER_CTA, 4)
void gemv_f16_f32acc_kernel(
        const __half* __restrict__ W,
        const float* __restrict__ x,
        const float* __restrict__ bias,
        float* __restrict__ dst,
        int M, int K) {
    int row = blockIdx.x * ROWS_PER_CTA + threadIdx.y;
    int lane = threadIdx.x;
    if (row >= M) return;

    const __half* w_row = W + (size_t)row * K;
    float acc = 0.0f;
    if ((K & 7) == 0) {
        const uint4*  w8 = reinterpret_cast<const uint4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        int k8 = K >> 3;
        for (int i = lane; i < k8; i += 32) {
            uint4 wv = w8[i];
            const __half2* h2 = reinterpret_cast<const __half2*>(&wv);
            float4 xa = x4[2 * i + 0];
            float4 xb = x4[2 * i + 1];
            float2 f0 = __half22float2(h2[0]);
            float2 f1 = __half22float2(h2[1]);
            float2 f2 = __half22float2(h2[2]);
            float2 f3 = __half22float2(h2[3]);
            acc = __fmaf_rn(xa.x, f0.x, __fmaf_rn(xa.y, f0.y, __fmaf_rn(xa.z, f1.x, __fmaf_rn(xa.w, f1.y, acc))));
            acc = __fmaf_rn(xb.x, f2.x, __fmaf_rn(xb.y, f2.y, __fmaf_rn(xb.z, f3.x, __fmaf_rn(xb.w, f3.y, acc))));
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc = __fmaf_rn(x[k], __half2float(w_row[k]), acc);
        }
    }
    acc = warp_reduce_sum32(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if constexpr (ADD_RESIDUAL) dst[row] += acc;
        else dst[row] = acc;
    }
}

// 2c. Native FP32 GEMV (llm_decoder [6761, 896] -> logits [6761], 100% FP32, 4-row x-reuse!)
template <int WARPS_PER_CTA, bool ADD_RESIDUAL>
__global__ __launch_bounds__(32 * WARPS_PER_CTA, 4)
void gemv_f32_r4_kernel(
        const float* __restrict__ W,
        const float* __restrict__ x,
        const float* __restrict__ bias,
        float* __restrict__ dst,
        int M, int K) {
    int r0 = (blockIdx.x * WARPS_PER_CTA + threadIdx.y) * 4;
    int lane = threadIdx.x;
    if (r0 >= M) return;

    const int k4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    if (r0 + 3 < M) {
        const float4* w0 = reinterpret_cast<const float4*>(W + (size_t)(r0 + 0) * K);
        const float4* w1 = reinterpret_cast<const float4*>(W + (size_t)(r0 + 1) * K);
        const float4* w2 = reinterpret_cast<const float4*>(W + (size_t)(r0 + 2) * K);
        const float4* w3 = reinterpret_cast<const float4*>(W + (size_t)(r0 + 3) * K);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int i = lane; i < k4; i += 32) {
            float4 xv = x4[i];
            float4 v0 = w0[i], v1 = w1[i], v2 = w2[i], v3 = w3[i];
            a0 = __fmaf_rn(v0.x, xv.x, __fmaf_rn(v0.y, xv.y, __fmaf_rn(v0.z, xv.z, __fmaf_rn(v0.w, xv.w, a0))));
            a1 = __fmaf_rn(v1.x, xv.x, __fmaf_rn(v1.y, xv.y, __fmaf_rn(v1.z, xv.z, __fmaf_rn(v1.w, xv.w, a1))));
            a2 = __fmaf_rn(v2.x, xv.x, __fmaf_rn(v2.y, xv.y, __fmaf_rn(v2.z, xv.z, __fmaf_rn(v2.w, xv.w, a2))));
            a3 = __fmaf_rn(v3.x, xv.x, __fmaf_rn(v3.y, xv.y, __fmaf_rn(v3.z, xv.z, __fmaf_rn(v3.w, xv.w, a3))));
        }
        a0 = warp_reduce_sum32(a0);
        a1 = warp_reduce_sum32(a1);
        a2 = warp_reduce_sum32(a2);
        a3 = warp_reduce_sum32(a3);
        if (lane == 0) {
            if (bias) { a0 += bias[r0 + 0]; a1 += bias[r0 + 1]; a2 += bias[r0 + 2]; a3 += bias[r0 + 3]; }
            if constexpr (ADD_RESIDUAL) {
                dst[r0 + 0] += a0; dst[r0 + 1] += a1; dst[r0 + 2] += a2; dst[r0 + 3] += a3;
            } else {
                dst[r0 + 0] = a0; dst[r0 + 1] = a1; dst[r0 + 2] = a2; dst[r0 + 3] = a3;
            }
        }
    } else {
        for (int r = r0; r < M; ++r) {
            const float4* wr = reinterpret_cast<const float4*>(W + (size_t)r * K);
            float acc = 0.0f;
            for (int i = lane; i < k4; i += 32) {
                float4 wv = wr[i], xv = x4[i];
                acc = __fmaf_rn(wv.x, xv.x, __fmaf_rn(wv.y, xv.y, __fmaf_rn(wv.z, xv.z, __fmaf_rn(wv.w, xv.w, acc))));
            }
            acc = warp_reduce_sum32(acc);
            if (lane == 0) {
                if (bias) acc += bias[r];
                if constexpr (ADD_RESIDUAL) dst[r] += acc;
                else dst[r] = acc;
            }
        }
    }
}

template <int ROWS_PER_CTA, bool ADD_RESIDUAL>
__global__ __launch_bounds__(32 * ROWS_PER_CTA, 4)
void gemv_f32_kernel(
        const float* __restrict__ W,
        const float* __restrict__ x,
        const float* __restrict__ bias,
        float* __restrict__ dst,
        int M, int K) {
    int row = blockIdx.x * ROWS_PER_CTA + threadIdx.y;
    int lane = threadIdx.x;
    if (row >= M) return;

    const float* w_row = W + (size_t)row * K;
    float acc = 0.0f;
    if ((K & 3) == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        int k4 = K >> 2;
        for (int i = lane; i < k4; i += 32) {
            float4 wv = w4[i], xv = x4[i];
            acc = __fmaf_rn(wv.x, xv.x, __fmaf_rn(wv.y, xv.y, __fmaf_rn(wv.z, xv.z, __fmaf_rn(wv.w, xv.w, acc))));
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc = __fmaf_rn(w_row[k], x[k], acc);
        }
    }
    acc = warp_reduce_sum32(acc);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if constexpr (ADD_RESIDUAL) dst[row] += acc;
        else dst[row] = acc;
    }
}

// ============================================================================
// 3. Fused RDNA 4 (gfx12) + RDNA 3 (gfx11) Q8I-G64 INT8 WMMA Batched GEMM
//    Y[N, M] = X_i8[N, K] @ W_q8i[M, K]^T + bias [+ residual]
//    M % 64 == 0, K % 64 == 0, any N >= 1!
//    Tile: BM=64, BN=64, BK=64 (128 threads = 2x2 warps, each warp 32x32, 9.0 KB LDS -> 0 spill!)
// ============================================================================
template <bool ADD_RESIDUAL>
__global__ __launch_bounds__(128, 4)
void gemm_q8i_g64_wmma_kernel(
        const uint32_t* __restrict__ w_soa,
        const int8_t* __restrict__ x_i8,
        const float* __restrict__ x_sc,
        const float* __restrict__ bias,
        float* __restrict__ Y,
        int M, int N, int K) {
#if defined(__HIP_DEVICE_COMPILE__) && (RDNA_CV3_GFX12 || RDNA_CV3_GFX11)
    int mt2 = blockIdx.x;       // 64-row block = 2 consecutive 32-row SoA tiles
    int nt  = blockIdx.y;
    int m_base = mt2 * 64;
    int t_base = nt * 64;
    int n_kg = K >> 6;

    int tid = threadIdx.x;
    int wid = tid >> 5;         // 0..3
    int wm  = wid >> 1;         // 0..1 (32 M-rows per warp)
    int wn  = wid & 1;          // 0..1 (32 N-toks per warp)
    int lane = tid & 31;
    int ln_r = lane & 15;
    int ln_h = lane >> 4;
    int mr0 = wm * 32;
    int tr0 = wn * 32;

    __shared__ uint32_t sW[64][17];
    __shared__ float    sDW[64];
    __shared__ uint32_t sX[64][17];
    __shared__ float    sDX[64];

    cv3_v8f acc00 = {0,0,0,0,0,0,0,0}, acc01 = {0,0,0,0,0,0,0,0};
    cv3_v8f acc10 = {0,0,0,0,0,0,0,0}, acc11 = {0,0,0,0,0,0,0,0};

    size_t tile0_base = (size_t)(mt2 * 2 + 0) * n_kg * (17 * 32);
    size_t tile1_base = (size_t)(mt2 * 2 + 1) * n_kg * (17 * 32);

#pragma unroll 1
    for (int kg = 0; kg < n_kg; ++kg) {
        const uint32_t* wp0 = w_soa + tile0_base + (size_t)kg * (17 * 32);
        const uint32_t* wp1 = w_soa + tile1_base + (size_t)kg * (17 * 32);

        // Coalesced load of 64 rows x 16 u32 into bank-conflict-free LDS
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int idx = iter * 128 + tid;
            int w = idx >> 5;
            int r = idx & 31;
            sW[r     ][w] = wp0[w * 32 + r];
            sW[r + 32][w] = wp1[w * 32 + r];
        }
        if (tid < 32) {
            sDW[tid     ] = __uint_as_float(wp0[16 * 32 + tid]);
            sDW[tid + 32] = __uint_as_float(wp1[16 * 32 + tid]);
        }

        // Coalesced load of 64 tokens x 16 u32 into LDS
        int k_byte_off = kg * 64;
#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int idx = iter * 128 + tid;
            int tr = idx >> 4;
            int kw = idx & 15;
            int gt = t_base + tr;
            sX[tr][kw] = (gt < N)
                ? *reinterpret_cast<const uint32_t*>(x_i8 + (size_t)gt * K + k_byte_off + kw * 4)
                : 0u;
        }
        if (tid < 64) {
            int gt = t_base + tid;
            sDX[tid] = (gt < N) ? x_sc[(size_t)kg * N + gt] : 0.0f;
        }

        __syncthreads();

        // 2x2 WMMA tiles x 4 K-steps = 16 hardware INT8 WMMA instructions per group-64!
        cv3_v8i s00 = {0,0,0,0,0,0,0,0}, s01 = {0,0,0,0,0,0,0,0};
        cv3_v8i s10 = {0,0,0,0,0,0,0,0}, s11 = {0,0,0,0,0,0,0,0};

#if RDNA_CV3_GFX12
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int woff = ks * 4 + ln_h * 2;
            cv3_v2i vx0 = { (int)sX[tr0 +  0 + ln_r][woff], (int)sX[tr0 +  0 + ln_r][woff + 1] };
            cv3_v2i vx1 = { (int)sX[tr0 + 16 + ln_r][woff], (int)sX[tr0 + 16 + ln_r][woff + 1] };
            cv3_v2i vw0 = { (int)sW[mr0 +  0 + ln_r][woff], (int)sW[mr0 +  0 + ln_r][woff + 1] };
            cv3_v2i vw1 = { (int)sW[mr0 + 16 + ln_r][woff], (int)sW[mr0 + 16 + ln_r][woff + 1] };
            s00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0, true, vw0, s00, false);
            s01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx0, true, vw1, s01, false);
            s10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1, true, vw0, s10, false);
            s11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, vx1, true, vw1, s11, false);
        }
#elif RDNA_CV3_GFX11
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int woff = ks * 4;
            cv3_v4i vx0 = { (int)sX[tr0 +  0 + ln_r][woff], (int)sX[tr0 +  0 + ln_r][woff+1], (int)sX[tr0 +  0 + ln_r][woff+2], (int)sX[tr0 +  0 + ln_r][woff+3] };
            cv3_v4i vx1 = { (int)sX[tr0 + 16 + ln_r][woff], (int)sX[tr0 + 16 + ln_r][woff+1], (int)sX[tr0 + 16 + ln_r][woff+2], (int)sX[tr0 + 16 + ln_r][woff+3] };
            cv3_v4i vw0 = { (int)sW[mr0 +  0 + ln_r][woff], (int)sW[mr0 +  0 + ln_r][woff+1], (int)sW[mr0 +  0 + ln_r][woff+2], (int)sW[mr0 +  0 + ln_r][woff+3] };
            cv3_v4i vw1 = { (int)sW[mr0 + 16 + ln_r][woff], (int)sW[mr0 + 16 + ln_r][woff+1], (int)sW[mr0 + 16 + ln_r][woff+2], (int)sW[mr0 + 16 + ln_r][woff+3] };
            s00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vx0, true, vw0, s00, false);
            s01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vx0, true, vw1, s01, false);
            s10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vx1, true, vw0, s10, false);
            s11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vx1, true, vw1, s11, false);
        }
#endif

        float dw0 = sDW[mr0 +  0 + ln_r];
        float dw1 = sDW[mr0 + 16 + ln_r];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row16 = wmma_out_row(i, ln_h);
            float dxt0 = sDX[tr0 +  0 + row16];
            float dxt1 = sDX[tr0 + 16 + row16];
            acc00[i] = __fmaf_rn((float)s00[i], dw0 * dxt0, acc00[i]);
            acc01[i] = __fmaf_rn((float)s01[i], dw1 * dxt0, acc01[i]);
            acc10[i] = __fmaf_rn((float)s10[i], dw0 * dxt1, acc10[i]);
            acc11[i] = __fmaf_rn((float)s11[i], dw1 * dxt1, acc11[i]);
        }

        __syncthreads();
    }

    float b0 = bias ? bias[m_base + mr0 +  0 + ln_r] : 0.0f;
    float b1 = bias ? bias[m_base + mr0 + 16 + ln_r] : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int row16 = wmma_out_row(i, ln_h);
        int gt0 = t_base + tr0 +  0 + row16;
        int gt1 = t_base + tr0 + 16 + row16;
        if (gt0 < N) {
            float* yr = Y + (size_t)gt0 * M + m_base + mr0;
            if constexpr (ADD_RESIDUAL) {
                yr[ 0 + ln_r] += acc00[i] + b0;
                yr[16 + ln_r] += acc01[i] + b1;
            } else {
                yr[ 0 + ln_r] = acc00[i] + b0;
                yr[16 + ln_r] = acc01[i] + b1;
            }
        }
        if (gt1 < N) {
            float* yr = Y + (size_t)gt1 * M + m_base + mr0;
            if constexpr (ADD_RESIDUAL) {
                yr[ 0 + ln_r] += acc10[i] + b0;
                yr[16 + ln_r] += acc11[i] + b1;
            } else {
                yr[ 0 + ln_r] = acc10[i] + b0;
                yr[16 + ln_r] = acc11[i] + b1;
            }
        }
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    #error "gemm_q8i_g64_wmma_kernel requires RDNA 3 (gfx11xx) or RDNA 4 (gfx12xx)"
#endif
}

// ============================================================================
// 4. FP16 Batched GEMM Helpers (rocBLAS F16->F32 with 100% FP32 accumulation!)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void cast_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ __launch_bounds__(256, 4)
void add_bias_2d_kernel(float* __restrict__ Y, const float* __restrict__ bias, int M, int N) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)M * N;
    if (idx < tot) Y[idx] += bias[idx % M];
}

// ============================================================================
// 5. Unified Linear Dispatcher (Supports BOTH Lossless F16 & Q8I-G64 cleanly!)
//    Computes Y[N, M] = X[N, K] @ W[M, K]^T (+ bias) (+= residual)
//    Note: For Q8I-G64, caller can pre-quantize X once via quantize_x_i8() or pass
//          scratch buffers (d_xi8, d_xsc) so repeated projections (or fused QKV/GateUp)
//          reuse the quantized activation with ZERO redundant work!
// ============================================================================
struct GemmScratch {
    rocblas_handle rb = nullptr;
    __half* d_x_f16 = nullptr;   // scratch for F16 batched GEMM input
    int8_t* d_x_i8  = nullptr;   // scratch for Q8I-G64 quantized input
    float*  d_x_sc  = nullptr;   // scratch for Q8I-G64 per-group-64 scales
};

inline void cv3_quantize_x_g64(
        const float* d_x, int8_t* d_xi8, float* d_xsc,
        int N, int K, hipStream_t stream) {
    int n_kg = K >> 6;
    dim3 gr((n_kg + 3) / 4, N);
    quantize_f32_to_i8_g64_kernel<<<gr, 128, 0, stream>>>(d_x, d_xi8, d_xsc, K, N);
}

inline void cv3_linear_f16_batched(
        GemmScratch& gs,
        const __half* d_W_mk, const float* d_X_nk, const float* d_bias,
        float* d_Y_nm, int M, int N, int K, bool add_residual, hipStream_t stream,
        bool x_already_f16 = false) {
    if (N == 1) {
        if ((M & 3) == 0 && (K & 7) == 0) {
            if (M <= 1152 && K >= 2048) {
                // Wide-K low-M (e.g. down_proj 896x4864): 4 K-warps x 4 rows/CTA -> 896 waves + 4x x-reuse!
                constexpr int KW = 4;
                dim3 bl(32, KW), gr(M >> 2);
                if (add_residual)
                    gemv_f16_f32acc_r4_ksplit_kernel<KW, true><<<gr, bl, 0, stream>>>(d_W_mk, d_X_nk, d_bias, d_Y_nm, M, K);
                else
                    gemv_f16_f32acc_r4_ksplit_kernel<KW, false><<<gr, bl, 0, stream>>>(d_W_mk, d_X_nk, d_bias, d_Y_nm, M, K);
                return;
            }
            if (M >= 2048) {
                // Tall-M (e.g. gate_up 9728x896): 4 rows/warp, 4 warps/CTA -> 2432 waves + 4x x-reuse + 0-ULP exact!
                constexpr int WPC = 4;
                dim3 bl(32, WPC), gr(((M >> 2) + WPC - 1) / WPC);
                if (add_residual)
                    gemv_f16_f32acc_r4_kernel<WPC, true><<<gr, bl, 0, stream>>>(d_W_mk, d_X_nk, d_bias, d_Y_nm, M, K);
                else
                    gemv_f16_f32acc_r4_kernel<WPC, false><<<gr, bl, 0, stream>>>(d_W_mk, d_X_nk, d_bias, d_Y_nm, M, K);
                return;
            }
            // Medium M<=1152, K<=1024 (qkv 1152x896, o 896x896): 2 K-warps x 4 rows/CTA -> 448..576 waves + 4x x-reuse!
            constexpr int KW = 2;
            dim3 bl(32, KW), gr(M >> 2);
            if (add_residual)
                gemv_f16_f32acc_r4_ksplit_kernel<KW, true><<<gr, bl, 0, stream>>>(d_W_mk, d_X_nk, d_bias, d_Y_nm, M, K);
            else
                gemv_f16_f32acc_r4_ksplit_kernel<KW, false><<<gr, bl, 0, stream>>>(d_W_mk, d_X_nk, d_bias, d_Y_nm, M, K);
            return;
        }
        constexpr int RPC = 4;
        dim3 bl(32, RPC), gr((M + RPC - 1) / RPC);
        if (add_residual)
            gemv_f16_f32acc_kernel<RPC, true><<<gr, bl, 0, stream>>>(d_W_mk, d_X_nk, d_bias, d_Y_nm, M, K);
        else
            gemv_f16_f32acc_kernel<RPC, false><<<gr, bl, 0, stream>>>(d_W_mk, d_X_nk, d_bias, d_Y_nm, M, K);
        return;
    }
    if (!x_already_f16) {
        size_t n_el = (size_t)N * K;
        cast_f32_to_f16_kernel<<<(n_el + 255) / 256, 256, 0, stream>>>(d_X_nk, gs.d_x_f16, n_el);
    }
    // Column-major view: W is [K, M] (transposed -> [M, K]), X is [K, N], Y is [M, N]
    float alpha = 1.0f, beta = add_residual ? 1.0f : 0.0f;
    ROCBLAS_CHECK(rocblas_set_stream(gs.rb, stream));
    ROCBLAS_CHECK(rocblas_gemm_ex(
        gs.rb, rocblas_operation_transpose, rocblas_operation_none,
        M, N, K,
        &alpha,
        d_W_mk,     rocblas_datatype_f16_r, K,
        gs.d_x_f16, rocblas_datatype_f16_r, K,
        &beta,
        d_Y_nm,     rocblas_datatype_f32_r, M,
        d_Y_nm,     rocblas_datatype_f32_r, M,
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    if (d_bias) {
        size_t tot = (size_t)M * N;
        add_bias_2d_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_Y_nm, d_bias, M, N);
    }
}

inline void cv3_linear_q8i_batched(
        GemmScratch& gs,
        const uint32_t* d_W_soa, const float* d_X_nk, const float* d_bias,
        float* d_Y_nm, int M, int N, int K, bool add_residual, hipStream_t stream,
        bool x_already_quant = false) {
    if ((M & 63) != 0 || (K & 63) != 0 || M <= 0 || K <= 0 || N <= 0)
        throw std::runtime_error("Q8I-G64 linear requires M>0, K>0, N>0 and M%64==0, K%64==0");
    if (!x_already_quant) {
        cv3_quantize_x_g64(d_X_nk, gs.d_x_i8, gs.d_x_sc, N, K, stream);
    }
    if (N == 1) {
        int n_kg = K >> 6;
        int n_tiles = M >> 5;
        // Single-pass zero-reduce GEMV (zero splitk dispatch barriers per token!)
        if (M <= 1152 && n_kg >= 32) {
            constexpr int KW = 8; // 256 threads/CTA -> 224 waves for down_proj (896x4864)
            dim3 bl(32, KW), gr(n_tiles);
            if (add_residual)
                gemv_q8i_g64_kernel<KW, true><<<gr, bl, 0, stream>>>(d_W_soa, gs.d_x_i8, gs.d_x_sc, d_bias, d_Y_nm, n_kg, M);
            else
                gemv_q8i_g64_kernel<KW, false><<<gr, bl, 0, stream>>>(d_W_soa, gs.d_x_i8, gs.d_x_sc, d_bias, d_Y_nm, n_kg, M);
            return;
        }
        constexpr int KW = 4;
        dim3 bl(32, KW), gr(n_tiles);
        if (add_residual)
            gemv_q8i_g64_kernel<KW, true><<<gr, bl, 0, stream>>>(d_W_soa, gs.d_x_i8, gs.d_x_sc, d_bias, d_Y_nm, n_kg, M);
        else
            gemv_q8i_g64_kernel<KW, false><<<gr, bl, 0, stream>>>(d_W_soa, gs.d_x_i8, gs.d_x_sc, d_bias, d_Y_nm, n_kg, M);
        return;
    }
    dim3 gr(M >> 6, (N + 63) >> 6);
    if (add_residual)
        gemm_q8i_g64_wmma_kernel<true><<<gr, 128, 0, stream>>>(d_W_soa, gs.d_x_i8, gs.d_x_sc, d_bias, d_Y_nm, M, N, K);
    else
        gemm_q8i_g64_wmma_kernel<false><<<gr, 128, 0, stream>>>(d_W_soa, gs.d_x_i8, gs.d_x_sc, d_bias, d_Y_nm, M, N, K);
}

inline void cv3_linear(
        GemmScratch& gs,
        const Rcv3Tensor& W, const float* d_X_nk, const float* d_bias,
        float* d_Y_nm, int M, int N, int K, bool add_residual, hipStream_t stream,
        bool x_prepped = false) {
    if (W.dtype == RCV3_DTYPE_Q8I_G64) {
        cv3_linear_q8i_batched(gs, reinterpret_cast<const uint32_t*>(W.dev_ptr), d_X_nk, d_bias, d_Y_nm, M, N, K, add_residual, stream, x_prepped);
    } else if (W.dtype == RCV3_DTYPE_F16) {
        cv3_linear_f16_batched(gs, reinterpret_cast<const __half*>(W.dev_ptr), d_X_nk, d_bias, d_Y_nm, M, N, K, add_residual, stream, x_prepped);
    } else {
        // Native F32 (e.g. llm_decoder, spk_affine, f0 classifier)
        if (N == 1) {
            if ((K & 3) == 0 && M >= 1024) {
                constexpr int WPC = 4;
                int n_r4 = (M + 3) >> 2;
                dim3 bl(32, WPC), gr((n_r4 + WPC - 1) / WPC);
                if (add_residual)
                    gemv_f32_r4_kernel<WPC, true><<<gr, bl, 0, stream>>>(reinterpret_cast<const float*>(W.dev_ptr), d_X_nk, d_bias, d_Y_nm, M, K);
                else
                    gemv_f32_r4_kernel<WPC, false><<<gr, bl, 0, stream>>>(reinterpret_cast<const float*>(W.dev_ptr), d_X_nk, d_bias, d_Y_nm, M, K);
            } else {
                constexpr int RPC = 4;
                dim3 bl(32, RPC), gr((M + RPC - 1) / RPC);
                if (add_residual)
                    gemv_f32_kernel<RPC, true><<<gr, bl, 0, stream>>>(reinterpret_cast<const float*>(W.dev_ptr), d_X_nk, d_bias, d_Y_nm, M, K);
                else
                    gemv_f32_kernel<RPC, false><<<gr, bl, 0, stream>>>(reinterpret_cast<const float*>(W.dev_ptr), d_X_nk, d_bias, d_Y_nm, M, K);
            }
        } else {
            float alpha = 1.0f, beta = add_residual ? 1.0f : 0.0f;
            ROCBLAS_CHECK(rocblas_set_stream(gs.rb, stream));
            ROCBLAS_CHECK(rocblas_sgemm(
                gs.rb, rocblas_operation_transpose, rocblas_operation_none,
                M, N, K, &alpha,
                reinterpret_cast<const float*>(W.dev_ptr), K,
                d_X_nk, K,
                &beta, d_Y_nm, M));
            if (d_bias) {
                size_t tot = (size_t)M * N;
                add_bias_2d_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_Y_nm, d_bias, M, N);
            }
        }
    }
}
