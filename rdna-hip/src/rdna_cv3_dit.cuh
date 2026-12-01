#pragma once

#include "rdna_cv3_isa.cuh"
#include "rdna_cv3_format.hpp"
#include "rdna_cv3_gemm.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// ============================================================================
// CosyVoice3 Flow Matching DiT (22L, 10 Euler CFG Steps) HIP Engine
// Sacred Invariants enforced structurally:
//   #3: 100% FP32 accumulation in ALL GEMM, Attention, and g=16 ConvPosEmbed!
//   #4: EXACT erf-based GELU (gelu_erf_f) in DiT FeedForward (NEVER tanh approx!).
//   #5: Consistent bidirectional DiT (ditkv0, NO block-causal mask) + streaming
//       emitted_mel_frames prefix lock + cosine crossfade over unemitted lookahead!
//   Exact CosyVoice3 RoPE match: NORMAL RoPE applied ONLY to Head 0 (dims 0..63),
//       freq_base = 10000.0f; Heads 1..15 (dims 64..1023) remain unrotated!
// ============================================================================

// 1. PreLookahead helpers & Spk L2Norm
__global__ __launch_bounds__(256, 2)
void flow_spk_l2norm_kernel(const float* __restrict__ emb, float* __restrict__ out, int dim) {
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    float v = (tid < dim) ? emb[tid] : 0.0f;
    float ss = warp_reduce_sum32(v * v);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += sm[w];
        sm[0] = 1.0f / fmaxf(sqrtf(s), 1e-6f);
    }
    __syncthreads();
    if (tid < dim) out[tid] = v * sm[0];
}

__global__ __launch_bounds__(256, 4)
void flow_token_embed_lookup_kernel(
        const float* __restrict__ table, // [6561, 80]
        const int32_t* __restrict__ toks,
        float* __restrict__ out, // [T_tok, 80]
        int T_tok, int dim) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T_tok * dim;
    if (idx >= tot) return;
    int t = (int)(idx / dim);
    int d = (int)(idx % dim);
    out[idx] = table[(size_t)toks[t] * dim + d];
}

// PreLookahead Conv1 (k=4, 80->1024, right-pad=3 if !streaming else 0) + LeakyReLU(0.01)
__global__ __launch_bounds__(256, 4)
void flow_prelook_conv1_kernel(
        const float* __restrict__ x,      // [T_tok, 80]
        const float* __restrict__ w,      // [1024, 80, 4]
        const float* __restrict__ bias,   // [1024]
        float* __restrict__ out,          // [T_out, 1024]
        int T_tok, int T_out) {
    int oc = blockIdx.x * 256 + threadIdx.x;
    int t  = blockIdx.y;
    if (oc >= 1024 || t >= T_out) return;
    const float* wo = w + (size_t)oc * (80 * 4);
    float acc = bias[oc];
    for (int ic = 0; ic < 80; ++ic) {
        const float* wic = wo + ic * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int ts = t + k;
            if (ts < T_tok) acc = __fmaf_rn(x[(size_t)ts * 80 + ic], wic[k], acc);
        }
    }
    out[(size_t)t * 1024 + oc] = leaky_relu_f(acc, 0.01f);
}

// PreLookahead Conv2 (k=3, 1024->80, left-pad=2) + residual + repeat_interleave x2 -> mu [2*T_out, 80]
__global__ __launch_bounds__(128, 4)
void flow_prelook_conv2_repeat2_kernel(
        const float* __restrict__ h1,     // [T_out, 1024]
        const float* __restrict__ x_res,  // [T_tok, 80]
        const float* __restrict__ w,      // [80, 1024, 3]
        const float* __restrict__ bias,   // [80]
        float* __restrict__ mu_out,       // [2*T_out, 80]
        int T_out) {
    int oc = blockIdx.x; // 0..79
    int t  = blockIdx.y; // 0..T_out-1
    int tid = threadIdx.x; // 0..127 (4 warps reduce ic=0..1023)
    int wid = tid >> 5, lane = tid & 31;

    const float* wo = w + (size_t)oc * (1024 * 3);
    float acc = 0.0f;
    for (int ic = tid; ic < 1024; ic += 128) {
        const float* wic = wo + ic * 3;
        float v0 = (t >= 2) ? h1[(size_t)(t - 2) * 1024 + ic] : 0.0f;
        float v1 = (t >= 1) ? h1[(size_t)(t - 1) * 1024 + ic] : 0.0f;
        float v2 = h1[(size_t)t * 1024 + ic];
        acc = __fmaf_rn(v0, wic[0], __fmaf_rn(v1, wic[1], __fmaf_rn(v2, wic[2], acc)));
    }
    acc = warp_reduce_sum32(acc);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float y = sm[0] + sm[1] + sm[2] + sm[3] + bias[oc] + x_res[(size_t)t * 80 + oc];
        mu_out[(size_t)(2 * t + 0) * 80 + oc] = y;
        mu_out[(size_t)(2 * t + 1) * 80 + oc] = y;
    }
}

// 2. Build CFG batch=2 InputEmbedding concat [2*T_mel, 320] (direct F16 or F32!)
//    b=0 (cond):   [x[t], conds[t], mu[t], spks]
//    b=1 (uncond): [x[t], 0, 0, 0]
//    grid = dim3(2*T_mel), block = 320 -> 1 thread/elem, ZERO 64-bit divmod!
template <bool OUT_F16>
__global__ __launch_bounds__(320, 2)
void dit_concat_cfg_input_kernel(
        const float* __restrict__ x,      // [T_mel, 80]
        const float* __restrict__ conds,  // [T_mel, 80]
        const float* __restrict__ mu,     // [T_mel, 80]
        const float* __restrict__ spks,   // [80]
        float* __restrict__ out_f32,      // [2*T_mel, 320] (when !OUT_F16)
        __half* __restrict__ out_f16,     // [2*T_mel, 320] (when OUT_F16)
        int T_mel) {
    int row = blockIdx.x;
    int d   = threadIdx.x; // 0..319
    int b   = (row >= T_mel) ? 1 : 0;
    int t   = row - b * T_mel;
    int blk = (d < 80) ? 0 : ((d < 160) ? 1 : ((d < 240) ? 2 : 3));
    int c   = d - blk * 80;
    float v = 0.0f;
    if (blk == 0) v = x[(size_t)t * 80 + c];
    else if (b == 0) {
        if (blk == 1)      v = conds[(size_t)t * 80 + c];
        else if (blk == 2) v = mu[(size_t)t * 80 + c];
        else               v = spks[c];
    }
    size_t idx = (size_t)row * 320 + d;
    if constexpr (OUT_F16) out_f16[idx] = __float2half_rn(v);
    else                   out_f32[idx] = v;
}

// 3. CausalConvPositionEmbedding (g=16, C=1024, C_g=64, k=31, left_pad=30, 100% FP32 Acc!)
//    LDS-transposed strip im2col: 100% coalesced reads + 100% coalesced writes + ZERO 64-bit divmods!
//    grid = dim3(T_strip, 16), block = 256 -> loads 31x64 into LDS [31][65], writes col[gi, ts, ic*31+k]!
template <bool OUT_F16>
__global__ __launch_bounds__(256, 4)
void dit_conv_pos_im2col_strip_kernel(
        const float* __restrict__ x_batch, // [T_mel, 1024] for one batch b
        float* __restrict__ col_f32,       // [16, T_strip, 1984] F32 (when !OUT_F16)
        __half* __restrict__ col_f16,      // [16, T_strip, 1984] F16 (when OUT_F16)
        int T_mel, int t_off, int T_strip) {
    int ts  = blockIdx.x; // 0..T_strip-1
    int gi  = blockIdx.y; // 0..15
    int tid = threadIdx.x; // 0..255
    __shared__ float s_tile[31][65]; // padded stride 65 -> zero bank conflicts!

    // Phase 1: Coalesced load [31, 64] = 1984 floats (256 threads x 8 iters; 64 contiguous floats/row!)
    const int g_base = gi * 64;
    for (int idx = tid; idx < 1984; idx += 256) {
        int k  = idx >> 6;  // 0..30 (exact / 64)
        int ic = idx & 63;  // 0..63 (exact % 64)
        int t_src = t_off + ts + k - 30;
        s_tile[k][ic] = (t_src >= 0 && t_src < T_mel)
            ? x_batch[(size_t)t_src * 1024 + g_base + ic]
            : 0.0f;
    }
    __syncthreads();

    // Phase 2: Coalesced write col[gi, ts, ic*31 + k] (32-bit div by constant 31 -> compiler magic multiply!)
    const size_t dst_base = ((size_t)gi * T_strip + ts) * 1984;
    for (int col_k = tid; col_k < 1984; col_k += 256) {
        int ic = col_k / 31;
        int k  = col_k - ic * 31;
        float v = s_tile[k][ic];
        if constexpr (OUT_F16) col_f16[dst_base + col_k] = __float2half_rn(v);
        else                   col_f32[dst_base + col_k] = v;
    }
}

template <bool ADD_RESIDUAL>
__global__ __launch_bounds__(256, 4)
void dit_conv_pos_scatter_mish_kernel(
        const float* __restrict__ y_grp,   // [16, T_strip, 64] F32
        const float* __restrict__ bias,    // [1024]
        float* __restrict__ dst_batch,     // [T_mel, 1024]
        int t_off, int T_strip) {
    int ts  = blockIdx.x;
    int tid = threadIdx.x; // 0..255 -> 4 contiguous channels/thread (float4!)
    int c0  = tid * 4;     // 0..1020 (all 4 channels share same group gi = c0 >> 6!)
    int gi  = c0 >> 6;
    int cg  = c0 & 63;
    const float4 y4 = *reinterpret_cast<const float4*>(y_grp + ((size_t)gi * T_strip + ts) * 64 + cg);
    const float4 b4 = *reinterpret_cast<const float4*>(bias + c0);
    float4 m4 = make_float4(mish_f(y4.x + b4.x), mish_f(y4.y + b4.y), mish_f(y4.z + b4.z), mish_f(y4.w + b4.w));
    float4* dst4 = reinterpret_cast<float4*>(dst_batch + (size_t)(t_off + ts) * 1024 + c0);
    if constexpr (ADD_RESIDUAL) {
        float4 cur = *dst4;
        *dst4 = make_float4(cur.x + m4.x, cur.y + m4.y, cur.z + m4.z, cur.w + m4.w);
    } else {
        *dst4 = m4;
    }
}

// 4a. Fused LayerNorm(eps=1e-6) + Step-Indexed AdaLN -> Direct F16 or F32 output!
//     Reads current Euler step *d_step on GPU (HIP-Graph replayable across all 10 steps!)
//     grid = N (= 2*T_mel), block = 256 (dim = 1024 -> 4 elems/thread!)
template <bool OUT_F16>
__global__ __launch_bounds__(256, 4)
void dit_layernorm_adaln_step_kernel(
        const float*   __restrict__ x,
        const float*   __restrict__ adaln_table,
        const int32_t* __restrict__ d_step,
        size_t adaln_step_stride,
        int shift_row, int scale_row,
        float*  __restrict__ out_f32,
        __half* __restrict__ out_f16) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)t * 1024);
    float4 v = x4[tid];

    float s1 = warp_reduce_sum32(v.x + v.y + v.z + v.w);
    __shared__ float sm_m[8];
    __shared__ float sm_v[8];
    __shared__ float s_mean;
    __shared__ float s_inv_std;
    if (lane == 0) sm_m[wid] = s1;
    __syncthreads();
    if (tid == 0) {
        float tot = sm_m[0]+sm_m[1]+sm_m[2]+sm_m[3]+sm_m[4]+sm_m[5]+sm_m[6]+sm_m[7];
        s_mean = tot * (1.0f / 1024.0f);
    }
    __syncthreads();
    float mean = s_mean;

    float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
    float s2 = warp_reduce_sum32(dx*dx + dy*dy + dz*dz + dw*dw);
    if (lane == 0) sm_v[wid] = s2;
    __syncthreads();
    if (tid == 0) {
        float tot = sm_v[0]+sm_v[1]+sm_v[2]+sm_v[3]+sm_v[4]+sm_v[5]+sm_v[6]+sm_v[7];
        s_inv_std = rsqrtf(tot * (1.0f / 1024.0f) + 1e-6f);
    }
    __syncthreads();
    float inv_std = s_inv_std;

    const float* adaln_s = adaln_table + (size_t)(*d_step) * adaln_step_stride;
    float4 sc = reinterpret_cast<const float4*>(adaln_s + (size_t)scale_row * 1024)[tid];
    float4 sh = reinterpret_cast<const float4*>(adaln_s + (size_t)shift_row * 1024)[tid];
    float ox = __fmaf_rn(dx * inv_std, sc.x, sh.x);
    float oy = __fmaf_rn(dy * inv_std, sc.y, sh.y);
    float oz = __fmaf_rn(dz * inv_std, sc.z, sh.z);
    float ow = __fmaf_rn(dw * inv_std, sc.w, sh.w);

    if constexpr (OUT_F16) {
        __half2* oh = reinterpret_cast<__half2*>(out_f16 + (size_t)t * 1024);
        oh[2 * tid + 0] = __floats2half2_rn(ox, oy);
        oh[2 * tid + 1] = __floats2half2_rn(oz, ow);
    } else {
        float4* o4 = reinterpret_cast<float4*>(out_f32 + (size_t)t * 1024);
        o4[tid] = make_float4(ox, oy, oz, ow);
    }
}

// 4b. Mega-Fused (Bias + Gate Residual Update on d_h) + (Next LayerNorm + Step-Indexed AdaLN -> F16/F32)!
//     Eliminates 440 bias launches + 440 gated-residual launches + 440 cast-f16 launches + 2x d_h VRAM traffic!
//     Note: y_in and out_f32 are intentionally NOT __restrict__ because Q8I (OUT_F16==false) aliases d_h_norm in-place!
template <bool OUT_F16>
__global__ __launch_bounds__(256, 4)
void dit_res_layernorm_adaln_step_kernel(
        float*         __restrict__ x,          // [N, 1024] residual stream updated in-place!
        const float*                y_in,       // [N, 1024] GEMM output (may alias out_f32 in Q8I path)
        const float*   __restrict__ y_bias,     // [1024]
        const float*   __restrict__ adaln_table,
        const int32_t* __restrict__ d_step,
        size_t adaln_step_stride,
        int gate_row, int next_shift_row, int next_scale_row,
        float*                      out_f32,    // [N, 1024] (may alias y_in in Q8I path)
        __half*        __restrict__ out_f16) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;

    const float* adaln_s = adaln_table + (size_t)(*d_step) * adaln_step_stride;
    float4* x4 = reinterpret_cast<float4*>(x + (size_t)t * 1024);
    const float4* y4 = reinterpret_cast<const float4*>(y_in + (size_t)t * 1024);
    float4 xv = x4[tid];
    float4 yv = y4[tid];
    float4 bv = reinterpret_cast<const float4*>(y_bias)[tid];
    float4 gv = reinterpret_cast<const float4*>(adaln_s + (size_t)gate_row * 1024)[tid];

    // Residual update in registers -> write back to d_h once!
    float4 v = make_float4(
        __fmaf_rn(yv.x + bv.x, gv.x, xv.x),
        __fmaf_rn(yv.y + bv.y, gv.y, xv.y),
        __fmaf_rn(yv.z + bv.z, gv.z, xv.z),
        __fmaf_rn(yv.w + bv.w, gv.w, xv.w));
    x4[tid] = v;

    // Immediately compute next LayerNorm + AdaLN from registers (zero re-read of d_h!)
    float s1 = warp_reduce_sum32(v.x + v.y + v.z + v.w);
    __shared__ float sm_m[8];
    __shared__ float sm_v[8];
    __shared__ float s_mean;
    __shared__ float s_inv_std;
    if (lane == 0) sm_m[wid] = s1;
    __syncthreads();
    if (tid == 0) {
        float tot = sm_m[0]+sm_m[1]+sm_m[2]+sm_m[3]+sm_m[4]+sm_m[5]+sm_m[6]+sm_m[7];
        s_mean = tot * (1.0f / 1024.0f);
    }
    __syncthreads();
    float mean = s_mean;

    float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
    float s2 = warp_reduce_sum32(dx*dx + dy*dy + dz*dz + dw*dw);
    if (lane == 0) sm_v[wid] = s2;
    __syncthreads();
    if (tid == 0) {
        float tot = sm_v[0]+sm_v[1]+sm_v[2]+sm_v[3]+sm_v[4]+sm_v[5]+sm_v[6]+sm_v[7];
        s_inv_std = rsqrtf(tot * (1.0f / 1024.0f) + 1e-6f);
    }
    __syncthreads();
    float inv_std = s_inv_std;

    float4 sc = reinterpret_cast<const float4*>(adaln_s + (size_t)next_scale_row * 1024)[tid];
    float4 sh = reinterpret_cast<const float4*>(adaln_s + (size_t)next_shift_row * 1024)[tid];
    float ox = __fmaf_rn(dx * inv_std, sc.x, sh.x);
    float oy = __fmaf_rn(dy * inv_std, sc.y, sh.y);
    float oz = __fmaf_rn(dz * inv_std, sc.z, sh.z);
    float ow = __fmaf_rn(dw * inv_std, sc.w, sh.w);

    if constexpr (OUT_F16) {
        __half2* oh = reinterpret_cast<__half2*>(out_f16 + (size_t)t * 1024);
        oh[2 * tid + 0] = __floats2half2_rn(ox, oy);
        oh[2 * tid + 1] = __floats2half2_rn(oz, ow);
    } else {
        float4* o4 = reinterpret_cast<float4*>(out_f32 + (size_t)t * 1024);
        o4[tid] = make_float4(ox, oy, oz, ow);
    }
}

// 5. Fused QKV Bias + Head-0 NORMAL RoPE (FP32) + Head-Major Contiguous FP16 Pack!
//    Reads d_qkv [2*T_mel, 3072] F32 ONCE, adds qkv_b[3072], rotates Head 0 Q/K in FP32,
//    and writes contiguous head-major [2, 16, T_mel, 64] FP16 for 3x faster FlashAttention-2!
//    grid = dim3(16, T_mel, 2), block = 32 (1 warp = 1 head of 1 token = 64 dims!)
__global__ __launch_bounds__(32, 16)
void dit_qkv_bias_rope_pack_f16_kernel(
        const float* __restrict__ qkv,    // [2*T_mel, 3072]
        const float* __restrict__ qkv_b,  // [3072]
        __half*      __restrict__ q_f16,  // [2, 16, T_mel, 64]
        __half*      __restrict__ k_f16,  // [2, 16, T_mel, 64]
        __half*      __restrict__ v_f16,  // [2, 16, T_mel, 64]
        int T_mel) {
    int h = blockIdx.x;   // 0..15
    int t = blockIdx.y;   // 0..T_mel-1
    int b = blockIdx.z;   // 0..1
    int i = threadIdx.x;  // 0..31 -> pair (2*i, 2*i+1)

    const int d_off = h * 64 + 2 * i;
    const float* row = qkv + (size_t)(b * T_mel + t) * 3072;
    float2 qv = *reinterpret_cast<const float2*>(row + d_off);
    float2 qb = *reinterpret_cast<const float2*>(qkv_b + d_off);
    float2 kv = *reinterpret_cast<const float2*>(row + 1024 + d_off);
    float2 kb = *reinterpret_cast<const float2*>(qkv_b + 1024 + d_off);
    float2 vv = *reinterpret_cast<const float2*>(row + 2048 + d_off);
    float2 vb = *reinterpret_cast<const float2*>(qkv_b + 2048 + d_off);

    float q0 = qv.x + qb.x, q1 = qv.y + qb.y;
    float k0 = kv.x + kb.x, k1 = kv.y + kb.y;
    float v0 = vv.x + vb.x, v1 = vv.y + vb.y;

    // Exact CosyVoice3 RoPE: NORMAL RoPE on Head 0 ONLY (dims 0..63), freq_base = 10000.0f!
    if (h == 0) {
        float freq = powf(10000.0f, -2.0f * (float)i / 64.0f);
        float sn, cs;
        sincosf((float)t * freq, &sn, &cs);
        float rq0 = q0 * cs - q1 * sn, rq1 = q0 * sn + q1 * cs;
        float rk0 = k0 * cs - k1 * sn, rk1 = k0 * sn + k1 * cs;
        q0 = rq0; q1 = rq1;
        k0 = rk0; k1 = rk1;
    }

    const size_t dst_off = ((size_t)(b * 16 + h) * T_mel + t) * 64 + 2 * i;
    *reinterpret_cast<__half2*>(q_f16 + dst_off) = __floats2half2_rn(q0, q1);
    *reinterpret_cast<__half2*>(k_f16 + dst_off) = __floats2half2_rn(k0, k1);
    *reinterpret_cast<__half2*>(v_f16 + dst_off) = __floats2half2_rn(v0, v1);
}

// 6. 8-Warp Contiguous Head-Major FP16 Bidirectional FlashAttention-2 WMMA (RDNA 4 + RDNA 3, 100% FP32 Acc!)
//    128 Q-rows/CTA (2x fewer K/V global reads!) + combined 32-KV single-rescale online softmax (2x fewer O rescalings!)
//    grid = dim3((T_mel + 127) / 128, 16, 2), block = 256 (8 warps x 16 query tokens = 128 Q/CTA)
//    LDS: sK[32][72] (4.6 KB) + sV_T[64][40] (5.1 KB) = 9.7 KB -> 0 spills!
template <bool OUT_F16>
__global__ __launch_bounds__(256, 2)
void dit_flash_attn_wmma_packed_kernel(
        const __half* __restrict__ q_f16,   // [2, 16, T_mel, 64]
        const __half* __restrict__ k_f16,   // [2, 16, T_mel, 64]
        const __half* __restrict__ v_f16,   // [2, 16, T_mel, 64]
        float*        __restrict__ out_f32, // [2*T_mel, 1024] (when !OUT_F16)
        __half*       __restrict__ out_f16, // [2*T_mel, 1024] (when OUT_F16)
        int T_mel) {
#if defined(__HIP_DEVICE_COMPILE__) && (RDNA_CV3_GFX12 || RDNA_CV3_GFX11)
    int q_blk = blockIdx.x;
    int h     = blockIdx.y; // 0..15
    int b     = blockIdx.z; // 0..1
    int tid   = threadIdx.x;
    int wid   = tid >> 5;   // 0..7
    int lane  = tid & 31;
    int ln_r  = lane & 15;
    int ln_h  = lane >> 4;

    int q_wave0 = q_blk * 128 + wid * 16;
    int t_q = q_wave0 + ln_r;
    const size_t bh_base = (size_t)(b * 16 + h) * T_mel * 64;
    const __half* q_head = q_f16 + bh_base;
    const __half* k_head = k_f16 + bh_base;
    const __half* v_head = v_f16 + bh_base;

#if RDNA_CV3_GFX12
    cv3_v8h Q_reg[4];
    if (t_q < T_mel) {
        const __half* qp = q_head + (size_t)t_q * 64;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            Q_reg[dt] = *reinterpret_cast<const cv3_v8h*>(qp + dt * 16 + ln_h * 8);
        }
    } else {
        cv3_v8h z = {0,0,0,0,0,0,0,0};
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) Q_reg[dt] = z;
    }
#elif RDNA_CV3_GFX11
    cv3_v16h Q_reg[4];
    if (t_q < T_mel) {
        const __half* qp = q_head + (size_t)t_q * 64;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            Q_reg[dt] = *reinterpret_cast<const cv3_v16h*>(qp + dt * 16);
        }
    } else {
        cv3_v16h z = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) Q_reg[dt] = z;
    }
#endif

    cv3_v8f O_acc[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O_acc[dt] = {0,0,0,0,0,0,0,0};
    float m_run = -1e30f;
    float l_run = 0.0f;

    // 32-byte aligned LDS with 32-byte-multiple row strides (160B & 96B) so gfx11 cv3_v16h loads are ALWAYS 32B-aligned!
    alignas(32) __shared__ __half sK[32][80];
    alignas(32) __shared__ __half sV_T[64][48];

    constexpr float LOG2E_OVER_8 = 1.4426950408889634f * 0.125f;
    const __half2 h2_zero = __floats2half2_rn(0.0f, 0.0f);

    for (int kv0 = 0; kv0 < T_mel; kv0 += 32) {
        // 8 warps cooperatively load 32 KV rows -> only 4 rows/warp (2x less load work per warp!)
#pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int t32 = wid * 4 + iter;
            int tk = kv0 + t32;
            int d0 = lane * 2;
            __half2 kh = h2_zero, vh = h2_zero;
            if (tk < T_mel) {
                kh = *reinterpret_cast<const __half2*>(k_head + (size_t)tk * 64 + d0);
                vh = *reinterpret_cast<const __half2*>(v_head + (size_t)tk * 64 + d0);
            }
            *reinterpret_cast<__half2*>(&sK[t32][d0]) = kh;
            sV_T[d0 + 0][t32] = __low2half(vh);
            sV_T[d0 + 1][t32] = __high2half(vh);
        }
        __syncthreads();

        if (q_wave0 < T_mel) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int kv_off = sub * 16;
                int kv_start = kv0 + kv_off;
                if (kv_start >= T_mel) break;

                cv3_v8f S_acc = {0,0,0,0,0,0,0,0};
#if RDNA_CV3_GFX12
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    cv3_v8h vk = *reinterpret_cast<const cv3_v8h*>(__builtin_assume_aligned(&sK[kv_off + ln_r][dt * 16 + ln_h * 8], 16));
                    S_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vk, Q_reg[dt], S_acc);
                }
#elif RDNA_CV3_GFX11
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    cv3_v16h vk = *reinterpret_cast<const cv3_v16h*>(__builtin_assume_aligned(&sK[kv_off + ln_r][dt * 16], 32));
                    S_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vk, Q_reg[dt], S_acc);
                }
#endif

                float m_tile = -1e30f;
                bool tail = (kv_start + 16 > T_mel);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int k_pos = kv_start + wmma_out_row(i, ln_h);
                    float s = (!tail || k_pos < T_mel) ? (S_acc[i] * LOG2E_OVER_8) : -1e30f;
                    S_acc[i] = s;
                    m_tile = fmaxf(m_tile, s);
                }
                m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));

                float m_new = fmaxf(m_run, m_tile);
                float alpha = (m_new > m_run) ? exp2f(m_run - m_new) : 1.0f;
                float p_f[8];
                float l_tile = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float p = (S_acc[i] > -1e20f) ? exp2f(S_acc[i] - m_new) : 0.0f;
                    p_f[i] = p;
                    l_tile += p;
                }
                l_tile += __shfl_xor(l_tile, 16, 32);
                l_run = l_run * alpha + l_tile;
                bool any_rescale = (__ballot(m_new > m_run) != 0);
                m_run = m_new;

                if (any_rescale) {
#pragma unroll
                    for (int dt = 0; dt < 4; ++dt)
#pragma unroll
                        for (int i = 0; i < 8; ++i) O_acc[dt][i] *= alpha;
                }

#if RDNA_CV3_GFX12
                cv3_v8h P_vec = { (_Float16)p_f[0], (_Float16)p_f[1], (_Float16)p_f[2], (_Float16)p_f[3],
                                  (_Float16)p_f[4], (_Float16)p_f[5], (_Float16)p_f[6], (_Float16)p_f[7] };
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    cv3_v8h vv = *reinterpret_cast<const cv3_v8h*>(__builtin_assume_aligned(&sV_T[dt * 16 + ln_r][kv_off + ln_h * 8], 16));
                    O_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vv, P_vec, O_acc[dt]);
                }
#elif RDNA_CV3_GFX11
                cv3_v16h P16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float partner = __shfl_xor(p_f[i], 16, 32);
                    P16[2 * i + 0] = (_Float16)((ln_h == 0) ? p_f[i] : partner);
                    P16[2 * i + 1] = (_Float16)((ln_h == 0) ? partner : p_f[i]);
                }
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    cv3_v16h vv = *reinterpret_cast<const cv3_v16h*>(__builtin_assume_aligned(&sV_T[dt * 16 + ln_r][kv_off], 32));
                    O_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vv, P16, O_acc[dt]);
                }
#endif
            }
        }
        __syncthreads();
    }

    if (t_q < T_mel) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        const size_t row_off = (size_t)(b * T_mel + t_q) * 1024 + h * 64;
        if constexpr (OUT_F16) {
            __half* dst_row = out_f16 + row_off;
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst_row[dt * 16 + wmma_out_row(i, ln_h)] = __float2half_rn(O_acc[dt][i] * inv_l);
                }
            }
        } else {
            float* dst_row = out_f32 + row_off;
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dst_row[dt * 16 + wmma_out_row(i, ln_h)] = O_acc[dt][i] * inv_l;
                }
            }
        }
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    #error "dit_flash_attn_wmma_packed_kernel requires RDNA 3 (gfx11xx) or RDNA 4 (gfx12xx)"
#endif
}

// 7. Fused Vectorized (Bias + Sacred Invariant #4 EXACT erf-based GELU + Optional F16 Output!)
//    grid = N, block = 256 (dim = 2048 -> 2 x float4 = 8 elems/thread, ZERO 64-bit modulo!)
template <bool OUT_F16>
__global__ __launch_bounds__(256, 4)
void dit_bias_gelu_erf_kernel(
        float*       __restrict__ x_f32,   // [N, 2048] (in-place when !OUT_F16)
        const float* __restrict__ bias,    // [2048]
        __half*      __restrict__ out_f16) // [N, 2048] (when OUT_F16)
{
    int t = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    const float4* x4 = reinterpret_cast<const float4*>(x_f32 + (size_t)t * 2048);
    const float4* b4 = reinterpret_cast<const float4*>(bias);

    float4 a = x4[tid];
    float4 ba = b4[tid];
    float4 c = x4[tid + 256];
    float4 bc = b4[tid + 256];

    float ax = gelu_erf_f(a.x + ba.x), ay = gelu_erf_f(a.y + ba.y);
    float az = gelu_erf_f(a.z + ba.z), aw = gelu_erf_f(a.w + ba.w);
    float cx = gelu_erf_f(c.x + bc.x), cy = gelu_erf_f(c.y + bc.y);
    float cz = gelu_erf_f(c.z + bc.z), cw = gelu_erf_f(c.w + bc.w);

    if constexpr (OUT_F16) {
        __half2* o2 = reinterpret_cast<__half2*>(out_f16 + (size_t)t * 2048);
        o2[2 * tid + 0] = __floats2half2_rn(ax, ay);
        o2[2 * tid + 1] = __floats2half2_rn(az, aw);
        o2[2 * (tid + 256) + 0] = __floats2half2_rn(cx, cy);
        o2[2 * (tid + 256) + 1] = __floats2half2_rn(cz, cw);
    } else {
        float4* o4 = reinterpret_cast<float4*>(x_f32 + (size_t)t * 2048);
        o4[tid]       = make_float4(ax, ay, az, aw);
        o4[tid + 256] = make_float4(cx, cy, cz, cw);
    }
}

// 8. Fused (proj_out bias + Step-Indexed CFG Euler Update)!
//    (1 + cfg) * (c0 + b) - cfg * (c1 + b) == (1 + cfg)*c0 - cfg*c1 + b
//    grid = dim3(T_mel), block = 80 -> 1 thread/channel, ZERO 64-bit divmod!
__global__ __launch_bounds__(80, 8)
void dit_cfg_euler_update_step_kernel(
        float*         __restrict__ x,          // [T_mel, 80]
        const float*   __restrict__ dphi,       // [2*T_mel, 80] (without proj_out bias)
        const float*   __restrict__ proj_bias,  // [80]
        const float*   __restrict__ d_t_span,   // [diffusion_steps + 1]
        const int32_t* __restrict__ d_step,
        float cfg_rate, int T_mel) {
    int t = blockIdx.x;
    int d = threadIdx.x; // 0..79
    int s = *d_step;
    float dt = d_t_span[s + 1] - d_t_span[s];
    size_t idx = (size_t)t * 80 + d;
    size_t tot = (size_t)T_mel * 80;
    float b  = proj_bias ? proj_bias[d] : 0.0f;
    float c0 = dphi[idx] + b;
    float c1 = dphi[tot + idx] + b;
    float v  = (1.0f + cfg_rate) * c0 - cfg_rate * c1;
    x[idx] = __fmaf_rn(v, dt, x[idx]);
}

// ============================================================================
// Flow Matching DiT Engine Context (Fused Kernels + 4-Entry Step HIP Graph Cache!)
// ============================================================================
struct DitBlockPtrs {
    const Rcv3Tensor* qkv_w = nullptr;
    const float* qkv_b = nullptr;
    const Rcv3Tensor* out_w = nullptr;
    const float* out_b = nullptr;
    const Rcv3Tensor* ff0_w = nullptr;
    const float* ff0_b = nullptr;
    const Rcv3Tensor* ff2_w = nullptr;
    const float* ff2_b = nullptr;
};

struct DitStepGraphEntry {
    int T_mel = 0;
    void* scratch_base = nullptr;
    bool is_f16 = false;
    uint64_t lru = 0;
    hipGraphExec_t exec = nullptr;
};

struct DitEngine {
    const Rcv3Model* model = nullptr;
    rocblas_handle rb = nullptr;
    hipStream_t stream = nullptr;
    int max_mel = 2048; // supports up to ~40s utterance in one pass!

    // Weights
    const float* d_input_emb = nullptr; // [6561, 80]
    const Rcv3Tensor* t_spk_w = nullptr;
    const float* d_spk_b = nullptr;
    const float* d_pl_w1 = nullptr;
    const float* d_pl_b1 = nullptr;
    const float* d_pl_w2 = nullptr;
    const float* d_pl_b2 = nullptr;

    const float* d_adaln_table = nullptr; // [10, 134, 1024] F32
    const Rcv3Tensor* t_in_proj_w = nullptr;
    const float* d_in_proj_b = nullptr;
    const Rcv3Tensor* t_cp_w1 = nullptr;
    const Rcv3Tensor* t_cp_w2 = nullptr;
    const float* d_cp_b1 = nullptr;
    const float* d_cp_b2 = nullptr;
    // Optional F32 copies of conv_pos weights (used only if F16 ConvPos disabled or weights are F32)
    float* d_cp_w1_f32 = nullptr;
    float* d_cp_w2_f32 = nullptr;
    bool conv_pos_use_f16_wmma = true; // F16xF16->F32 WMMA (100% FP32 accumulation!)

    const Rcv3Tensor* t_proj_out_w = nullptr;
    const float* d_proj_out_b = nullptr;
    std::vector<DitBlockPtrs> blocks;

    // Tiny persistent control block for HIP Graph step indexing (128 B VRAM)
    void*    d_dit_ctrl    = nullptr;
    int32_t* d_step_idx    = nullptr;
    float*   d_t_span      = nullptr;
    int32_t* h_step_pinned = nullptr;

    // 4-entry LRU HIP Graph cache for single-Euler-step replay (caches Chunk 1/2/3 + last utterance!)
    static constexpr int GRAPH_CACHE_CAP = 4;
    DitStepGraphEntry graph_cache[GRAPH_CACHE_CAP];
    uint64_t graph_lru_clock = 0;
    void* bound_scratch = nullptr;

    // Scratch buffers (bindable to external shared slab!)
    int32_t* d_toks    = nullptr; // [max_mel]
    float* d_spk_in    = nullptr; // [192]
    float* d_spk_norm  = nullptr; // [192]
    float* d_spks      = nullptr; // [80]
    float* d_tok_emb   = nullptr; // [max_mel, 80]
    float* d_pl_h1     = nullptr; // [max_mel, 1024]
    float* d_mu        = nullptr; // [max_mel, 80]
    float* d_conds     = nullptr; // [max_mel, 80]
    float* d_x_mel     = nullptr; // [max_mel, 80]
    float* d_cfg_320   = nullptr; // [2*max_mel, 320]
    float* d_h         = nullptr; // [2*max_mel, 1024]
    float* d_h_norm    = nullptr; // [2*max_mel, 1024]
    float* d_qkv       = nullptr; // [2*max_mel, 3072]
    float* d_attn_out  = nullptr; // [2*max_mel, 1024]
    float* d_ffn_mid   = nullptr; // [2*max_mel, 2048] (also aliases packed Q/K/V FP16 during Attn!)
    float* d_dphi      = nullptr; // [2*max_mel, 80]
    // ConvPos strip-tiled im2col scratch (256 frames x 16 groups x 1984, aliased with d_qkv+d_ffn!)
    float* d_cp_tmp    = nullptr; // [max_mel, 1024]
    float* d_cp_col    = nullptr; // [16, 256, 1984] F32 or F16
    float* d_cp_ygrp   = nullptr; // [16, 256, 64]
    __half* d_x_f16    = nullptr; // [2*max_mel, 2048]
    int8_t* d_x_i8     = nullptr; // [2*max_mel, 2048]
    float*  d_x_sc     = nullptr; // [32, 2*max_mel]

    void* owned_scratch = nullptr;

    // Streaming seam state (Sacred Invariant #5: emitted_mel_frames lock + cosine lookahead crossfade!)
    std::vector<float> flow_cache;
    uint32_t emitted_mel_frames = 0;

    static constexpr int CP_STRIP = 256;

    void invalidate_graphs() {
        for (int i = 0; i < GRAPH_CACHE_CAP; ++i) {
            if (graph_cache[i].exec) {
                (void)hipGraphExecDestroy(graph_cache[i].exec);
                graph_cache[i].exec = nullptr;
            }
            graph_cache[i].T_mel = 0;
            graph_cache[i].scratch_base = nullptr;
        }
    }

    static size_t required_scratch_bytes(int max_m = 2048) {
        auto a256 = [](size_t n) { return (n + 255ull) & ~255ull; };
        size_t s = 0;
        s += a256((size_t)max_m * 4);              // d_toks
        s += a256(192 * 4) * 2 + a256(80 * 4);     // d_spk_in, d_spk_norm, d_spks
        s += a256((size_t)max_m * 80 * 4) * 4;     // d_tok_emb, d_mu, d_conds, d_x_mel
        s += a256((size_t)max_m * 1024 * 4);       // d_pl_h1 / d_cp_tmp
        s += a256((size_t)2 * max_m * 320 * 4);    // d_cfg_320
        s += a256((size_t)2 * max_m * 1024 * 4);   // d_h
        s += a256((size_t)2 * max_m * 1024 * 4);   // d_h_norm
        s += a256((size_t)2 * max_m * 1024 * 4);   // d_attn_out
        s += a256((size_t)2 * max_m * 80 * 4);     // d_dphi
        size_t sz_dit = a256((size_t)2 * max_m * 3072 * 4) + a256((size_t)2 * max_m * 2048 * 4);
        size_t sz_cp  = a256((size_t)16 * CP_STRIP * 1984 * 4) + a256((size_t)16 * CP_STRIP * 64 * 4);
        s += std::max(sz_dit, sz_cp);
        s += a256((size_t)2 * max_m * 2048 * 2);   // d_x_f16
        s += a256((size_t)2 * max_m * 2048 * 1);   // d_x_i8
        s += a256((size_t)2 * max_m * 32 * 4);     // d_x_sc
        return s;
    }

    void bind_scratch(void* slab, int max_m = 2048) {
        if (slab != bound_scratch || max_m != max_mel) {
            invalidate_graphs();
        }
        bound_scratch = slab;
        max_mel = max_m;
        auto a256 = [](size_t n) { return (n + 255ull) & ~255ull; };
        uint8_t* p = static_cast<uint8_t*>(slab);
        auto take = [&](size_t bytes) -> void* { void* r = p; p += a256(bytes); return r; };

        d_toks     = (int32_t*)take((size_t)max_m * 4);
        d_spk_in   = (float*)take(192 * 4);
        d_spk_norm = (float*)take(192 * 4);
        d_spks     = (float*)take(80 * 4);
        d_tok_emb  = (float*)take((size_t)max_m * 80 * 4);
        d_mu       = (float*)take((size_t)max_m * 80 * 4);
        d_conds    = (float*)take((size_t)max_m * 80 * 4);
        d_x_mel    = (float*)take((size_t)max_m * 80 * 4);
        d_pl_h1    = (float*)take((size_t)max_m * 1024 * 4);
        d_cp_tmp   = d_pl_h1; // non-overlapping lifetime!
        d_cfg_320  = (float*)take((size_t)2 * max_m * 320 * 4);
        d_h        = (float*)take((size_t)2 * max_m * 1024 * 4);
        d_h_norm   = (float*)take((size_t)2 * max_m * 1024 * 4);
        d_attn_out = (float*)take((size_t)2 * max_m * 1024 * 4);
        d_dphi     = (float*)take((size_t)2 * max_m * 80 * 4);

        size_t sz_dit = a256((size_t)2 * max_m * 3072 * 4) + a256((size_t)2 * max_m * 2048 * 4);
        size_t sz_cp  = a256((size_t)16 * CP_STRIP * 1984 * 4) + a256((size_t)16 * CP_STRIP * 64 * 4);
        uint8_t* ubase = (uint8_t*)take(std::max(sz_dit, sz_cp));
        d_qkv      = (float*)ubase;
        d_ffn_mid  = (float*)(ubase + a256((size_t)2 * max_m * 3072 * 4));
        d_cp_col   = (float*)ubase;
        d_cp_ygrp  = (float*)(ubase + a256((size_t)16 * CP_STRIP * 1984 * 4));

        d_x_f16    = (__half*)take((size_t)2 * max_m * 2048 * 2);
        d_x_i8     = (int8_t*)take((size_t)2 * max_m * 2048 * 1);
        d_x_sc     = (float*)take((size_t)2 * max_m * 32 * 4);
    }

    void init(const Rcv3Model& m, rocblas_handle rb_h, hipStream_t st, void* external_scratch = nullptr, int max_m = 2048) {
        const auto& c = m.cfg;
        if (c.dit_dim != 1024 || c.dit_heads != 16 || c.dit_ffn != 2048 || c.dit_depth < 1 || c.dit_depth > 256 ||
            c.token_mel_ratio != 2 || c.diffusion_steps < 1 || c.diffusion_steps > 1024 ||
            c.t_span.size() < static_cast<size_t>(c.diffusion_steps) + 1ull) {
            throw std::runtime_error("Unsupported Flow DiT architecture geometry or diffusion_steps");
        }
        model = &m;
        rb = rb_h;
        stream = st;
        max_mel = max_m;

        const auto& t_inp_emb = m.get("flow.input_embedding.weight");
        if (!t_inp_emb.vram_resident || !t_inp_emb.dev_ptr || t_inp_emb.dtype != RCV3_DTYPE_F32 ||
            t_inp_emb.ndims != 2 || t_inp_emb.ne[0] < 6561ull || t_inp_emb.ne[1] != 80ull ||
            t_inp_emb.nbytes != t_inp_emb.ne[0] * 80ull * sizeof(float)) {
            throw std::runtime_error("Flow input_embedding.weight residency/dtype/shape invalid");
        }
        d_input_emb   = m.dev<float>("flow.input_embedding.weight");
        t_spk_w       = &m.get("flow.spk_affine.weight");
        d_spk_b       = m.dev<float>("flow.spk_affine.bias");
        cv3_validate_linear_tensor(*t_spk_w, 80, 192, true);
        cv3_validate_f32_1d_tensor(m.get("flow.spk_affine.bias"), 80);

        const auto& t_pl_w1 = m.get("flow.pre_lookahead.conv1.weight");
        if (!t_pl_w1.vram_resident || !t_pl_w1.dev_ptr || t_pl_w1.dtype != RCV3_DTYPE_F32 ||
            t_pl_w1.ndims != 3 || t_pl_w1.ne[0] != 1024ull || t_pl_w1.ne[1] != 80ull || t_pl_w1.ne[2] != 4ull ||
            t_pl_w1.nbytes != 1024ull * 80ull * 4ull * sizeof(float)) {
            throw std::runtime_error("Flow pre_lookahead.conv1.weight residency/dtype/shape invalid");
        }
        cv3_validate_f32_1d_tensor(m.get("flow.pre_lookahead.conv1.bias"), 1024);
        const auto& t_pl_w2 = m.get("flow.pre_lookahead.conv2.weight");
        if (!t_pl_w2.vram_resident || !t_pl_w2.dev_ptr || t_pl_w2.dtype != RCV3_DTYPE_F32 ||
            t_pl_w2.ndims != 3 || t_pl_w2.ne[0] != 80ull || t_pl_w2.ne[1] != 1024ull || t_pl_w2.ne[2] != 3ull ||
            t_pl_w2.nbytes != 80ull * 1024ull * 3ull * sizeof(float)) {
            throw std::runtime_error("Flow pre_lookahead.conv2.weight residency/dtype/shape invalid");
        }
        cv3_validate_f32_1d_tensor(m.get("flow.pre_lookahead.conv2.bias"), 80);
        d_pl_w1       = m.dev<float>("flow.pre_lookahead.conv1.weight");
        d_pl_b1       = m.dev<float>("flow.pre_lookahead.conv1.bias");
        d_pl_w2       = m.dev<float>("flow.pre_lookahead.conv2.weight");
        d_pl_b2       = m.dev<float>("flow.pre_lookahead.conv2.bias");

        const auto& t_adaln = m.get("dit.adaln_table");
        const size_t min_adaln_elems = static_cast<size_t>(c.diffusion_steps) * (static_cast<size_t>(c.dit_depth) * 6ull + 2ull) * 1024ull;
        if (!t_adaln.vram_resident || !t_adaln.dev_ptr || t_adaln.dtype != RCV3_DTYPE_F32 || t_adaln.nbytes < min_adaln_elems * sizeof(float))
            throw std::runtime_error("Flow DiT adaln_table residency or size invalid");
        d_adaln_table = m.dev<float>("dit.adaln_table");
        t_in_proj_w   = &m.get("dit.input_proj.weight");
        d_in_proj_b   = m.dev<float>("dit.input_proj.bias");
        cv3_validate_linear_tensor(*t_in_proj_w, 1024, 320, true);
        cv3_validate_f32_1d_tensor(m.get("dit.input_proj.bias"), 1024);
        t_cp_w1       = &m.get("dit.conv_pos.conv1.weight");
        t_cp_w2       = &m.get("dit.conv_pos.conv2.weight");
        d_cp_b1       = m.dev<float>("dit.conv_pos.conv1.bias");
        d_cp_b2       = m.dev<float>("dit.conv_pos.conv2.bias");
        cv3_validate_f32_1d_tensor(m.get("dit.conv_pos.conv1.bias"), 1024);
        cv3_validate_f32_1d_tensor(m.get("dit.conv_pos.conv2.bias"), 1024);
        t_proj_out_w  = &m.get("dit.proj_out.weight");
        d_proj_out_b  = m.dev<float>("dit.proj_out.bias");
        cv3_validate_linear_tensor(*t_proj_out_w, 80, 1024, true);
        cv3_validate_f32_1d_tensor(m.get("dit.proj_out.bias"), 80);

        // Promote ConvPosEmbed weights to F32 once at init (16 MB total -> 100% FP32 SGEMM, Sacred Invariant #3!
        // Empirically both faster AND higher precision than F16 strided batched GEMM on ROCm 10.2!)
        conv_pos_use_f16_wmma = false;
        {
            auto promote_f16_to_f32 = [&](const Rcv3Tensor* t, float*& dst) {
                const size_t need_elems = 16ull * 64ull * 1984ull;
                if (t->dtype == RCV3_DTYPE_F32) {
                    if (!t->vram_resident || !t->dev_ptr || t->nbytes != need_elems * sizeof(float))
                        throw std::runtime_error("Flow DiT conv_pos F32 weight residency/size mismatch");
                    dst = nullptr;
                    return;
                }
                if (t->dtype != RCV3_DTYPE_F16 || !t->host_ptr || t->nbytes != need_elems * sizeof(__half))
                    throw std::runtime_error("Flow DiT conv_pos F16 weight size mismatch");
                std::vector<float> tmp(need_elems);
                const __half* hp = reinterpret_cast<const __half*>(t->host_ptr);
                for (size_t i = 0; i < need_elems; ++i) tmp[i] = __half2float(hp[i]);
                HIP_CHECK(hipMalloc(&dst, need_elems * sizeof(float)));
                HIP_CHECK(hipMemcpy(dst, tmp.data(), need_elems * sizeof(float), hipMemcpyHostToDevice));
            };
            promote_f16_to_f32(t_cp_w1, d_cp_w1_f32);
            promote_f16_to_f32(t_cp_w2, d_cp_w2_f32);
        }

        // Persistent control buffer dynamically sized for c.diffusion_steps + 1 (supports any schedule <= 1024 steps!)
        const size_t t_span_elems = static_cast<size_t>(c.diffusion_steps) + 1ull;
        const size_t ctrl_bytes = 64ull + t_span_elems * sizeof(float);
        HIP_CHECK(hipMalloc(&d_dit_ctrl, ctrl_bytes));
        d_step_idx = reinterpret_cast<int32_t*>(d_dit_ctrl);
        d_t_span   = reinterpret_cast<float*>(static_cast<uint8_t*>(d_dit_ctrl) + 64);
        HIP_CHECK(hipMemcpy(d_t_span, c.t_span.data(), t_span_elems * sizeof(float), hipMemcpyHostToDevice));
        HIP_CHECK(hipHostMalloc(&h_step_pinned, static_cast<size_t>(c.diffusion_steps) * sizeof(int32_t)));
        for (int i = 0; i < c.diffusion_steps; ++i) h_step_pinned[i] = i;

        blocks.resize(c.dit_depth);
        uint32_t expected_blk_dtype = 0xFFFFFFFFu;
        for (int b = 0; b < c.dit_depth; ++b) {
            std::string p = "dit.B" + std::to_string(b);
            blocks[b].qkv_w = &m.get(p + ".qkv.weight");
            blocks[b].qkv_b = m.dev<float>(p + ".qkv.bias");
            blocks[b].out_w = &m.get(p + ".out.weight");
            blocks[b].out_b = m.dev<float>(p + ".out.bias");
            blocks[b].ff0_w = &m.get(p + ".ff0.weight");
            blocks[b].ff0_b = m.dev<float>(p + ".ff0.bias");
            blocks[b].ff2_w = &m.get(p + ".ff2.weight");
            blocks[b].ff2_b = m.dev<float>(p + ".ff2.bias");
            cv3_validate_linear_tensor(*blocks[b].qkv_w, 3072, 1024, false);
            cv3_validate_f32_1d_tensor(m.get(p + ".qkv.bias"), 3072);
            cv3_validate_linear_tensor(*blocks[b].out_w, 1024, 1024, false);
            cv3_validate_f32_1d_tensor(m.get(p + ".out.bias"), 1024);
            cv3_validate_linear_tensor(*blocks[b].ff0_w, 2048, 1024, false);
            cv3_validate_f32_1d_tensor(m.get(p + ".ff0.bias"), 2048);
            cv3_validate_linear_tensor(*blocks[b].ff2_w, 1024, 2048, false);
            cv3_validate_f32_1d_tensor(m.get(p + ".ff2.bias"), 1024);
            const Rcv3Tensor* ws[4] = { blocks[b].qkv_w, blocks[b].out_w, blocks[b].ff0_w, blocks[b].ff2_w };
            for (const Rcv3Tensor* wt : ws) {
                if (expected_blk_dtype == 0xFFFFFFFFu) expected_blk_dtype = wt->dtype;
                else if (wt->dtype != expected_blk_dtype)
                    throw std::runtime_error("Flow DiT mixed F16/Q8I block dtypes are unsupported");
            }
        }

        if (external_scratch) {
            bind_scratch(external_scratch, max_m);
        } else {
            HIP_CHECK(hipMalloc(&owned_scratch, required_scratch_bytes(max_m)));
            bind_scratch(owned_scratch, max_m);
        }
    }

    // Run F32-accumulated g=16 ConvPosEmbed on one batch slice [T_mel, 1024]
    void run_conv_pos_one_batch(float* d_h_batch, int T_mel) {
        float alpha = 1.0f, beta = 0.0f;
        __half* d_cp_col_f16 = reinterpret_cast<__half*>(d_cp_col);

        auto run_conv_pass = [&](const float* x_src, float* y_dst, const Rcv3Tensor* tw, const float* dw_f32, const float* bias, bool add_res) {
            for (int t0 = 0; t0 < T_mel; t0 += CP_STRIP) {
                int ts = std::min(CP_STRIP, T_mel - t0);
                dim3 gr_im(ts, 16);
                if (conv_pos_use_f16_wmma) {
                    dit_conv_pos_im2col_strip_kernel<true><<<gr_im, 256, 0, stream>>>(x_src, nullptr, d_cp_col_f16, T_mel, t0, ts);
                    ROCBLAS_CHECK(rocblas_gemm_strided_batched_ex(
                        rb, rocblas_operation_transpose, rocblas_operation_none,
                        64, ts, 1984, &alpha,
                        tw->dev_ptr,  rocblas_datatype_f16_r, 1984, 64LL * 1984,
                        d_cp_col_f16, rocblas_datatype_f16_r, 1984, (long long)ts * 1984,
                        &beta,
                        d_cp_ygrp,    rocblas_datatype_f32_r, 64,   (long long)ts * 64,
                        d_cp_ygrp,    rocblas_datatype_f32_r, 64,   (long long)ts * 64,
                        16, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
                } else {
                    dit_conv_pos_im2col_strip_kernel<false><<<gr_im, 256, 0, stream>>>(x_src, d_cp_col, nullptr, T_mel, t0, ts);
                    const float* wp = dw_f32 ? dw_f32 : reinterpret_cast<const float*>(tw->dev_ptr);
                    ROCBLAS_CHECK(rocblas_sgemm_strided_batched(
                        rb, rocblas_operation_transpose, rocblas_operation_none,
                        64, ts, 1984, &alpha,
                        wp,        1984, 64LL * 1984,
                        d_cp_col,  1984, (long long)ts * 1984,
                        &beta,
                        d_cp_ygrp, 64,   (long long)ts * 64,
                        16));
                }
                if (add_res)
                    dit_conv_pos_scatter_mish_kernel<true><<<ts, 256, 0, stream>>>(d_cp_ygrp, bias, y_dst, t0, ts);
                else
                    dit_conv_pos_scatter_mish_kernel<false><<<ts, 256, 0, stream>>>(d_cp_ygrp, bias, y_dst, t0, ts);
            }
        };

        run_conv_pass(d_h_batch, d_cp_tmp,  t_cp_w1, d_cp_w1_f32, d_cp_b1, false);
        run_conv_pass(d_cp_tmp,  d_h_batch, t_cp_w2, d_cp_w2_f32, d_cp_b2, true);
    }

    // Emit ONE full Euler diffusion step (reads *d_step_idx on GPU -> 100% HIP-Graph replayable!)
    template <bool IS_F16>
    void emit_dit_step_kernels_impl(int T_mel) {
        const auto& c = model->cfg;
        const int N = 2 * T_mel;
        const size_t adaln_step_stride = (size_t)(c.dit_depth * 6 + 2) * 1024;
        GemmScratch gs{rb, d_x_f16, d_x_i8, d_x_sc};

        // Packed head-major Q/K/V FP16 aliased inside d_ffn_mid (12*T_mel*1024 B <= 16*max_mel*1024 B -> 0 extra VRAM!)
        __half* d_q_f16 = reinterpret_cast<__half*>(d_ffn_mid);
        __half* d_k_f16 = d_q_f16 + (size_t)2 * T_mel * 1024;
        __half* d_v_f16 = d_k_f16 + (size_t)2 * T_mel * 1024;

        // 1. InputEmbedding: concat [x, cond, mu, spks] -> input_proj -> CausalConvPosEmbed (+ residual)
        const bool in_proj_f16 = (t_in_proj_w->dtype == RCV3_DTYPE_F16);
        if (in_proj_f16) {
            dit_concat_cfg_input_kernel<true><<<N, 320, 0, stream>>>(d_x_mel, d_conds, d_mu, d_spks, nullptr, d_x_f16, T_mel);
            cv3_linear(gs, *t_in_proj_w, d_cfg_320, d_in_proj_b, d_h, 1024, N, 320, false, stream, true);
        } else {
            dit_concat_cfg_input_kernel<false><<<N, 320, 0, stream>>>(d_x_mel, d_conds, d_mu, d_spks, d_cfg_320, nullptr, T_mel);
            cv3_linear(gs, *t_in_proj_w, d_cfg_320, d_in_proj_b, d_h, 1024, N, 320, false, stream, false);
        }
        run_conv_pos_one_batch(d_h, T_mel);
        run_conv_pos_one_batch(d_h + (size_t)T_mel * 1024, T_mel);

        // 2. Initial LayerNorm + AdaLN before Block 0 (shift=0, scale=1)
        dit_layernorm_adaln_step_kernel<IS_F16><<<N, 256, 0, stream>>>(
            d_h, d_adaln_table, d_step_idx, adaln_step_stride, 0, 1, d_h_norm, d_x_f16);

        // 3. 22 DiT Transformer Blocks (9 fused launches/block instead of 19!)
        for (int b = 0; b < c.dit_depth; ++b) {
            const auto& blk = blocks[b];
            // QKV GEMM (bias fused into RoPE+Pack!)
            cv3_linear(gs, *blk.qkv_w, d_h_norm, nullptr, d_qkv, 3072, N, 1024, false, stream, IS_F16);

            // Fused QKV bias + Head-0 Normal RoPE (FP32) + contiguous head-major FP16 pack
            dim3 gr_pack(16, T_mel, 2);
            dit_qkv_bias_rope_pack_f16_kernel<<<gr_pack, 32, 0, stream>>>(d_qkv, blk.qkv_b, d_q_f16, d_k_f16, d_v_f16, T_mel);

            // 8-Warp Contiguous FP16 Bidirectional FlashAttention-2 WMMA (128 Q-rows/CTA, direct F16 output when IS_F16!)
            dim3 gr_fa((T_mel + 127) / 128, 16, 2);
            dit_flash_attn_wmma_packed_kernel<IS_F16><<<gr_fa, 256, 0, stream>>>(d_q_f16, d_k_f16, d_v_f16, d_attn_out, d_x_f16, T_mel);

            // Out GEMM (bias fused into next Res+LN+AdaLN!)
            cv3_linear(gs, *blk.out_w, d_attn_out, nullptr, d_h_norm, 1024, N, 1024, false, stream, IS_F16);

            // Mega-fused: Out bias + MSA gate residual on d_h + MLP LayerNorm + AdaLN -> d_x_f16 / d_h_norm
            dit_res_layernorm_adaln_step_kernel<IS_F16><<<N, 256, 0, stream>>>(
                d_h, d_h_norm, blk.out_b, d_adaln_table, d_step_idx, adaln_step_stride,
                b * 6 + 2, b * 6 + 3, b * 6 + 4, d_h_norm, d_x_f16);

            // FF0 GEMM (bias fused into GELU!)
            cv3_linear(gs, *blk.ff0_w, d_h_norm, nullptr, d_ffn_mid, 2048, N, 1024, false, stream, IS_F16);

            // Fused FF0 bias + Sacred Invariant #4 EXACT erf GELU + direct F16 output!
            dit_bias_gelu_erf_kernel<IS_F16><<<N, 256, 0, stream>>>(d_ffn_mid, blk.ff0_b, d_x_f16);

            // FF2 GEMM (bias fused into next Res+LN+AdaLN!)
            cv3_linear(gs, *blk.ff2_w, d_ffn_mid, nullptr, d_h_norm, 1024, N, 2048, false, stream, IS_F16);

            // Mega-fused: FF2 bias + MLP gate residual on d_h + next Block MSA LN (or Final AdaLN!)
            // Note: Final AdaLN table has row (depth*6 + 0) = scale_p1, row (depth*6 + 1) = shift!
            int next_shift = (b + 1 < c.dit_depth) ? ((b + 1) * 6 + 0) : (c.dit_depth * 6 + 1);
            int next_scale = (b + 1 < c.dit_depth) ? ((b + 1) * 6 + 1) : (c.dit_depth * 6 + 0);
            const bool final_f16 = (b + 1 < c.dit_depth) ? IS_F16 : (t_proj_out_w->dtype == RCV3_DTYPE_F16);
            if (final_f16) {
                dit_res_layernorm_adaln_step_kernel<true><<<N, 256, 0, stream>>>(
                    d_h, d_h_norm, blk.ff2_b, d_adaln_table, d_step_idx, adaln_step_stride,
                    b * 6 + 5, next_shift, next_scale, d_h_norm, d_x_f16);
            } else {
                dit_res_layernorm_adaln_step_kernel<false><<<N, 256, 0, stream>>>(
                    d_h, d_h_norm, blk.ff2_b, d_adaln_table, d_step_idx, adaln_step_stride,
                    b * 6 + 5, next_shift, next_scale, d_h_norm, d_x_f16);
            }
        }

        // 4. proj_out (bias fused into Euler update!) -> Step-Indexed CFG Euler update
        const bool out_proj_f16 = (t_proj_out_w->dtype == RCV3_DTYPE_F16);
        cv3_linear(gs, *t_proj_out_w, d_h_norm, nullptr, d_dphi, 80, N, 1024, false, stream, out_proj_f16);
        dit_cfg_euler_update_step_kernel<<<T_mel, 80, 0, stream>>>(
            d_x_mel, d_dphi, d_proj_out_b, d_t_span, d_step_idx, c.inference_cfg_rate, T_mel);
    }

    void emit_dit_step_kernels(int T_mel, bool is_f16) {
        if (is_f16) emit_dit_step_kernels_impl<true>(T_mel);
        else        emit_dit_step_kernels_impl<false>(T_mel);
    }

    hipGraphExec_t get_or_capture_step_graph(int T_mel, bool is_f16) {
        for (int i = 0; i < GRAPH_CACHE_CAP; ++i) {
            if (graph_cache[i].exec && graph_cache[i].T_mel == T_mel &&
                graph_cache[i].scratch_base == bound_scratch && graph_cache[i].is_f16 == is_f16) {
                graph_cache[i].lru = ++graph_lru_clock;
                return graph_cache[i].exec;
            }
        }
        // Evict LRU slot
        int victim = 0;
        for (int i = 1; i < GRAPH_CACHE_CAP; ++i) {
            if (!graph_cache[i].exec) { victim = i; break; }
            if (graph_cache[i].lru < graph_cache[victim].lru) victim = i;
        }
        if (graph_cache[victim].exec) {
            (void)hipGraphExecDestroy(graph_cache[victim].exec);
            graph_cache[victim].exec = nullptr;
        }
        struct CaptureGuard {
            hipStream_t s; bool active = false;
            ~CaptureGuard() { if (active) { hipGraph_t tmp = nullptr; (void)hipStreamEndCapture(s, &tmp); if (tmp) (void)hipGraphDestroy(tmp); } }
        } cap_guard{stream, false};
        struct GraphOwner {
            hipGraph_t gr = nullptr;
            ~GraphOwner() { if (gr) (void)hipGraphDestroy(gr); }
        } graph_owner;

        if (hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) != hipSuccess) return nullptr;
        cap_guard.active = true;
        try {
            emit_dit_step_kernels(T_mel, is_f16);
        } catch (...) {
            // CaptureGuard ends capture & destroys partial graph -> clean eager fallback!
            return nullptr;
        }
        cap_guard.active = false;
        if (hipStreamEndCapture(stream, &graph_owner.gr) != hipSuccess || !graph_owner.gr) return nullptr;
        hipGraphExec_t ge = nullptr;
        hipError_t ie = hipGraphInstantiate(&ge, graph_owner.gr, nullptr, nullptr, 0);
        if (ie != hipSuccess || !ge) return nullptr;

        graph_cache[victim] = { T_mel, bound_scratch, is_f16, ++graph_lru_clock, ge };
        return ge;
    }

    void reset_stream_state() {
        flow_cache.clear();
        emitted_mel_frames = 0;
    }

    // Run full Flow Matching DiT -> output mel [T_gen_mel, 80] F32 (host vector)
    // Supports BOTH non-streaming AND streaming seam-fix (emitted_mel_frames lock + cosine lookahead crossfade!)
    std::vector<float> synthesize_mel(
            const std::vector<int>& gen_tokens,
            const PromptSpeechData& ps,
            const float* flow_noise,
            size_t flow_noise_elems,
            bool streaming = false,
            bool finalize = true,
            std::atomic<bool>* cancel = nullptr) {
        const auto& c = model->cfg;
        if (ps.embedding.size() != 192)
            throw std::runtime_error("Flow speaker embedding must have 192 floats");
        if (ps.feat.size() < static_cast<size_t>(ps.mel_len1) * 80)
            throw std::runtime_error("Flow prompt mel feature size mismatch");
        GemmScratch gs{rb, d_x_f16, d_x_i8, d_x_sc};

        // 1. Speaker embedding L2-norm + affine
        HIP_CHECK(hipMemcpyAsync(d_spk_in, ps.embedding.data(), 192 * sizeof(float), hipMemcpyHostToDevice, stream));
        flow_spk_l2norm_kernel<<<1, 256, 0, stream>>>(d_spk_in, d_spk_norm, 192);
        cv3_linear(gs, *t_spk_w, d_spk_norm, d_spk_b, d_spks, 80, 1, 192, false, stream);

        // 2. Token concat [prompt_tokens, gen_tokens] -> input_embedding -> PreLookaheadLayer -> mu [T_mel, 80]
        // Declare host transfer vectors BEFORE DitStreamSyncGuard so LIFO unwinding syncs GPU BEFORE freeing host memory!
        std::vector<int32_t> all_toks;
        std::vector<float> mel;
        struct DitStreamSyncGuard {
            hipStream_t s;
            bool synced = false;
            ~DitStreamSyncGuard() { if (!synced) (void)hipStreamSynchronize(s); }
        } stream_guard{stream, false};
        all_toks.reserve(ps.tokens.size() + gen_tokens.size());
        all_toks.insert(all_toks.end(), ps.tokens.begin(), ps.tokens.end());
        all_toks.insert(all_toks.end(), gen_tokens.begin(), gen_tokens.end());
        for (int32_t tok : all_toks) {
            if (tok < 0 || tok >= 6561)
                throw std::runtime_error("Flow speech token out of range [0, 6560]");
        }
        const int T_tok = static_cast<int>(all_toks.size());
        const bool drop_lookahead = (streaming && !finalize);
        const int T_out = drop_lookahead ? (T_tok - c.pre_lookahead_len) : T_tok;
        const int T_mel = T_out * c.token_mel_ratio;
        const int mel_len1 = static_cast<int>(ps.mel_len1);
        if (T_out <= 0 || T_mel <= mel_len1) return {};
        if (T_tok > max_mel || T_mel > max_mel) {
            throw Cv3EngineError(
                Cv3ErrorKind::ContextLengthExceeded, 400, "invalid_request_error", "input", "context_length_exceeded",
                "Generated mel sequence exceeds Flow DiT capacity.",
                "flow_t_tok=" + std::to_string(T_tok) + " flow_t_mel=" + std::to_string(T_mel) + " max_mel=" + std::to_string(max_mel));
        }
        if (flow_noise == nullptr || flow_noise_elems < static_cast<size_t>(T_mel) * 80ull) {
            throw std::runtime_error("Flow noise buffer smaller than required T_mel * 80 elements");
        }

        HIP_CHECK(hipMemcpyAsync(d_toks, all_toks.data(), T_tok * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        size_t n_emb = (size_t)T_tok * 80;
        flow_token_embed_lookup_kernel<<<(n_emb + 255) / 256, 256, 0, stream>>>(d_input_emb, d_toks, d_tok_emb, T_tok, 80);

        dim3 gr_c1(1024 / 256, T_out);
        flow_prelook_conv1_kernel<<<gr_c1, 256, 0, stream>>>(d_tok_emb, d_pl_w1, d_pl_b1, d_pl_h1, T_tok, T_out);
        dim3 gr_c2(80, T_out);
        flow_prelook_conv2_repeat2_kernel<<<gr_c2, 128, 0, stream>>>(d_pl_h1, d_tok_emb, d_pl_w2, d_pl_b2, d_mu, T_out);

        // 3. Build conds [T_mel, 80] (prompt_feat + zero pad) & initial noise x [T_mel, 80]
        HIP_CHECK(hipMemsetAsync(d_conds, 0, (size_t)T_mel * 80 * sizeof(float), stream));
        HIP_CHECK(hipMemcpyAsync(d_conds, ps.feat.data(), (size_t)mel_len1 * 80 * sizeof(float), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemcpyAsync(d_x_mel, flow_noise, (size_t)T_mel * 80 * sizeof(float), hipMemcpyHostToDevice, stream));

        // 4. 10 Euler Diffusion Steps via 1-Step GPU-Indexed HIP Graph (eliminates ~17ms rocBLAS submit overhead!)
        ROCBLAS_CHECK(rocblas_set_stream(rb, stream));
        const bool is_f16 = (!blocks.empty() && blocks[0].qkv_w->dtype == RCV3_DTYPE_F16);
        hipGraphExec_t step_graph = get_or_capture_step_graph(T_mel, is_f16);

        for (int s = 0; s < c.diffusion_steps; ++s) {
            if (cancel && cancel->load(std::memory_order_acquire)) {
                (void)hipStreamSynchronize(stream);
                stream_guard.synced = true;
                reset_stream_state();
                return {};
            }
            HIP_CHECK(hipMemcpyAsync(d_step_idx, &h_step_pinned[s], sizeof(int32_t), hipMemcpyHostToDevice, stream));
            if (step_graph) {
                HIP_CHECK(hipGraphLaunch(step_graph, stream));
            } else {
                emit_dit_step_kernels(T_mel, is_f16);
            }
        }

        // Extract generated mel [mel_len1 .. T_mel) -> [T_gen, 80]
        const int T_gen = T_mel - mel_len1;
        mel.resize(static_cast<size_t>(T_gen) * 80);
        HIP_CHECK_KERNEL();
        HIP_CHECK(hipMemcpyAsync(mel.data(), d_x_mel + (size_t)mel_len1 * 80, mel.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        stream_guard.synced = true;

        // Sacred Invariant #5: Streaming seam lock + cosine lookahead crossfade!
        if (streaming) {
            const int cache_len = static_cast<int>(flow_cache.size() / 80);
            if (cache_len > 0 && T_gen >= cache_len) {
                const int lock_end = std::min<int>(static_cast<int>(emitted_mel_frames), cache_len);
                if (lock_end > 0) {
                    std::memcpy(mel.data(), flow_cache.data(), static_cast<size_t>(lock_end) * 80 * sizeof(float));
                }
                const int blend_len = cache_len - lock_end;
                for (int k = 0; k < blend_len; ++k) {
                    float alpha = 0.5f - 0.5f * std::cos(3.14159265358979323846f * (float)(k + 1) / (float)(blend_len + 1));
                    float beta = 1.0f - alpha;
                    float* dst_r = mel.data() + (size_t)(lock_end + k) * 80;
                    const float* old_r = flow_cache.data() + (size_t)(lock_end + k) * 80;
                    for (int d = 0; d < 80; ++d) dst_r[d] = beta * old_r[d] + alpha * dst_r[d];
                }
            }
            if (!finalize) flow_cache = mel;
            else reset_stream_state();
        }
        return mel;
    }

    void destroy() {
        invalidate_graphs();
        if (d_cp_w1_f32) { (void)hipFree(d_cp_w1_f32); d_cp_w1_f32 = nullptr; }
        if (d_cp_w2_f32) { (void)hipFree(d_cp_w2_f32); d_cp_w2_f32 = nullptr; }
        if (d_dit_ctrl)  { (void)hipFree(d_dit_ctrl);  d_dit_ctrl = nullptr; }
        if (h_step_pinned) { (void)hipHostFree(h_step_pinned); h_step_pinned = nullptr; }
        if (owned_scratch) { (void)hipFree(owned_scratch); owned_scratch = nullptr; }
        bound_scratch = nullptr;
    }
    ~DitEngine() { destroy(); }
};
