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
// Direct F32 Conv1d: grid = dim3(1024/32, T_out) -> 0 im2col needed!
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

// 2. Build CFG batch=2 InputEmbedding concat [2*T_mel, 320]
//    b=0 (cond):   [x[t], conds[t], mu[t], spks]
//    b=1 (uncond): [x[t], 0, 0, 0]
__global__ __launch_bounds__(256, 4)
void dit_concat_cfg_input_kernel(
        const float* __restrict__ x,      // [T_mel, 80]
        const float* __restrict__ conds,  // [T_mel, 80]
        const float* __restrict__ mu,     // [T_mel, 80]
        const float* __restrict__ spks,   // [80]
        float* __restrict__ out_320,      // [2*T_mel, 320]
        int T_mel) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)2 * T_mel * 320;
    if (idx >= tot) return;
    int row = (int)(idx / 320);
    int d   = (int)(idx % 320);
    int b   = (row >= T_mel) ? 1 : 0;
    int t   = row - b * T_mel;
    int blk = d / 80;
    int c   = d % 80;
    float v = 0.0f;
    if (blk == 0) v = x[(size_t)t * 80 + c];
    else if (b == 0) {
        if (blk == 1)      v = conds[(size_t)t * 80 + c];
        else if (blk == 2) v = mu[(size_t)t * 80 + c];
        else               v = spks[c];
    }
    out_320[idx] = v;
}

// 3. CausalConvPositionEmbedding (g=16, C=1024, C_g=64, k=31, left_pad=30, 100% FP32!)
//    Strip-tiled im2col over T_strip frames -> [16, T_strip, 1984] F32 (<= 32 MB fixed scratch!)
__global__ __launch_bounds__(256, 4)
void dit_conv_pos_im2col_strip_kernel(
        const float* __restrict__ x_batch, // [T_mel, 1024] for one batch b
        float* __restrict__ col,           // [16, T_strip, 1984] F32
        int T_mel, int t_off, int T_strip) {
    // 1984 = 64 * 31
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)16 * T_strip * 1984;
    if (idx >= tot) return;
    int col_k = (int)(idx % 1984);
    size_t tmp = idx / 1984;
    int ts = (int)(tmp % T_strip);
    int gi = (int)(tmp / T_strip);

    int ic = col_k / 31;
    int k  = col_k % 31;
    int t_src = t_off + ts + k - 30;
    col[idx] = (t_src >= 0 && t_src < T_mel)
        ? x_batch[(size_t)t_src * 1024 + gi * 64 + ic]
        : 0.0f;
}

template <bool ADD_RESIDUAL>
__global__ __launch_bounds__(256, 4)
void dit_conv_pos_scatter_mish_kernel(
        const float* __restrict__ y_grp,   // [16, T_strip, 64] F32
        const float* __restrict__ bias,    // [1024]
        float* __restrict__ dst_batch,     // [T_mel, 1024]
        int t_off, int T_strip) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T_strip * 1024;
    if (idx >= tot) return;
    int ts = (int)(idx >> 10);
    int c  = (int)(idx & 1023);
    int gi = c >> 6;
    int cg = c & 63;
    float v = mish_f(y_grp[((size_t)gi * T_strip + ts) * 64 + cg] + bias[c]);
    size_t out_off = (size_t)(t_off + ts) * 1024 + c;
    if constexpr (ADD_RESIDUAL) dst_batch[out_off] += v;
    else dst_batch[out_off] = v;
}

// 4. Fused LayerNorm(eps=1e-6, no affine) + Pre-folded AdaLN (* scale_p1 + shift)
//    grid = N (= 2*T_mel), block = 256 (dim = 1024 -> 4 elems/thread!)
__global__ __launch_bounds__(256, 4)
void dit_layernorm_adaln_kernel(
        const float* __restrict__ x,
        const float* __restrict__ shift,
        const float* __restrict__ scale_p1,
        float* __restrict__ out,
        int dim) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)t * dim);
    float4 v = x4[tid]; // 256 * 4 = 1024 exact!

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

    float4 sc = reinterpret_cast<const float4*>(scale_p1)[tid];
    float4 sh = reinterpret_cast<const float4*>(shift)[tid];
    float4* o4 = reinterpret_cast<float4*>(out + (size_t)t * dim);
    o4[tid] = make_float4(
        __fmaf_rn(dx * inv_std, sc.x, sh.x),
        __fmaf_rn(dy * inv_std, sc.y, sh.y),
        __fmaf_rn(dz * inv_std, sc.z, sh.z),
        __fmaf_rn(dw * inv_std, sc.w, sh.w));
}

// 5. DiT NORMAL RoPE on Head 0 ONLY (dims 0..63, adjacent pairs (2i, 2i+1), freq_base = 10000.0f)
//    Exact match to cosyvoice-graph.cpp:359-367 + ggml ops.cpp:6332!
//    grid = dim3(T_mel, 2), block = 32 (32 pairs for dims 0..63)
__global__ __launch_bounds__(32, 16)
void dit_rope_head0_normal_kernel(
        float* __restrict__ qkv, // [2*T_mel, 3072] (Q at +0, K at +1024, V at +2048)
        int T_mel) {
    int t = blockIdx.x;
    int b = blockIdx.y;
    int i = threadIdx.x; // 0..31 -> pair (2*i, 2*i+1)
    float freq = powf(10000.0f, -2.0f * (float)i / 64.0f);
    float ang = (float)t * freq;
    float cs = cosf(ang), sn = sinf(ang);

    float* row = qkv + (size_t)(b * T_mel + t) * 3072;
    // Rotate Q Head 0 (0..63)
    float q0 = row[2 * i], q1 = row[2 * i + 1];
    row[2 * i]     = q0 * cs - q1 * sn;
    row[2 * i + 1] = q0 * sn + q1 * cs;
    // Rotate K Head 0 (1024..1087)
    float k0 = row[1024 + 2 * i], k1 = row[1024 + 2 * i + 1];
    row[1024 + 2 * i]     = k0 * cs - k1 * sn;
    row[1024 + 2 * i + 1] = k0 * sn + k1 * cs;
}

// 6. Bidirectional FlashAttention-2 FP16 WMMA (RDNA 4 gfx12 + RDNA 3 gfx11, 100% FP32 Acc!)
//    heads = 16, head_dim = 64, batch = 2, seq = T_mel (NO mask -> Sacred Invariant #5 ditkv0!)
//    grid = dim3((T_mel + 63) / 64, 16, 2), block = 128 (4 warps x 16 query tokens = 64 Q/CTA)
//    LDS: sK[32][72] (4.6 KB) + sV_T[64][40] (5.1 KB) = 9.7 KB -> max occupancy, 0 spills!
__global__ __launch_bounds__(128, 4)
void dit_flash_attn_wmma_kernel(
        const float* __restrict__ qkv, // [2*T_mel, 3072] (Q at 0, K at 1024, V at 2048)
        float* __restrict__ out,       // [2*T_mel, 1024]
        int T_mel) {
#if defined(__HIP_DEVICE_COMPILE__) && (RDNA_CV3_GFX12 || RDNA_CV3_GFX11)
    int q_blk = blockIdx.x;
    int h     = blockIdx.y; // 0..15
    int b     = blockIdx.z; // 0..1
    int tid   = threadIdx.x;
    int wid   = tid >> 5;   // 0..3
    int lane  = tid & 31;
    int ln_r  = lane & 15;
    int ln_h  = lane >> 4;

    int q_wave0 = q_blk * 64 + wid * 16;
    int t_q = q_wave0 + ln_r;
    const float* base_b = qkv + (size_t)b * T_mel * 3072;

    // Load Q[t_q, h*64 .. h*64+63] into registers (4 x 16-dim tiles!)
#if RDNA_CV3_GFX12
    cv3_v8h Q_reg[4];
    if (t_q < T_mel) {
        const float* qp = base_b + (size_t)t_q * 3072 + h * 64;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const float4* p4 = reinterpret_cast<const float4*>(qp + dt * 16 + ln_h * 8);
            float4 a = p4[0], c = p4[1];
            Q_reg[dt] = { (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
                          (_Float16)c.x, (_Float16)c.y, (_Float16)c.z, (_Float16)c.w };
        }
    } else {
        cv3_v8h z = {0,0,0,0,0,0,0,0};
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) Q_reg[dt] = z;
    }
#elif RDNA_CV3_GFX11
    cv3_v16h Q_reg[4];
    if (t_q < T_mel) {
        const float* qp = base_b + (size_t)t_q * 3072 + h * 64;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const float4* p4 = reinterpret_cast<const float4*>(qp + dt * 16);
            float4 a = p4[0], c = p4[1], e = p4[2], g = p4[3];
            Q_reg[dt] = { (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
                          (_Float16)c.x, (_Float16)c.y, (_Float16)c.z, (_Float16)c.w,
                          (_Float16)e.x, (_Float16)e.y, (_Float16)e.z, (_Float16)e.w,
                          (_Float16)g.x, (_Float16)g.y, (_Float16)g.z, (_Float16)g.w };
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

    // 16-byte aligned bank-conflict-free LDS (9.7 KB total!)
    alignas(16) __shared__ __half sK[32][72];
    alignas(16) __shared__ __half sV_T[64][40];

    constexpr float LOG2E_OVER_8 = 1.4426950408889634f * 0.125f; // log2(e) / sqrt(64)

    for (int kv0 = 0; kv0 < T_mel; kv0 += 32) {
        // Cooperative load of K[kv0..kv0+31, 0..63] and V^T[0..63, kv0..kv0+31]
        // 128 threads = 4 warps; each warp loads 8 KV rows (32 lanes x 2 floats = 64 dims!)
#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            int t32 = wid * 8 + iter;
            int tk = kv0 + t32;
            int d0 = lane * 2;
            __half k0 = __float2half_rn(0.0f), k1 = __float2half_rn(0.0f);
            __half v0 = __float2half_rn(0.0f), v1 = __float2half_rn(0.0f);
            if (tk < T_mel) {
                const float* row = base_b + (size_t)tk * 3072;
                float2 kf = *reinterpret_cast<const float2*>(row + 1024 + h * 64 + d0);
                float2 vf = *reinterpret_cast<const float2*>(row + 2048 + h * 64 + d0);
                k0 = __float2half_rn(kf.x); k1 = __float2half_rn(kf.y);
                v0 = __float2half_rn(vf.x); v1 = __float2half_rn(vf.y);
            }
            sK[t32][d0 + 0] = k0; sK[t32][d0 + 1] = k1;
            sV_T[d0 + 0][t32] = v0; sV_T[d0 + 1][t32] = v1;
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
                    cv3_v16h vk = *reinterpret_cast<const cv3_v16h*>(__builtin_assume_aligned(&sK[kv_off + ln_r][dt * 16], 16));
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
                // Gather full 16 P values by exchanging even/odd rows with lane^16
                cv3_v16h P16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float partner = __shfl_xor(p_f[i], 16, 32);
                    P16[2 * i + 0] = (_Float16)((ln_h == 0) ? p_f[i] : partner);
                    P16[2 * i + 1] = (_Float16)((ln_h == 0) ? partner : p_f[i]);
                }
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    cv3_v16h vv = *reinterpret_cast<const cv3_v16h*>(__builtin_assume_aligned(&sV_T[dt * 16 + ln_r][kv_off], 16));
                    O_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vv, P16, O_acc[dt]);
                }
#endif
            }
        }
        __syncthreads();
    }

    if (t_q < T_mel) {
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float* dst_row = out + (size_t)(b * T_mel + t_q) * 1024 + h * 64;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dst_row[dt * 16 + wmma_out_row(i, ln_h)] = O_acc[dt][i] * inv_l;
            }
        }
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    #error "dit_flash_attn_wmma_kernel requires RDNA 3 (gfx11xx) or RDNA 4 (gfx12xx)"
#endif
}

// 7. Gated Residual: x[t, c] += gate[c] * y[t, c]
__global__ __launch_bounds__(256, 4)
void dit_gated_residual_kernel(
        float* __restrict__ x,
        const float* __restrict__ y,
        const float* __restrict__ gate,
        int dim, int N) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)N * dim;
    if (idx < tot) x[idx] = __fmaf_rn(y[idx], gate[idx % dim], x[idx]);
}

// 8. Sacred Invariant #4: EXACT erf-based GELU (NEVER tanh approximation!)
__global__ __launch_bounds__(256, 4)
void dit_gelu_erf_kernel(float* __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = gelu_erf_f(x[i]);
}

// 9. CFG Euler Step Update: x[t, d] += dt * ((1+cfg)*dphi_cond[t,d] - cfg*dphi_uncond[t,d])
__global__ __launch_bounds__(256, 4)
void dit_cfg_euler_update_kernel(
        float* __restrict__ x,           // [T_mel, 80]
        const float* __restrict__ dphi,  // [2*T_mel, 80]
        float dt, float cfg_rate, int T_mel) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T_mel * 80;
    if (idx >= tot) return;
    float c0 = dphi[idx];
    float c1 = dphi[tot + idx];
    float v = (1.0f + cfg_rate) * c0 - cfg_rate * c1;
    x[idx] = __fmaf_rn(v, dt, x[idx]);
}

// ============================================================================
// Flow Matching DiT Engine Context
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
    const float* d_cp_b1 = nullptr;
    const float* d_cp_b2 = nullptr;
    // F32 copies of conv_pos weights (2 * 8 MB = 16 MB -> 100% FP32 SGEMM, Sacred Invariant #3!)
    float* d_cp_w1_f32 = nullptr;
    float* d_cp_w2_f32 = nullptr;

    const Rcv3Tensor* t_proj_out_w = nullptr;
    const float* d_proj_out_b = nullptr;
    std::vector<DitBlockPtrs> blocks;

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
    float* d_ffn_mid   = nullptr; // [2*max_mel, 2048]
    float* d_dphi      = nullptr; // [2*max_mel, 80]
    // ConvPos strip-tiled im2col scratch (256 frames x 16 groups x 1984 = 31.7 MB, aliased with d_qkv+d_ffn!)
    float* d_cp_tmp    = nullptr; // [max_mel, 1024]
    float* d_cp_col    = nullptr; // [16, 256, 1984]
    float* d_cp_ygrp   = nullptr; // [16, 256, 64]
    __half* d_x_f16    = nullptr; // [2*max_mel, 2048]
    int8_t* d_x_i8     = nullptr; // [2*max_mel, 2048]
    float*  d_x_sc     = nullptr; // [32, 2*max_mel]

    void* owned_scratch = nullptr;

    // Streaming seam state (Sacred Invariant #5: emitted_mel_frames lock + cosine lookahead crossfade!)
    std::vector<float> flow_cache;
    uint32_t emitted_mel_frames = 0;

    static constexpr int CP_STRIP = 256;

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
        // Union-aliased heavy working region: max(qkv+ffn, cp_col+cp_ygrp)
        size_t sz_dit = a256((size_t)2 * max_m * 3072 * 4) + a256((size_t)2 * max_m * 2048 * 4);
        size_t sz_cp  = a256((size_t)16 * CP_STRIP * 1984 * 4) + a256((size_t)16 * CP_STRIP * 64 * 4);
        s += std::max(sz_dit, sz_cp);
        s += a256((size_t)2 * max_m * 2048 * 2);   // d_x_f16
        s += a256((size_t)2 * max_m * 2048 * 1);   // d_x_i8
        s += a256((size_t)2 * max_m * 32 * 4);     // d_x_sc
        return s;
    }

    void bind_scratch(void* slab, int max_m = 2048) {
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
        model = &m;
        rb = rb_h;
        stream = st;
        max_mel = max_m;

        d_input_emb   = m.dev<float>("flow.input_embedding.weight");
        t_spk_w       = &m.get("flow.spk_affine.weight");
        d_spk_b       = m.dev<float>("flow.spk_affine.bias");
        d_pl_w1       = m.dev<float>("flow.pre_lookahead.conv1.weight");
        d_pl_b1       = m.dev<float>("flow.pre_lookahead.conv1.bias");
        d_pl_w2       = m.dev<float>("flow.pre_lookahead.conv2.weight");
        d_pl_b2       = m.dev<float>("flow.pre_lookahead.conv2.bias");

        d_adaln_table = m.dev<float>("dit.adaln_table");
        t_in_proj_w   = &m.get("dit.input_proj.weight");
        d_in_proj_b   = m.dev<float>("dit.input_proj.bias");
        d_cp_b1       = m.dev<float>("dit.conv_pos.conv1.bias");
        d_cp_b2       = m.dev<float>("dit.conv_pos.conv2.bias");
        t_proj_out_w  = &m.get("dit.proj_out.weight");
        d_proj_out_b  = m.dev<float>("dit.proj_out.bias");

        // Promote ConvPosEmbed weights to F32 once at init (16 MB total -> 100% FP32 SGEMM!)
        auto promote_f16_to_f32 = [&](const std::string& nm, float*& dst) {
            const auto& t = m.get(nm);
            size_t cnt = t.nbytes / sizeof(__half);
            std::vector<float> tmp(cnt);
            const __half* hp = reinterpret_cast<const __half*>(t.host_ptr);
            for (size_t i = 0; i < cnt; ++i) tmp[i] = __half2float(hp[i]);
            HIP_CHECK(hipMalloc(&dst, cnt * sizeof(float)));
            HIP_CHECK(hipMemcpy(dst, tmp.data(), cnt * sizeof(float), hipMemcpyHostToDevice));
        };
        promote_f16_to_f32("dit.conv_pos.conv1.weight", d_cp_w1_f32);
        promote_f16_to_f32("dit.conv_pos.conv2.weight", d_cp_w2_f32);

        blocks.resize(m.cfg.dit_depth);
        for (int b = 0; b < m.cfg.dit_depth; ++b) {
            std::string p = "dit.B" + std::to_string(b);
            blocks[b].qkv_w = &m.get(p + ".qkv.weight");
            blocks[b].qkv_b = m.dev<float>(p + ".qkv.bias");
            blocks[b].out_w = &m.get(p + ".out.weight");
            blocks[b].out_b = m.dev<float>(p + ".out.bias");
            blocks[b].ff0_w = &m.get(p + ".ff0.weight");
            blocks[b].ff0_b = m.dev<float>(p + ".ff0.bias");
            blocks[b].ff2_w = &m.get(p + ".ff2.weight");
            blocks[b].ff2_b = m.dev<float>(p + ".ff2.bias");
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
        ROCBLAS_CHECK(rocblas_set_stream(rb, stream));
        float alpha = 1.0f, beta = 0.0f;

        // Conv1: d_h_batch -> d_cp_tmp (with Mish)
        for (int t0 = 0; t0 < T_mel; t0 += CP_STRIP) {
            int ts = std::min(CP_STRIP, T_mel - t0);
            size_t n_col = (size_t)16 * ts * 1984;
            dit_conv_pos_im2col_strip_kernel<<<(n_col + 255) / 256, 256, 0, stream>>>(d_h_batch, d_cp_col, T_mel, t0, ts);
            ROCBLAS_CHECK(rocblas_sgemm_strided_batched(
                rb, rocblas_operation_transpose, rocblas_operation_none,
                64, ts, 1984, &alpha,
                d_cp_w1_f32, 1984, 64LL * 1984,
                d_cp_col,    1984, (long long)ts * 1984,
                &beta,
                d_cp_ygrp,   64,   (long long)ts * 64,
                16));
            size_t n_out = (size_t)ts * 1024;
            dit_conv_pos_scatter_mish_kernel<false><<<(n_out + 255) / 256, 256, 0, stream>>>(d_cp_ygrp, d_cp_b1, d_cp_tmp, t0, ts);
        }

        // Conv2: d_cp_tmp -> += d_h_batch (with Mish + residual!)
        for (int t0 = 0; t0 < T_mel; t0 += CP_STRIP) {
            int ts = std::min(CP_STRIP, T_mel - t0);
            size_t n_col = (size_t)16 * ts * 1984;
            dit_conv_pos_im2col_strip_kernel<<<(n_col + 255) / 256, 256, 0, stream>>>(d_cp_tmp, d_cp_col, T_mel, t0, ts);
            ROCBLAS_CHECK(rocblas_sgemm_strided_batched(
                rb, rocblas_operation_transpose, rocblas_operation_none,
                64, ts, 1984, &alpha,
                d_cp_w2_f32, 1984, 64LL * 1984,
                d_cp_col,    1984, (long long)ts * 1984,
                &beta,
                d_cp_ygrp,   64,   (long long)ts * 64,
                16));
            size_t n_out = (size_t)ts * 1024;
            dit_conv_pos_scatter_mish_kernel<true><<<(n_out + 255) / 256, 256, 0, stream>>>(d_cp_ygrp, d_cp_b2, d_h_batch, t0, ts);
        }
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
            const float* flow_noise, // >= T_mel * 80 floats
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
        if (T_mel > max_mel) {
            throw Cv3EngineError(
                Cv3ErrorKind::ContextLengthExceeded, 400, "invalid_request_error", "input", "context_length_exceeded",
                "Generated mel sequence exceeds Flow DiT capacity.",
                "flow_t_mel=" + std::to_string(T_mel) + " max_mel=" + std::to_string(max_mel));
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

        // 4. 10 Euler Diffusion Steps (CFG batch = 2, N = 2*T_mel)
        const int N = 2 * T_mel;
        const size_t adaln_step_stride = (size_t)(c.dit_depth * 6 + 2) * 1024;

        for (int s = 0; s < c.diffusion_steps; ++s) {
            if (cancel && cancel->load(std::memory_order_acquire)) {
                (void)hipStreamSynchronize(stream);
                reset_stream_state();
                return {};
            }
            float dt = c.t_span[s + 1] - c.t_span[s];
            const float* adaln_s = d_adaln_table + (size_t)s * adaln_step_stride;

            // InputEmbedding: concat [x, cond, mu, spks] -> input_proj -> CausalConvPosEmbed (+ residual)
            size_t n_cat = (size_t)N * 320;
            dit_concat_cfg_input_kernel<<<(n_cat + 255) / 256, 256, 0, stream>>>(d_x_mel, d_conds, d_mu, d_spks, d_cfg_320, T_mel);
            cv3_linear(gs, *t_in_proj_w, d_cfg_320, d_in_proj_b, d_h, 1024, N, 320, false, stream);
            run_conv_pos_one_batch(d_h, T_mel);
            run_conv_pos_one_batch(d_h + (size_t)T_mel * 1024, T_mel);

            // 22 DiT Transformer Blocks
            for (int b = 0; b < c.dit_depth; ++b) {
                const auto& blk = blocks[b];
                const float* shift_msa   = adaln_s + (size_t)(b * 6 + 0) * 1024;
                const float* scale_msa_1 = adaln_s + (size_t)(b * 6 + 1) * 1024;
                const float* gate_msa    = adaln_s + (size_t)(b * 6 + 2) * 1024;
                const float* shift_mlp   = adaln_s + (size_t)(b * 6 + 3) * 1024;
                const float* scale_mlp_1 = adaln_s + (size_t)(b * 6 + 4) * 1024;
                const float* gate_mlp    = adaln_s + (size_t)(b * 6 + 5) * 1024;

                dit_layernorm_adaln_kernel<<<N, 256, 0, stream>>>(d_h, shift_msa, scale_msa_1, d_h_norm, 1024);
                cv3_linear(gs, *blk.qkv_w, d_h_norm, blk.qkv_b, d_qkv, 3072, N, 1024, false, stream);

                // Exact CosyVoice3 RoPE: NORMAL RoPE on Head 0 ONLY (dims 0..63)!
                dim3 gr_rope(T_mel, 2);
                dit_rope_head0_normal_kernel<<<gr_rope, 32, 0, stream>>>(d_qkv, T_mel);

                // Bidirectional FlashAttention-2 WMMA (16 heads, d=64, F32 acc, NO block-causal mask!)
                dim3 gr_fa((T_mel + 63) / 64, 16, 2);
                dit_flash_attn_wmma_kernel<<<gr_fa, 128, 0, stream>>>(d_qkv, d_attn_out, T_mel);

                cv3_linear(gs, *blk.out_w, d_attn_out, blk.out_b, d_h_norm, 1024, N, 1024, false, stream);
                size_t n_h = (size_t)N * 1024;
                dit_gated_residual_kernel<<<(n_h + 255) / 256, 256, 0, stream>>>(d_h, d_h_norm, gate_msa, 1024, N);

                // FeedForward with Sacred Invariant #4 (EXACT erf-based GELU!)
                dit_layernorm_adaln_kernel<<<N, 256, 0, stream>>>(d_h, shift_mlp, scale_mlp_1, d_h_norm, 1024);
                cv3_linear(gs, *blk.ff0_w, d_h_norm, blk.ff0_b, d_ffn_mid, 2048, N, 1024, false, stream);
                size_t n_ff = (size_t)N * 2048;
                dit_gelu_erf_kernel<<<(n_ff + 255) / 256, 256, 0, stream>>>(d_ffn_mid, n_ff);
                cv3_linear(gs, *blk.ff2_w, d_ffn_mid, blk.ff2_b, d_h_norm, 1024, N, 2048, false, stream);
                dit_gated_residual_kernel<<<(n_h + 255) / 256, 256, 0, stream>>>(d_h, d_h_norm, gate_mlp, 1024, N);
            }

            // Final AdaLayerNorm_Final (row 132 = scale+1, row 133 = shift!) -> proj_out -> CFG Euler step
            const float* f_scale_1 = adaln_s + (size_t)(c.dit_depth * 6 + 0) * 1024;
            const float* f_shift   = adaln_s + (size_t)(c.dit_depth * 6 + 1) * 1024;
            dit_layernorm_adaln_kernel<<<N, 256, 0, stream>>>(d_h, f_shift, f_scale_1, d_h_norm, 1024);
            cv3_linear(gs, *t_proj_out_w, d_h_norm, d_proj_out_b, d_dphi, 80, N, 1024, false, stream);

            size_t n_mel = (size_t)T_mel * 80;
            dit_cfg_euler_update_kernel<<<(n_mel + 255) / 256, 256, 0, stream>>>(d_x_mel, d_dphi, dt, c.inference_cfg_rate, T_mel);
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
        if (d_cp_w1_f32) { (void)hipFree(d_cp_w1_f32); d_cp_w1_f32 = nullptr; }
        if (d_cp_w2_f32) { (void)hipFree(d_cp_w2_f32); d_cp_w2_f32 = nullptr; }
        if (owned_scratch) { (void)hipFree(owned_scratch); owned_scratch = nullptr; }
    }
    ~DitEngine() { destroy(); }
};
