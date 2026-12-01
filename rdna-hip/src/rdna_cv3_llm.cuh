#pragma once

#include "rdna_cv3_isa.cuh"
#include "rdna_cv3_format.hpp"
#include "rdna_cv3_gemm.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// ============================================================================
// CosyVoice3 Qwen2-0.5B Speech LLM Kernels (RDNA 4 + RDNA 3)
// Sacred Invariants enforced structurally:
//   #1: L0..17 INSTRUCT instruction-body attention mask ONLY when
//       (mode == INSTRUCT && prompt_speech_len == 0 && !lora_enabled && !prompt_text.empty());
//       L18..23 ALWAYS unmasked; mask state ALWAYS reset on exit/stop/error!
//   #2: FP16 KV Cache (NEVER 4-bit V-cache!).
//   #3: 100% FP32 accumulation in all GEMV/GEMM/Attention/Norm kernels.
//   #6: speech_embedding, llm_decoder, and all 1D norms/biases strictly FP32.
//   #8: Dynamic ASMR LoRA (rank=4, scale=1.90f) completely bypassed when disabled
//       -> normal -> asmr -> normal is bit-exact (max_abs == 0.0)!
// ============================================================================

static constexpr int CV3_INST_MASK_MAX_LAYER = 18; // L0..17 masked, L18..23 unmasked
static constexpr float CV3_ASMR_LORA_SCALE = 2.0f * 0.95f; // 1.90f exact match to cosyvoice-graph.cpp

enum Cv3InferenceMode : int {
    CV3_MODE_ZERO_SHOT     = 0,
    CV3_MODE_INSTRUCT      = 1,
    CV3_MODE_CROSS_LINGUAL = 2
};

// 1. Single-token GPU speech embedding lookup (HIP-Graph safe!)
__global__ __launch_bounds__(256, 4)
void llm_speech_emb_lookup_kernel(
        const float* __restrict__ speech_emb,
        const int32_t* __restrict__ d_tok,
        float* __restrict__ x_out,
        int dim, int speech_vocab) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < dim) {
        int tok = *d_tok;
        if (tok < 0 || tok >= speech_vocab) tok = 0;
        x_out[i] = speech_emb[(size_t)tok * dim + i];
    }
}

// 2. RMSNorm (supports both N=1 decode and N>1 prefill; 1 CTA per token)
__global__ __launch_bounds__(256, 4)
void llm_rmsnorm_kernel(
        const float* __restrict__ x,
        const float* __restrict__ w,
        float* __restrict__ out,
        int dim, float eps) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* xr = x + (size_t)t * dim;
    float* yr = out + (size_t)t * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float v = xr[i];
        ss = __fmaf_rn(v, v, ss);
    }
    ss = warp_reduce_sum32(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        sm[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float sc = sm[0];
    for (int i = tid; i < dim; i += 256) {
        yr[i] = xr[i] * sc * w[i];
    }
}

// 2b. Fused Single-Token RMSNorm + Q8I-G64 Dynamic Quantization (eliminates 48 barriers/tok!)
__global__ __launch_bounds__(256, 4)
void llm_rmsnorm_quant_q8i_kernel(
        const float* __restrict__ x,
        const float* __restrict__ w,
        float* __restrict__ out_f32,   // optional (non-null when ASMR LoRA needs F32 x_norm)
        int8_t* __restrict__ out_i8,
        float* __restrict__ out_sc,
        int dim, float eps) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float v = x[i];
        ss = __fmaf_rn(v, v, ss);
    }
    ss = warp_reduce_sum32(ss);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        sm[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float sc = sm[0];
    int n_kg = dim >> 6;
    for (int kg = wid; kg < n_kg; kg += 8) {
        int base = kg * 64;
        float a = x[base + lane]      * sc * w[base + lane];
        float b = x[base + 32 + lane] * sc * w[base + 32 + lane];
        if (out_f32) {
            out_f32[base + lane]      = a;
            out_f32[base + 32 + lane] = b;
        }
        float amax = warp_reduce_max32(fmaxf(fabsf(a), fabsf(b)));
        float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        out_i8[base + lane]      = (int8_t)max(-127, min(127, (int)rintf(a * inv)));
        out_i8[base + 32 + lane] = (int8_t)max(-127, min(127, (int)rintf(b * inv)));
        if (lane == 0) out_sc[kg] = d;
    }
}

// 3. Dynamic ASMR LoRA rank-4 additive update to Q (0..895) and V (1024..1151) in fused QKV [N, 1152]
//    Each block handles 1 token `t`: computes tmp_q[4] = A_q @ x_norm, tmp_v[4] = A_v @ x_norm,
//    then adds scale * B @ tmp to qkv[t, ...]. Only launched when lora_enabled == true!
__global__ __launch_bounds__(256, 4)
void llm_asmr_lora_qv_kernel(
        const float* __restrict__ x_norm, // [N, 896]
        const float* __restrict__ Aq,     // [4, 896]
        const float* __restrict__ Bq,     // [896, 4]
        const float* __restrict__ Av,     // [4, 896]
        const float* __restrict__ Bv,     // [128, 4]
        float* __restrict__ qkv,          // [N, 1152]
        float scale, int dim, int q_dim, int kv_dim) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* xr = x_norm + (size_t)t * dim;
    float* qkv_r = qkv + (size_t)t * (q_dim + 2 * kv_dim);

    __shared__ float tmp_q[4];
    __shared__ float tmp_v[4];
    // 8 warps compute all 8 rank-dot-products simultaneously (4 for Aq, 4 for Av)!
    const float* a_row = (wid < 4) ? (Aq + (size_t)wid * dim) : (Av + (size_t)(wid - 4) * dim);
    float s = 0.0f;
    for (int i = lane; i < dim; i += 32) s = __fmaf_rn(a_row[i], xr[i], s);
    s = warp_reduce_sum32(s);
    if (lane == 0) {
        if (wid < 4) tmp_q[wid] = s * scale;
        else         tmp_v[wid - 4] = s * scale;
    }
    __syncthreads();

    // Add Bq @ tmp_q to Q[0..q_dim-1]
    for (int m = tid; m < q_dim; m += 256) {
        const float* br = Bq + (size_t)m * 4;
        float dv = br[0] * tmp_q[0] + br[1] * tmp_q[1] + br[2] * tmp_q[2] + br[3] * tmp_q[3];
        qkv_r[m] += dv;
    }
    // Add Bv @ tmp_v to V[q_dim + kv_dim .. q_dim + 2*kv_dim - 1]
    if (tid < kv_dim) {
        const float* br = Bv + (size_t)tid * 4;
        float dv = br[0] * tmp_v[0] + br[1] * tmp_v[1] + br[2] * tmp_v[2] + br[3] * tmp_v[3];
        qkv_r[q_dim + kv_dim + tid] += dv;
    }
}

// 4. NEOX RoPE + FP16 KV Cache Store (Prefill: pos0 + t; Decode: *d_pos)
//    KV layout per layer: K_cache [max_seq, n_kv, head_dim] F16, V_cache [max_seq, n_kv, head_dim] F16
//    grid = dim3(n_heads + n_kv, N), block = 32 (each lane handles pair (lane, lane+32) for head_dim=64!)
template <bool USE_DEV_POS>
__global__ __launch_bounds__(32, 16)
void llm_neox_rope_kv_store_kernel(
        float* __restrict__ qkv,         // [N, 1152] (Q rotated in-place)
        __half* __restrict__ k_cache,    // [max_seq, 2, 64]
        __half* __restrict__ v_cache,    // [max_seq, 2, 64]
        int pos0, const int32_t* __restrict__ d_pos,
        int n_heads, int n_kv, int head_dim, float rope_theta) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int lane = threadIdx.x; // 0..31 (half_d = 32)
    int pos = USE_DEV_POS ? (*d_pos) : (pos0 + t);
    int half_d = head_dim >> 1; // 32
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv * head_dim;
    int qkv_stride = q_dim + 2 * kv_dim;
    float* row = qkv + (size_t)t * qkv_stride;

    // NEOX frequency: exact powf(rope_theta, -2*lane / head_dim) + single sincosf!
    float freq = powf(rope_theta, -2.0f * (float)lane / (float)head_dim);
    float ang = (float)pos * freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);

    if (h < n_heads) {
        float* qh = row + h * head_dim;
        float x0 = qh[lane];
        float x1 = qh[lane + half_d];
        qh[lane]          = x0 * cs - x1 * sn;
        qh[lane + half_d] = x0 * sn + x1 * cs;
    } else {
        int kvh = h - n_heads;
        const float* kh = row + q_dim + kvh * head_dim;
        const float* vh = row + q_dim + kv_dim + kvh * head_dim;
        float k0 = kh[lane], k1 = kh[lane + half_d];
        float rk0 = k0 * cs - k1 * sn;
        float rk1 = k0 * sn + k1 * cs;
        size_t kv_off = ((size_t)pos * n_kv + kvh) * head_dim;
        k_cache[kv_off + lane]          = __float2half_rn(rk0);
        k_cache[kv_off + lane + half_d] = __float2half_rn(rk1);
        v_cache[kv_off + lane]          = __float2half_rn(vh[lane]);
        v_cache[kv_off + lane + half_d] = __float2half_rn(vh[lane + half_d]);
    }
}

// 5a. Causal Prefill GQA Attention with Sacred Invariant #1 (L0..17 INSTRUCT mask)
//     Exact match to cosyvoice-llm.cpp:534: text tokens attend normally to instruction,
//     while task_token & subsequent speech positions (q_pos >= inst_query_start) mask
//     out [inst_mask_begin, inst_mask_end) on layers L0..17 ONLY!
__global__ __launch_bounds__(32, 16)
void llm_attn_prefill_kernel(
        const float* __restrict__ qkv,      // [N, 1152] (Q already NEOX-rotated)
        const __half* __restrict__ k_cache, // [max_seq, n_kv, 64]
        const __half* __restrict__ v_cache, // [max_seq, n_kv, 64]
        float* __restrict__ out,            // [N, 896]
        int pos0, int n_heads, int n_kv, int head_dim,
        int inst_mask_begin, int inst_mask_end, int inst_query_start) {
    int qh = blockIdx.x;
    int t  = blockIdx.y;
    int lane = threadIdx.x; // 0..31
    int half_d = head_dim >> 1;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv * head_dim;
    int qkv_stride = q_dim + 2 * kv_dim;
    int kvh = qh / (n_heads / n_kv);
    int q_pos = pos0 + t;

    const float* q_ptr = qkv + (size_t)t * qkv_stride + qh * head_dim;
    float q0 = q_ptr[lane];
    float q1 = q_ptr[lane + half_d];
    constexpr float INV_SQRT_64 = 0.125f;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    bool apply_inst = (inst_mask_begin < inst_mask_end) && (q_pos >= inst_query_start);

    for (int kp = 0; kp <= q_pos; ++kp) {
        if (apply_inst && kp >= inst_mask_begin && kp < inst_mask_end) continue;
        size_t kv_off = ((size_t)kp * n_kv + kvh) * head_dim;
        float k0 = __half2float(k_cache[kv_off + lane]);
        float k1 = __half2float(k_cache[kv_off + lane + half_d]);
        float score = warp_reduce_sum32(q0 * k0 + q1 * k1) * INV_SQRT_64;

        float m_new = fmaxf(m_run, score);
        float alpha = expf(m_run - m_new);
        float p     = expf(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;

        float v0 = __half2float(v_cache[kv_off + lane]);
        float v1 = __half2float(v_cache[kv_off + lane + half_d]);
        o0 = __fmaf_rn(o0, alpha, p * v0);
        o1 = __fmaf_rn(o1, alpha, p * v1);
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float* out_ptr = out + (size_t)t * q_dim + qh * head_dim;
    out_ptr[lane]          = o0 * inv_l;
    out_ptr[lane + half_d] = o1 * inv_l;
}

// 5b. HIP-Graph-Safe 56-CU Split-KV FlashDecoding GQA Attention (4 splits x 14 heads = 56 CTAs = 100% RX 9070 CUs!)
//     Stage 1: grid = dim3(n_heads, 4), block = 256 (8 warps/CTA -> 448 waves across all 56 CUs!)
//     4-way unrolled hardware exp2f online-softmax -> writes tiny 14.8 KB partial buffer (aliased in d_ffn_mid!)
//     Reads *d_pos directly on GPU! Exact L0..17 INSTRUCT mask enforced!
static constexpr int LLM_ATTN_KV_SPLITS = 4;

__global__ __launch_bounds__(256, 4)
void llm_attn_decode_split_kernel(
        const float* __restrict__ qkv,      // [1, 1152]
        const __half* __restrict__ k_cache, // [max_seq, n_kv, 64]
        const __half* __restrict__ v_cache, // [max_seq, n_kv, 64]
        float* __restrict__ partial_out,    // [n_heads, LLM_ATTN_KV_SPLITS, 66] (m, l, o[64])
        const int32_t* __restrict__ d_pos,
        int n_heads, int n_kv, int head_dim,
        int inst_mask_begin, int inst_mask_end) {
    const int qh = blockIdx.x;
    const int sp = blockIdx.y; // 0..LLM_ATTN_KV_SPLITS-1
    const int tid = threadIdx.x;
    const int wid = tid >> 5;  // 0..7
    const int lane = tid & 31; // 0..31
    const int half_d = head_dim >> 1;
    const int kvh = qh / (n_heads / n_kv);
    const int seq_len = (*d_pos) + 1;

    constexpr float INV_SQRT_64_LOG2E = 0.125f * 1.4426950408889634f;
    const float* q_ptr = qkv + qh * head_dim;
    const float q0 = q_ptr[lane] * INV_SQRT_64_LOG2E;
    const float q1 = q_ptr[lane + half_d] * INV_SQRT_64_LOG2E;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    const bool apply_inst = (inst_mask_begin < inst_mask_end);
    const size_t kv_stride = (size_t)n_kv * head_dim;
    const __half* k_base = k_cache + (size_t)kvh * head_dim;
    const __half* v_base = v_cache + (size_t)kvh * head_dim;

    constexpr int TOTAL_W = 8 * LLM_ATTN_KV_SPLITS; // 32 warps per head across 4 CUs!
    int kp = sp * 8 + wid;

    // 4-way unrolled inner loop (stride 128 across 4 CUs -> max memory-level parallelism!)
    for (; kp + 3 * TOTAL_W < seq_len; kp += 4 * TOTAL_W) {
        const int p0 = kp, p1 = kp + TOTAL_W, p2 = kp + 2 * TOTAL_W, p3 = kp + 3 * TOTAL_W;
        const bool m0 = apply_inst && (p0 >= inst_mask_begin && p0 < inst_mask_end);
        const bool m1 = apply_inst && (p1 >= inst_mask_begin && p1 < inst_mask_end);
        const bool m2 = apply_inst && (p2 >= inst_mask_begin && p2 < inst_mask_end);
        const bool m3 = apply_inst && (p3 >= inst_mask_begin && p3 < inst_mask_end);

        const size_t off0 = (size_t)p0 * kv_stride;
        const size_t off1 = (size_t)p1 * kv_stride;
        const size_t off2 = (size_t)p2 * kv_stride;
        const size_t off3 = (size_t)p3 * kv_stride;

        float k0a = m0 ? 0.0f : __half2float(k_base[off0 + lane]);
        float k0b = m0 ? 0.0f : __half2float(k_base[off0 + lane + half_d]);
        float k1a = m1 ? 0.0f : __half2float(k_base[off1 + lane]);
        float k1b = m1 ? 0.0f : __half2float(k_base[off1 + lane + half_d]);
        float k2a = m2 ? 0.0f : __half2float(k_base[off2 + lane]);
        float k2b = m2 ? 0.0f : __half2float(k_base[off2 + lane + half_d]);
        float k3a = m3 ? 0.0f : __half2float(k_base[off3 + lane]);
        float k3b = m3 ? 0.0f : __half2float(k_base[off3 + lane + half_d]);

        float s0 = m0 ? -1e30f : warp_reduce_sum32(__fmaf_rn(q0, k0a, q1 * k0b));
        float s1 = m1 ? -1e30f : warp_reduce_sum32(__fmaf_rn(q0, k1a, q1 * k1b));
        float s2 = m2 ? -1e30f : warp_reduce_sum32(__fmaf_rn(q0, k2a, q1 * k2b));
        float s3 = m3 ? -1e30f : warp_reduce_sum32(__fmaf_rn(q0, k3a, q1 * k3b));

        float m_blk = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        if (m_blk > -1e20f) {
            float m_new = fmaxf(m_run, m_blk);
            float alpha = (l_run > 0.0f && m_new > m_run) ? exp2f(m_run - m_new) : 1.0f;
            float w0 = m0 ? 0.0f : exp2f(s0 - m_new);
            float w1 = m1 ? 0.0f : exp2f(s1 - m_new);
            float w2 = m2 ? 0.0f : exp2f(s2 - m_new);
            float w3 = m3 ? 0.0f : exp2f(s3 - m_new);

            float v0a = m0 ? 0.0f : __half2float(v_base[off0 + lane]);
            float v0b = m0 ? 0.0f : __half2float(v_base[off0 + lane + half_d]);
            float v1a = m1 ? 0.0f : __half2float(v_base[off1 + lane]);
            float v1b = m1 ? 0.0f : __half2float(v_base[off1 + lane + half_d]);
            float v2a = m2 ? 0.0f : __half2float(v_base[off2 + lane]);
            float v2b = m2 ? 0.0f : __half2float(v_base[off2 + lane + half_d]);
            float v3a = m3 ? 0.0f : __half2float(v_base[off3 + lane]);
            float v3b = m3 ? 0.0f : __half2float(v_base[off3 + lane + half_d]);

            o0 = __fmaf_rn(w3, v3a, __fmaf_rn(w2, v2a, __fmaf_rn(w1, v1a, __fmaf_rn(w0, v0a, o0 * alpha))));
            o1 = __fmaf_rn(w3, v3b, __fmaf_rn(w2, v2b, __fmaf_rn(w1, v1b, __fmaf_rn(w0, v0b, o1 * alpha))));
            l_run = l_run * alpha + (w0 + w1 + w2 + w3);
            m_run = m_new;
        }
    }
    for (; kp < seq_len; kp += TOTAL_W) {
        if (apply_inst && kp >= inst_mask_begin && kp < inst_mask_end) continue;
        size_t off = (size_t)kp * kv_stride;
        float k0 = __half2float(k_base[off + lane]);
        float k1 = __half2float(k_base[off + lane + half_d]);
        float score = warp_reduce_sum32(__fmaf_rn(q0, k0, q1 * k1));

        float m_new = fmaxf(m_run, score);
        float alpha = (l_run > 0.0f && m_new > m_run) ? exp2f(m_run - m_new) : 1.0f;
        float p     = exp2f(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;

        float v0 = __half2float(v_base[off + lane]);
        float v1 = __half2float(v_base[off + lane + half_d]);
        o0 = __fmaf_rn(o0, alpha, p * v0);
        o1 = __fmaf_rn(o1, alpha, p * v1);
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o0[8][32];
    __shared__ float sm_o1[8][32];
    if (lane == 0) { sm_m[wid] = m_run; sm_l[wid] = l_run; }
    sm_o0[wid][lane] = o0;
    sm_o1[wid][lane] = o1;
    __syncthreads();

    if (wid == 0) {
        float m_tot = sm_m[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) m_tot = fmaxf(m_tot, sm_m[w]);
        float l_tot = 0.0f, a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = (sm_l[w] > 0.0f) ? exp2f(sm_m[w] - m_tot) : 0.0f;
            l_tot += sm_l[w] * sc;
            a0 = __fmaf_rn(sm_o0[w][lane], sc, a0);
            a1 = __fmaf_rn(sm_o1[w][lane], sc, a1);
        }
        float* dst = partial_out + (size_t)(qh * LLM_ATTN_KV_SPLITS + sp) * 66;
        if (lane == 0) { dst[0] = m_tot; dst[1] = l_tot; }
        dst[2 + lane]          = a0;
        dst[2 + lane + half_d] = a1;
    }
}

// Stage 2: Merge 4 KV splits per head (14 warps, 14.8 KB in L2 -> < 2 us!) + optional Q8I quant!
__global__ __launch_bounds__(32, 8)
void llm_attn_decode_merge_kernel(
        const float* __restrict__ partial_out, // [n_heads, LLM_ATTN_KV_SPLITS, 66]
        float* __restrict__ out,               // [1, 896]
        int8_t* __restrict__ out_i8,           // optional fused Q8I-G64 output
        float* __restrict__ out_sc,            // optional fused Q8I-G64 scale [n_heads]
        int head_dim) {
    const int qh = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    const int half_d = head_dim >> 1;
    const float* base = partial_out + (size_t)(qh * LLM_ATTN_KV_SPLITS) * 66;

    float m_tot = -1e30f;
#pragma unroll
    for (int s = 0; s < LLM_ATTN_KV_SPLITS; ++s) {
        m_tot = fmaxf(m_tot, base[s * 66 + 0]);
    }
    float l_tot = 0.0f, a0 = 0.0f, a1 = 0.0f;
#pragma unroll
    for (int s = 0; s < LLM_ATTN_KV_SPLITS; ++s) {
        const float* p = base + s * 66;
        float ls = p[1];
        float sc = (ls > 0.0f) ? exp2f(p[0] - m_tot) : 0.0f;
        l_tot += ls * sc;
        a0 = __fmaf_rn(p[2 + lane], sc, a0);
        a1 = __fmaf_rn(p[2 + lane + half_d], sc, a1);
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float v0 = a0 * inv_l;
    float v1 = a1 * inv_l;
    if (out_i8) {
        float amax = warp_reduce_max32(fmaxf(fabsf(v0), fabsf(v1)));
        float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        int8_t* i8_ptr = out_i8 + qh * head_dim;
        i8_ptr[lane]          = (int8_t)max(-127, min(127, (int)rintf(v0 * inv)));
        i8_ptr[lane + half_d] = (int8_t)max(-127, min(127, (int)rintf(v1 * inv)));
        if (lane == 0) out_sc[qh] = d;
    } else {
        float* out_ptr = out + qh * head_dim;
        out_ptr[lane]          = v0;
        out_ptr[lane + half_d] = v1;
    }
}

// 6. Fused Vectorized float4 SwiGLU on concatenated [N, 2*ffn_dim] -> [N, ffn_dim] (zero 64-bit divmod!)
__global__ __launch_bounds__(256, 4)
void llm_swiglu_kernel(const float* __restrict__ gate_up, float* __restrict__ out, int ffn_dim, int N) {
    int c4 = blockIdx.x * 256 + threadIdx.x;
    int t  = blockIdx.y;
    int ffn4 = ffn_dim >> 2;
    if (c4 >= ffn4 || t >= N) return;
    const float4* row4 = reinterpret_cast<const float4*>(gate_up + (size_t)t * (2 * ffn_dim));
    float4* out4 = reinterpret_cast<float4*>(out + (size_t)t * ffn_dim);
    float4 g = row4[c4];
    float4 u = row4[ffn4 + c4];
    out4[c4] = make_float4(silu_f(g.x) * u.x, silu_f(g.y) * u.y, silu_f(g.z) * u.z, silu_f(g.w) * u.w);
}

// 6b. Fused Single-Token SwiGLU + Q8I-G64 Dynamic Quantization (eliminates 24 barriers + d_ffn_mid roundtrip!)
__global__ __launch_bounds__(128, 8)
void llm_swiglu_quant_q8i_kernel(
        const float* __restrict__ gate_up,
        int8_t* __restrict__ out_i8,
        float* __restrict__ out_sc,
        int ffn_dim) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int kg = blockIdx.x * 4 + wid;
    int n_kg = ffn_dim >> 6;
    if (kg >= n_kg) return;
    int base = kg * 64;
    float a = silu_f(gate_up[base + lane])      * gate_up[ffn_dim + base + lane];
    float b = silu_f(gate_up[base + 32 + lane]) * gate_up[ffn_dim + base + 32 + lane];
    float amax = warp_reduce_max32(fmaxf(fabsf(a), fabsf(b)));
    float d = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    out_i8[base + lane]      = (int8_t)max(-127, min(127, (int)rintf(a * inv)));
    out_i8[base + 32 + lane] = (int8_t)max(-127, min(127, (int)rintf(b * inv)));
    if (lane == 0) out_sc[kg] = d;
}

struct Cv3TokProb {
    int32_t id;
    float   prob;
};

// 7. F32 Numerically-Stable Softmax + LDS-Accelerated Top-K Extraction directly on GPU!
//    Outputs full normalized probs[vocab] (unmodified!) AND sorted top-K Cv3TokProb[top_k] (<=64)!
//    Uses 27 KB LDS s_p[6784] -> 1 global read, 1 global write, ZERO O(K^2) chosen_id scans (~14x faster!)
__global__ __launch_bounds__(256, 2)
void llm_softmax_topk_kernel(
        const float* __restrict__ logits,
        float* __restrict__ probs,
        Cv3TokProb* __restrict__ topk_out,
        int vocab, float inv_temp, int top_k) {
    constexpr int LDS_VOCAB_MAX = 6784;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    __shared__ float s_p[LDS_VOCAB_MAX];
    __shared__ float sm_max[8];
    __shared__ float sm_sum[8];
    __shared__ float s_m_max;
    __shared__ float s_inv_s;
    __shared__ float   sm_v[8];
    __shared__ int32_t sm_i[8];

    const bool use_lds = (vocab <= LDS_VOCAB_MAX);
    const bool valid_scale = isfinite(inv_temp) && (inv_temp > 0.0f);
    // Find maximum finite UNSCALED logit first so tiny temperatures never overflow winning logits to +Inf.
    float mx = -INFINITY;
    if (use_lds) {
        for (int i = tid; i < vocab; i += 256) {
            float v = logits[i];
            if (!isfinite(v)) v = -INFINITY;
            s_p[i] = v;
            if (v > mx) mx = v;
        }
    } else {
        for (int i = tid; i < vocab; i += 256) {
            float v = logits[i];
            if (isfinite(v) && v > mx) mx = v;
        }
    }
    mx = warp_reduce_max32(mx);
    if (lane == 0) sm_max[wid] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = sm_max[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, sm_max[w]);
        s_m_max = m;
    }
    __syncthreads();
    float m_max = s_m_max;
    const bool has_valid = valid_scale && isfinite(m_max);

    float sum = 0.0f;
    if (use_lds) {
        for (int i = tid; i < vocab; i += 256) {
            float v = s_p[i];
            float e = (has_valid && isfinite(v)) ? expf((v - m_max) * inv_temp) : 0.0f;
            if (!isfinite(e)) e = 0.0f;
            s_p[i] = e;
            sum += e;
        }
    } else {
        for (int i = tid; i < vocab; i += 256) {
            float v = logits[i];
            float e = (has_valid && isfinite(v)) ? expf((v - m_max) * inv_temp) : 0.0f;
            if (!isfinite(e)) e = 0.0f;
            probs[i] = e;
            sum += e;
        }
    }
    sum = warp_reduce_sum32(sum);
    if (lane == 0) sm_sum[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < 8; ++w) s += sm_sum[w];
        s_inv_s = (isfinite(s) && s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    __syncthreads();
    float inv_s = s_inv_s;
    if (use_lds) {
        for (int i = tid; i < vocab; i += 256) {
            float p = s_p[i] * inv_s;
            s_p[i] = p;
            probs[i] = p;
        }
    } else {
        for (int i = tid; i < vocab; i += 256) probs[i] *= inv_s;
    }
    __syncthreads();

    int k_lim = min(top_k, 64);
    if (use_lds) {
        for (int r = 0; r < k_lim; ++r) {
            float best_v = -1.0f;
            int32_t best_i = -1;
            for (int i = tid; i < vocab; i += 256) {
                float v = s_p[i];
                if (v > best_v) { best_v = v; best_i = i; }
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float ov = __shfl_xor(best_v, off, 32);
                int32_t oi = __shfl_xor(best_i, off, 32);
                if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                    best_v = ov; best_i = oi;
                }
            }
            if (lane == 0) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
            __syncthreads();
            if (tid == 0) {
                float gv = -1.0f; int32_t gi = -1;
                for (int w = 0; w < 8; ++w) {
                    if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] >= 0 && (gi < 0 || sm_i[w] < gi))) {
                        gv = sm_v[w]; gi = sm_i[w];
                    }
                }
                if (gi >= 0) s_p[gi] = -1.0f;
                topk_out[r] = { gi, gv };
            }
            __syncthreads();
        }
    } else {
        __shared__ int32_t chosen_id[64];
        for (int r = 0; r < k_lim; ++r) {
            float best_v = -1.0f;
            int32_t best_i = -1;
            for (int i = tid; i < vocab; i += 256) {
                float v = probs[i];
                if (v > best_v) {
                    bool taken = false;
                    for (int prev = 0; prev < r; ++prev) {
                        if (chosen_id[prev] == i) { taken = true; break; }
                    }
                    if (!taken) { best_v = v; best_i = i; }
                }
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float ov = __shfl_xor(best_v, off, 32);
                int32_t oi = __shfl_xor(best_i, off, 32);
                if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                    best_v = ov; best_i = oi;
                }
            }
            if (lane == 0) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
            __syncthreads();
            if (tid == 0) {
                float gv = -1.0f; int32_t gi = -1;
                for (int w = 0; w < 8; ++w) {
                    if (sm_v[w] > gv || (sm_v[w] == gv && sm_i[w] >= 0 && (gi < 0 || sm_i[w] < gi))) {
                        gv = sm_v[w]; gi = sm_i[w];
                    }
                }
                chosen_id[r] = gi;
                topk_out[r] = { gi, gv };
            }
            __syncthreads();
        }
    }
}

// 9. GPU-side Zero-WDDM-Sync Ras + Top-K + Top-P Sampler (runs inside decode HIP Graph!)
//    256 threads accelerate full-distribution RAS fallback (~50x faster!) with independent RNG draw!
struct LlmFastState {
    int32_t dec_pos;
    int32_t dec_tok;
    int32_t step;
    int32_t stopped;  // 0=running, 1=max_len, 2=stop_token, 3=kv_overflow, 4=numerical_invalid_distribution
    int32_t min_len;
    int32_t max_len;
    uint64_t rng;
};

__device__ __forceinline__ float cv3_splitmix_u01(uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<float>((z >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__global__ __launch_bounds__(256, 2)
void llm_gpu_ras_sample_kernel(
        const Cv3TokProb* __restrict__ topk,      // [top_k]
        const float*      __restrict__ probs,     // [V]
        const uint8_t*    __restrict__ stop_mask, // [V] (1 if stop token)
        int32_t*          __restrict__ out_toks,  // [max_seq]
        LlmFastState*     __restrict__ st,
        int V, int top_k, float top_p, int win_size, float tau_r, int max_seq) {
    const int tid = threadIdx.x;
    __shared__ int32_t s_mode;       // 0=early-return, 1=have-cand, 2=need-full-fallback
    __shared__ int32_t s_cand;
    __shared__ int32_t s_allow_stop;
    __shared__ int32_t s_n;
    __shared__ float   s_fb_r;
    __shared__ float   sm_blk[256];
    __shared__ int32_t sm_last[256];

    if (tid == 0) {
        s_mode = 0;
        s_cand = -1;
        s_allow_stop = 0;
        s_n = 0;
        s_fb_r = 0.0f;
        if (st->stopped == 0) {
            int n = st->step;
            s_n = n;
            if (n >= st->max_len || n >= max_seq) {
                st->stopped = (n >= max_seq) ? 3 : 1;
            } else {
                bool allow_stop = (n > st->min_len);
                s_allow_stop = allow_stop ? 1 : 0;
                int k = (top_k < 0) ? 0 : ((top_k < 64) ? top_k : 64);
                int32_t nuc_id[64];
                float   nuc_p[64];
                float p_sum = 0.0f;
                int nuc_len = 0;

                for (int i = 0; i < k; ++i) {
                    int32_t id = topk[i].id;
                    float   pr = topk[i].prob;
                    if (id < 0 || id >= V || !isfinite(pr) || pr < 0.0f) pr = 0.0f;
                    if (!allow_stop && id >= 0 && id < V && stop_mask[id]) pr = 0.0f;
                    nuc_id[i] = id;
                    nuc_p[i]  = pr;
                    p_sum += pr;
                    nuc_len = i + 1;
                    if (p_sum > 0.0f && p_sum >= top_p) break;
                }

                int32_t cand = -1;
                float nuc_r = cv3_splitmix_u01(st->rng);
                bool need_fb = (k == 0 || p_sum <= 0.0f);

                if (!need_fb) {
                    float inv_p = 1.0f / p_sum;
                    int32_t last_valid = -1;
                    for (int i = 0; i < nuc_len; ++i) {
                        float pi = nuc_p[i] * inv_p;
                        if (pi <= 0.0f) continue;
                        last_valid = nuc_id[i];
                        nuc_r -= pi;
                        if (nuc_r <= 0.0f) { cand = nuc_id[i]; break; }
                    }
                    if (cand < 0) cand = last_valid;

                    int rep = 0;
                    int w0 = (n > win_size) ? (n - win_size) : 0;
                    for (int t = w0; t < n; ++t) {
                        if (out_toks[t] == cand) ++rep;
                    }
                    if (cand < 0 || (float)rep >= (float)win_size * tau_r) {
                        need_fb = true;
                    }
                }
                if (need_fb) {
                    // Fresh independent RNG draw for full-distribution RAS fallback (zero quantile correlation!)
                    s_fb_r = cv3_splitmix_u01(st->rng);
                    s_mode = 2;
                } else {
                    s_cand = cand;
                    s_mode = 1;
                }
            }
        }
    }
    __syncthreads();

    if (s_mode == 0) return;

    if (s_mode == 2) {
        // 256-thread parallel contiguous-block CDF fallback (exact j=0..V-1 order, ~50x faster!)
        const bool allow_stop = (s_allow_stop != 0);
        const int blk = (V + 255) >> 8;
        const int j0 = tid * blk;
        const int j1 = min(V, j0 + blk);
        float local_s = 0.0f;
        int32_t local_last = -1;
        for (int j = j0; j < j1; ++j) {
            if (!allow_stop && stop_mask[j]) continue;
            float pj = probs[j];
            if (isfinite(pj) && pj > 0.0f) {
                local_s += pj;
                local_last = j;
            }
        }
        sm_blk[tid] = local_s;
        sm_last[tid] = local_last;
        __syncthreads();

        if (tid == 0) {
            float full_s = 0.0f;
            int32_t global_last = -1;
            for (int t = 0; t < 256; ++t) {
                full_s += sm_blk[t];
                if (sm_last[t] >= 0) global_last = sm_last[t];
            }
            int32_t cand = -1;
            if (full_s > 0.0f) {
                float target = s_fb_r * full_s;
                int win_t = -1;
                for (int t = 0; t < 256; ++t) {
                    if (sm_blk[t] <= 0.0f) continue;
                    if (target <= sm_blk[t]) { win_t = t; break; }
                    target -= sm_blk[t];
                }
                if (win_t >= 0) {
                    int w0 = win_t * blk;
                    int w1 = min(V, w0 + blk);
                    for (int j = w0; j < w1; ++j) {
                        if (!allow_stop && stop_mask[j]) continue;
                        float pj = probs[j];
                        if (!isfinite(pj) || pj <= 0.0f) continue;
                        target -= pj;
                        if (target <= 0.0f) { cand = j; break; }
                    }
                }
                if (cand < 0) cand = global_last;
            }
            s_cand = cand;
        }
    }

    if (tid == 0) {
        const int32_t cand = s_cand;
        const int n = s_n;
        const bool allow_stop = (s_allow_stop != 0);
        if (cand < 0 || cand >= V) {
            st->stopped = 4; // Numerical / invalid probability distribution (distinct from token_limit_reached!)
            return;
        }
        if (stop_mask[cand]) {
            st->stopped = allow_stop ? 2 : 4; // 2=Natural EOS; 4=invalid unmasked stop before min_len
            return;
        }
        out_toks[n] = cand;
        st->dec_tok = cand;
        st->step = n + 1;
        if (st->dec_pos + 1 >= max_seq) {
            st->stopped = 3; // KV cache full -> stop cleanly without corrupting KV!
            return;
        }
        st->dec_pos += 1;
        if (n + 1 >= st->max_len) {
            st->stopped = 1;
        }
    }
}

// ============================================================================
// Speech LLM Engine Context (Shared Scratch + FP16 KV + Dynamic ASMR LoRA + Graph)
// ============================================================================
struct LlmLayerPtrs {
    const float* in_norm = nullptr;
    const float* post_norm = nullptr;
    const Rcv3Tensor* qkv_w = nullptr;
    const float* qkv_b = nullptr;
    const Rcv3Tensor* o_w = nullptr;
    const Rcv3Tensor* gu_w = nullptr;
    const Rcv3Tensor* down_w = nullptr;
};

struct LlmEngine {
    const Rcv3Model* model = nullptr;
    rocblas_handle rb = nullptr;
    hipStream_t stream = nullptr;
    int max_seq = 4096;
    int max_prefill = 1024;

    std::vector<LlmLayerPtrs> layers;
    const float* d_speech_emb = nullptr; // [6761, 896] F32
    const float* d_final_norm = nullptr; // [896] F32
    const Rcv3Tensor* t_decoder = nullptr; // [6761, 896] F32
    const __half* h_embed_tokens = nullptr; // [151936, 896] F16 CPU mmap (0 VRAM!)

    // FP16 KV Cache (Sacred Invariant #2: ALWAYS F16!)
    __half* d_kv_slab = nullptr;
    size_t  kv_layer_elems = 0; // max_seq * n_kv * head_dim

    // Scratch buffers (allocated inside external shared slab OR standalone)
    float*  d_x       = nullptr; // [max_prefill, 896]
    float*  d_xnorm   = nullptr; // [max_prefill, 896]
    float*  d_qkv     = nullptr; // [max_prefill, 1152]
    float*  d_attn    = nullptr; // [max_prefill, 896]
    float*  d_ffn_gu  = nullptr; // [max_prefill, 9728]
    float*  d_ffn_mid = nullptr; // [max_prefill, 4864]
    float*  d_logits  = nullptr; // [6761]
    float*  d_probs   = nullptr; // [6761]
    Cv3TokProb* d_topk = nullptr; // [64]
    __half* d_x_f16   = nullptr; // [max_prefill, 4864]
    int8_t* d_x_i8    = nullptr; // [max_prefill, 4864]
    float*  d_x_sc    = nullptr; // [4864/64, max_prefill]
    int32_t* d_dec_pos = nullptr; // inside persistent d_llm_ctrl
    int32_t* d_dec_tok = nullptr; // inside persistent d_llm_ctrl

    // Tiny persistent GPU control buffer (survives shared-slab reuse by Flow/HiFT during streaming!)
    void*         d_llm_ctrl   = nullptr;
    LlmFastState* d_fast_state = nullptr;
    int32_t*      d_out_tokens = nullptr; // [max_seq]
    uint8_t*      d_stop_flags = nullptr; // [llm_speech_vocab]

    // Pinned host staging for 200-byte Top-K readback + fast-state readback (zero page-lock stall!)
    Cv3TokProb*   h_topk_pinned       = nullptr;
    int32_t*      h_dec_pair_pinned   = nullptr;
    LlmFastState* h_fast_state_pinned = nullptr;
    int32_t*      h_batch_toks_pinned = nullptr;

    // Dynamic ASMR LoRA (adapter.f32: 270,336 floats = 1.03 MB VRAM)
    float* d_asmr_lora = nullptr;
    bool   asmr_enabled = false;

    // HIP Graph caches for single-token decode (CPU-synced & GPU-Ras zero-sync)
    hipGraphExec_t decode_graph      = nullptr;
    hipGraphExec_t decode_fast_graph = nullptr;
    bool graph_lora = false;
    int  graph_mask_begin = -1;
    int  graph_mask_end   = -1;
    float graph_temp = -1.0f;
    int   graph_topk = -1;
    bool fast_graph_lora = false;
    int  fast_graph_mask_begin = -1;
    int  fast_graph_mask_end   = -1;
    float fast_graph_temp  = -1.0f;
    int   fast_graph_topk  = -1;
    float fast_graph_topp  = -1.0f;
    int   fast_graph_win   = -1;
    float fast_graph_taur  = -1.0f;

    // Runtime state
    int cur_kv_len = 0;
    int inst_mask_begin = 0;
    int inst_mask_end   = 0;
    int inst_query_start = 0;
    bool full_probs_synced = false;
    std::vector<float> h_probs;

    // External scratch slab ownership flag
    void* owned_scratch = nullptr;

    static size_t required_scratch_bytes(int max_prefill_n = 1024) {
        auto a256 = [](size_t n) { return (n + 255ull) & ~255ull; };
        size_t s = 0;
        s += a256((size_t)max_prefill_n * 896 * 4);   // d_x
        s += a256((size_t)max_prefill_n * 896 * 4);   // d_xnorm
        s += a256((size_t)max_prefill_n * 1152 * 4);  // d_qkv
        s += a256((size_t)max_prefill_n * 896 * 4);   // d_attn
        s += a256((size_t)max_prefill_n * 9728 * 4);  // d_ffn_gu
        s += a256((size_t)max_prefill_n * 4864 * 4);  // d_ffn_mid
        s += a256(6761 * 4);                          // d_logits
        s += a256(6761 * 4);                          // d_probs
        s += a256(64 * sizeof(Cv3TokProb));           // d_topk
        s += a256((size_t)max_prefill_n * 4864 * 2);  // d_x_f16
        s += a256((size_t)max_prefill_n * 4864 * 1);  // d_x_i8
        s += a256((size_t)max_prefill_n * 76 * 4);    // d_x_sc
        return s;
    }

    void bind_scratch(void* slab, int max_prefill_n = 1024) {
        max_prefill = max_prefill_n;
        auto a256 = [](size_t n) { return (n + 255ull) & ~255ull; };
        uint8_t* p = static_cast<uint8_t*>(slab);
        auto take = [&](size_t bytes) -> void* { void* r = p; p += a256(bytes); return r; };
        d_x       = (float*)take((size_t)max_prefill * 896 * 4);
        d_xnorm   = (float*)take((size_t)max_prefill * 896 * 4);
        d_qkv     = (float*)take((size_t)max_prefill * 1152 * 4);
        d_attn    = (float*)take((size_t)max_prefill * 896 * 4);
        d_ffn_gu  = (float*)take((size_t)max_prefill * 9728 * 4);
        d_ffn_mid = (float*)take((size_t)max_prefill * 4864 * 4);
        d_logits  = (float*)take(6761 * 4);
        d_probs   = (float*)take(6761 * 4);
        d_topk    = (Cv3TokProb*)take(64 * sizeof(Cv3TokProb));
        d_x_f16   = (__half*)take((size_t)max_prefill * 4864 * 2);
        d_x_i8    = (int8_t*)take((size_t)max_prefill * 4864 * 1);
        d_x_sc    = (float*)take((size_t)max_prefill * 76 * 4);
        invalidate_graph();
    }

    void init(const Rcv3Model& m, rocblas_handle rb_h, hipStream_t st, void* external_scratch = nullptr, int max_seq_len = 4096, int max_prefill_n = 1024) {
        const auto& c = m.cfg;
        if (c.llm_dim != 896 || c.llm_heads != 14 || c.llm_kv_heads != 2 || c.llm_head_dim != 64 ||
            c.llm_ffn != 4864 || c.llm_layers < 1 || c.llm_layers > 256 ||
            c.llm_vocab <= 0 || c.llm_speech_vocab <= 0 || c.llm_speech_vocab > 6761 ||
            max_seq_len < 1 || max_prefill_n < 1) {
            throw std::runtime_error("Unsupported Speech LLM architecture geometry");
        }
        model = &m;
        rb = rb_h;
        stream = st;
        max_seq = max_seq_len;
        max_prefill = max_prefill_n;

        const auto& t_speech_emb = m.get("llm.speech_embedding.weight");
        if (!t_speech_emb.vram_resident || !t_speech_emb.dev_ptr || !t_speech_emb.host_ptr ||
            t_speech_emb.dtype != RCV3_DTYPE_F32 || t_speech_emb.ndims != 2 ||
            t_speech_emb.ne[0] < static_cast<uint64_t>(c.llm_speech_vocab) || t_speech_emb.ne[1] != 896ull ||
            t_speech_emb.nbytes != t_speech_emb.ne[0] * 896ull * sizeof(float)) {
            throw std::runtime_error("Speech LLM speech_embedding.weight residency/dtype/shape invalid");
        }
        const auto& t_embed_tok = m.get("llm.embed_tokens.weight");
        if (!t_embed_tok.host_ptr || t_embed_tok.dtype != RCV3_DTYPE_F16 || t_embed_tok.ndims != 2 ||
            t_embed_tok.ne[0] < static_cast<uint64_t>(c.llm_vocab) || t_embed_tok.ne[1] != 896ull ||
            t_embed_tok.nbytes != t_embed_tok.ne[0] * 896ull * sizeof(__half)) {
            throw std::runtime_error("Speech LLM embed_tokens.weight dtype/shape invalid");
        }
        d_speech_emb = m.dev<float>("llm.speech_embedding.weight");
        d_final_norm = m.dev<float>("llm.norm.weight");
        t_decoder    = &m.get("llm.llm_decoder.weight");
        cv3_validate_f32_1d_tensor(m.get("llm.norm.weight"), 896);
        cv3_validate_linear_tensor(*t_decoder, static_cast<uint64_t>(c.llm_speech_vocab), 896, true);
        h_embed_tokens = reinterpret_cast<const __half*>(t_embed_tok.host_ptr);

        layers.resize(c.llm_layers);
        uint32_t expected_layer_dtype = 0xFFFFFFFFu;
        for (int i = 0; i < c.llm_layers; ++i) {
            std::string p = "llm.L" + std::to_string(i);
            layers[i].in_norm   = m.dev<float>(p + ".in_norm");
            layers[i].post_norm = m.dev<float>(p + ".post_norm");
            layers[i].qkv_w     = &m.get(p + ".qkv.weight");
            layers[i].qkv_b     = m.dev<float>(p + ".qkv.bias");
            layers[i].o_w       = &m.get(p + ".o.weight");
            layers[i].gu_w      = &m.get(p + ".gate_up.weight");
            layers[i].down_w    = &m.get(p + ".down.weight");
            cv3_validate_f32_1d_tensor(m.get(p + ".in_norm"), 896);
            cv3_validate_f32_1d_tensor(m.get(p + ".post_norm"), 896);
            cv3_validate_linear_tensor(*layers[i].qkv_w, 1152, 896, false);
            cv3_validate_f32_1d_tensor(m.get(p + ".qkv.bias"), 1152);
            cv3_validate_linear_tensor(*layers[i].o_w, 896, 896, false);
            cv3_validate_linear_tensor(*layers[i].gu_w, 9728, 896, false);
            cv3_validate_linear_tensor(*layers[i].down_w, 896, 4864, false);
            const Rcv3Tensor* ws[4] = { layers[i].qkv_w, layers[i].o_w, layers[i].gu_w, layers[i].down_w };
            for (const Rcv3Tensor* wt : ws) {
                if (expected_layer_dtype == 0xFFFFFFFFu) expected_layer_dtype = wt->dtype;
                else if (wt->dtype != expected_layer_dtype)
                    throw std::runtime_error("Speech LLM mixed F16/Q8I layer dtypes are unsupported");
            }
        }

        // Allocate FP16 KV Cache (24 * 2 * max_seq * 2 * 64 * 2 bytes = 48 MB for 4096)
        kv_layer_elems = (size_t)max_seq * m.cfg.llm_kv_heads * m.cfg.llm_head_dim;
        size_t kv_bytes = (size_t)m.cfg.llm_layers * 2 * kv_layer_elems * sizeof(__half);
        HIP_CHECK(hipMalloc(&d_kv_slab, kv_bytes));

        // Allocate persistent control slab sized dynamically for max_seq & speech_vocab (no hardcoded 4096 overflow!)
        auto a256 = [](size_t n) { return (n + 255ull) & ~255ull; };
        size_t out_tok_bytes  = a256((size_t)max_seq * sizeof(int32_t));
        size_t stop_flg_bytes = a256((size_t)m.cfg.llm_speech_vocab);
        HIP_CHECK(hipMalloc(&d_llm_ctrl, 256 + out_tok_bytes + stop_flg_bytes));
        uint8_t* cp = static_cast<uint8_t*>(d_llm_ctrl);
        d_fast_state = reinterpret_cast<LlmFastState*>(cp);
        d_dec_pos    = &d_fast_state->dec_pos;
        d_dec_tok    = &d_fast_state->dec_tok;
        d_out_tokens = reinterpret_cast<int32_t*>(cp + 256);
        d_stop_flags = cp + 256 + out_tok_bytes;
        std::vector<uint8_t> h_stops((size_t)m.cfg.llm_speech_vocab, 0);
        for (int st_id : m.cfg.stop_tokens)
            if (st_id >= 0 && st_id < m.cfg.llm_speech_vocab) h_stops[(size_t)st_id] = 1;
        HIP_CHECK(hipMemcpy(d_stop_flags, h_stops.data(), h_stops.size(), hipMemcpyHostToDevice));

        if (external_scratch) {
            bind_scratch(external_scratch, max_prefill_n);
        } else {
            HIP_CHECK(hipMalloc(&owned_scratch, required_scratch_bytes(max_prefill_n)));
            bind_scratch(owned_scratch, max_prefill_n);
        }
        HIP_CHECK(hipHostMalloc(&h_topk_pinned, 64 * sizeof(Cv3TokProb)));
        HIP_CHECK(hipHostMalloc(&h_dec_pair_pinned, 2 * sizeof(int32_t)));
        HIP_CHECK(hipHostMalloc(&h_fast_state_pinned, sizeof(LlmFastState)));
        HIP_CHECK(hipHostMalloc(&h_batch_toks_pinned, 64 * sizeof(int32_t)));
        h_probs.resize(m.cfg.llm_speech_vocab);
    }

    void load_asmr_lora(const std::string& path) {
        if (!model || model->cfg.llm_layers != 24)
            throw std::runtime_error("ASMR LoRA requires a 24-layer Speech LLM");
        auto f = cv3_open_ifstream(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Invalid ASMR factor container (cannot open)");
        std::streamoff sz_off = f.tellg();
        if (sz_off != static_cast<std::streamoff>(270336 * sizeof(float)))
            throw std::runtime_error("Invalid ASMR factor container (size mismatch)");
        size_t sz = static_cast<size_t>(sz_off);
        f.seekg(0);
        std::vector<float> buf(270336);
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
        if (!f) throw std::runtime_error("Invalid ASMR factor container (read failed)");
        for (float v : buf) if (!std::isfinite(v)) throw std::runtime_error("Non-finite ASMR LoRA weight");
        if (!d_asmr_lora) HIP_CHECK(hipMalloc(&d_asmr_lora, sz));
        HIP_CHECK(hipMemcpy(d_asmr_lora, buf.data(), sz, hipMemcpyHostToDevice));
        asmr_enabled = false;
        invalidate_graph();
    }

    void set_asmr_enabled(bool en) {
        if (en && !d_asmr_lora) throw std::runtime_error("ASMR LoRA not loaded");
        if (asmr_enabled != en) {
            asmr_enabled = en;
            cur_kv_len = 0;
            invalidate_graph();
        }
    }

    void invalidate_graph() {
        if (decode_graph) {
            (void)hipGraphExecDestroy(decode_graph);
            decode_graph = nullptr;
        }
        if (decode_fast_graph) {
            (void)hipGraphExecDestroy(decode_fast_graph);
            decode_fast_graph = nullptr;
        }
        graph_mask_begin = -1;
        graph_mask_end = -1;
        fast_graph_mask_begin = -1;
        fast_graph_mask_end = -1;
    }

    // Sacred Invariant #1: exact L0..17 INSTRUCT mask computation
    static std::pair<int, int> compute_instruct_mask_range(
            Cv3InferenceMode mode,
            size_t prompt_speech_len,
            bool lora_en,
            const std::vector<int>& prompt_text,
            const std::vector<int>& prefix_toks,
            int eop_token_id,
            int max_seq_len) {
        if (mode != CV3_MODE_INSTRUCT || prompt_speech_len != 0 || lora_en || prompt_text.empty())
            return {0, 0};
        int p_len = static_cast<int>(prompt_text.size());
        int pfx_n = 0;
        if (!prefix_toks.empty() && p_len >= (int)prefix_toks.size() &&
            std::equal(prefix_toks.begin(), prefix_toks.end(), prompt_text.begin())) {
            pfx_n = static_cast<int>(prefix_toks.size());
        }
        bool has_eop = (eop_token_id >= 0 && prompt_text.back() == eop_token_id);
        int begin_pos = 1 + pfx_n;
        int end_pos   = has_eop ? p_len : (p_len + 1);
        if (begin_pos < end_pos && end_pos <= max_seq_len)
            return {begin_pos, end_pos};
        return {0, 0};
    }

    void clear_mask() noexcept {
        inst_mask_begin = 0;
        inst_mask_end = 0;
        inst_query_start = 0;
    }

    void run_layer_prefill(int l, int pos0, int N) {
        const auto& c = model->cfg;
        const auto& lp = layers[l];
        GemmScratch gs{rb, d_x_f16, d_x_i8, d_x_sc};

        llm_rmsnorm_kernel<<<N, 256, 0, stream>>>(d_x, lp.in_norm, d_xnorm, c.llm_dim, c.llm_rms_eps);
        cv3_linear(gs, *lp.qkv_w, d_xnorm, lp.qkv_b, d_qkv, 1152, N, c.llm_dim, false, stream);

        // Dynamic ASMR LoRA (ONLY when enabled -> 0 overhead & bit-exact when off!)
        if (asmr_enabled && d_asmr_lora) {
            const float* base = d_asmr_lora + (size_t)l * 11264;
            const float* Aq = base;
            const float* Bq = Aq + 4 * 896;
            const float* Av = Bq + 896 * 4;
            const float* Bv = Av + 4 * 896;
            llm_asmr_lora_qv_kernel<<<N, 256, 0, stream>>>(d_xnorm, Aq, Bq, Av, Bv, d_qkv, CV3_ASMR_LORA_SCALE, c.llm_dim, 896, 128);
        }

        __half* k_c = d_kv_slab + (size_t)(l * 2 + 0) * kv_layer_elems;
        __half* v_c = d_kv_slab + (size_t)(l * 2 + 1) * kv_layer_elems;
        dim3 gr_rope(c.llm_heads + c.llm_kv_heads, N);
        llm_neox_rope_kv_store_kernel<false><<<gr_rope, 32, 0, stream>>>(
            d_qkv, k_c, v_c, pos0, nullptr, c.llm_heads, c.llm_kv_heads, c.llm_head_dim, c.llm_rope_theta);

        // Sacred Invariant #1: mask ONLY layers 0..17, and ONLY for task_token+ queries!
        int mb = (l < CV3_INST_MASK_MAX_LAYER) ? inst_mask_begin : 0;
        int me = (l < CV3_INST_MASK_MAX_LAYER) ? inst_mask_end   : 0;
        dim3 gr_att(c.llm_heads, N);
        llm_attn_prefill_kernel<<<gr_att, 32, 0, stream>>>(
            d_qkv, k_c, v_c, d_attn, pos0, c.llm_heads, c.llm_kv_heads, c.llm_head_dim, mb, me, inst_query_start);

        cv3_linear(gs, *lp.o_w, d_attn, nullptr, d_x, c.llm_dim, N, c.llm_dim, true, stream);

        llm_rmsnorm_kernel<<<N, 256, 0, stream>>>(d_x, lp.post_norm, d_xnorm, c.llm_dim, c.llm_rms_eps);
        cv3_linear(gs, *lp.gu_w, d_xnorm, nullptr, d_ffn_gu, 2 * c.llm_ffn, N, c.llm_dim, false, stream);

        dim3 gr_sw(((c.llm_ffn >> 2) + 255) / 256, N);
        llm_swiglu_kernel<<<gr_sw, 256, 0, stream>>>(d_ffn_gu, d_ffn_mid, c.llm_ffn, N);
        cv3_linear(gs, *lp.down_w, d_ffn_mid, nullptr, d_x, c.llm_dim, N, c.llm_ffn, true, stream);
    }

    void emit_decode_step_kernels(int mb_cfg, int me_cfg, bool lora_cfg) {
        const auto& c = model->cfg;
        GemmScratch gs{rb, d_x_f16, d_x_i8, d_x_sc};

        llm_speech_emb_lookup_kernel<<<(c.llm_dim + 255) / 256, 256, 0, stream>>>(d_speech_emb, d_dec_tok, d_x, c.llm_dim, c.llm_speech_vocab);

        const bool is_q8i = (layers[0].qkv_w->dtype == RCV3_DTYPE_Q8I_G64);
        for (int l = 0; l < c.llm_layers; ++l) {
            const auto& lp = layers[l];
            bool need_lora = (lora_cfg && d_asmr_lora != nullptr);
            if (is_q8i) {
                llm_rmsnorm_quant_q8i_kernel<<<1, 256, 0, stream>>>(
                    d_x, lp.in_norm, need_lora ? d_xnorm : nullptr, d_x_i8, d_x_sc, c.llm_dim, c.llm_rms_eps);
                cv3_linear(gs, *lp.qkv_w, d_xnorm, lp.qkv_b, d_qkv, 1152, 1, c.llm_dim, false, stream, true);
            } else {
                llm_rmsnorm_kernel<<<1, 256, 0, stream>>>(d_x, lp.in_norm, d_xnorm, c.llm_dim, c.llm_rms_eps);
                cv3_linear(gs, *lp.qkv_w, d_xnorm, lp.qkv_b, d_qkv, 1152, 1, c.llm_dim, false, stream, false);
            }

            if (need_lora) {
                const float* base = d_asmr_lora + (size_t)l * 11264;
                const float* Aq = base;
                const float* Bq = Aq + 4 * 896;
                const float* Av = Bq + 896 * 4;
                const float* Bv = Av + 4 * 896;
                llm_asmr_lora_qv_kernel<<<1, 256, 0, stream>>>(d_xnorm, Aq, Bq, Av, Bv, d_qkv, CV3_ASMR_LORA_SCALE, c.llm_dim, 896, 128);
            }

            __half* k_c = d_kv_slab + (size_t)(l * 2 + 0) * kv_layer_elems;
            __half* v_c = d_kv_slab + (size_t)(l * 2 + 1) * kv_layer_elems;
            dim3 gr_rope(c.llm_heads + c.llm_kv_heads, 1);
            llm_neox_rope_kv_store_kernel<true><<<gr_rope, 32, 0, stream>>>(
                d_qkv, k_c, v_c, 0, d_dec_pos, c.llm_heads, c.llm_kv_heads, c.llm_head_dim, c.llm_rope_theta);

            int mb = (l < CV3_INST_MASK_MAX_LAYER) ? mb_cfg : 0;
            int me = (l < CV3_INST_MASK_MAX_LAYER) ? me_cfg : 0;
            dim3 gr_sp(c.llm_heads, LLM_ATTN_KV_SPLITS);
            llm_attn_decode_split_kernel<<<gr_sp, 256, 0, stream>>>(
                d_qkv, k_c, v_c, d_ffn_mid,
                d_dec_pos, c.llm_heads, c.llm_kv_heads, c.llm_head_dim, mb, me);
            llm_attn_decode_merge_kernel<<<c.llm_heads, 32, 0, stream>>>(
                d_ffn_mid, d_attn,
                is_q8i ? d_x_i8 : nullptr, is_q8i ? d_x_sc : nullptr,
                c.llm_head_dim);

            cv3_linear(gs, *lp.o_w, d_attn, nullptr, d_x, c.llm_dim, 1, c.llm_dim, true, stream, is_q8i);

            if (is_q8i) {
                llm_rmsnorm_quant_q8i_kernel<<<1, 256, 0, stream>>>(
                    d_x, lp.post_norm, nullptr, d_x_i8, d_x_sc, c.llm_dim, c.llm_rms_eps);
                cv3_linear(gs, *lp.gu_w, d_xnorm, nullptr, d_ffn_gu, 2 * c.llm_ffn, 1, c.llm_dim, false, stream, true);
                int n_kg_ffn = c.llm_ffn >> 6;
                llm_swiglu_quant_q8i_kernel<<<(n_kg_ffn + 3) / 4, 128, 0, stream>>>(d_ffn_gu, d_x_i8, d_x_sc, c.llm_ffn);
                cv3_linear(gs, *lp.down_w, d_ffn_mid, nullptr, d_x, c.llm_dim, 1, c.llm_ffn, true, stream, true);
            } else {
                llm_rmsnorm_kernel<<<1, 256, 0, stream>>>(d_x, lp.post_norm, d_xnorm, c.llm_dim, c.llm_rms_eps);
                cv3_linear(gs, *lp.gu_w, d_xnorm, nullptr, d_ffn_gu, 2 * c.llm_ffn, 1, c.llm_dim, false, stream, false);
                dim3 gr_sw(((c.llm_ffn >> 2) + 255) / 256, 1);
                llm_swiglu_kernel<<<gr_sw, 256, 0, stream>>>(d_ffn_gu, d_ffn_mid, c.llm_ffn, 1);
                cv3_linear(gs, *lp.down_w, d_ffn_mid, nullptr, d_x, c.llm_dim, 1, c.llm_ffn, true, stream, false);
            }
        }

        // Final norm -> F32 llm_decoder -> F32 softmax + Top-K extraction (clamped to <=64!)
        if (!std::isfinite(c.temperature) || c.temperature <= 0.0f || !std::isfinite(1.0f / c.temperature))
            throw std::runtime_error("LLM temperature must be finite and positive");
        int k_eff = std::min(std::max(c.top_k, 0), 64);
        llm_rmsnorm_kernel<<<1, 256, 0, stream>>>(d_x, d_final_norm, d_xnorm, c.llm_dim, c.llm_rms_eps);
        cv3_linear(gs, *t_decoder, d_xnorm, nullptr, d_logits, c.llm_speech_vocab, 1, c.llm_dim, false, stream);
        llm_softmax_topk_kernel<<<1, 256, 0, stream>>>(d_logits, d_probs, d_topk, c.llm_speech_vocab, 1.0f / c.temperature, k_eff);
    }

    void ensure_decode_graph() {
        const auto& c = model->cfg;
        int k_eff = std::min(std::max(c.top_k, 0), 64);
        if (decode_graph && graph_lora == asmr_enabled &&
            graph_mask_begin == inst_mask_begin && graph_mask_end == inst_mask_end &&
            graph_temp == c.temperature && graph_topk == k_eff) {
            return;
        }
        if (decode_graph) { (void)hipGraphExecDestroy(decode_graph); decode_graph = nullptr; }
        struct CaptureGuard {
            hipStream_t s; bool active = false;
            ~CaptureGuard() { if (active) { hipGraph_t tmp = nullptr; (void)hipStreamEndCapture(s, &tmp); if (tmp) (void)hipGraphDestroy(tmp); } }
        } cap_guard{stream, false};
        struct GraphOwner {
            hipGraph_t gr = nullptr;
            ~GraphOwner() { if (gr) (void)hipGraphDestroy(gr); }
        } graph_owner;
        HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        cap_guard.active = true;
        emit_decode_step_kernels(inst_mask_begin, inst_mask_end, asmr_enabled);
        cap_guard.active = false;
        HIP_CHECK(hipStreamEndCapture(stream, &graph_owner.gr));
        HIP_CHECK(hipGraphInstantiate(&decode_graph, graph_owner.gr, nullptr, nullptr, 0));
        graph_lora = asmr_enabled;
        graph_mask_begin = inst_mask_begin;
        graph_mask_end = inst_mask_end;
        graph_temp = c.temperature;
        graph_topk = k_eff;
    }

    void ensure_decode_fast_graph() {
        const auto& c = model->cfg;
        int k_eff = std::min(std::max(c.top_k, 0), 64);
        if (decode_fast_graph && fast_graph_lora == asmr_enabled &&
            fast_graph_mask_begin == inst_mask_begin && fast_graph_mask_end == inst_mask_end &&
            fast_graph_temp == c.temperature && fast_graph_topk == k_eff &&
            fast_graph_topp == c.top_p && fast_graph_win == c.win_size && fast_graph_taur == c.tau_r) {
            return;
        }
        if (decode_fast_graph) { (void)hipGraphExecDestroy(decode_fast_graph); decode_fast_graph = nullptr; }
        struct CaptureGuard {
            hipStream_t s; bool active = false;
            ~CaptureGuard() { if (active) { hipGraph_t tmp = nullptr; (void)hipStreamEndCapture(s, &tmp); if (tmp) (void)hipGraphDestroy(tmp); } }
        } cap_guard{stream, false};
        struct GraphOwner {
            hipGraph_t gr = nullptr;
            ~GraphOwner() { if (gr) (void)hipGraphDestroy(gr); }
        } graph_owner;
        HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        cap_guard.active = true;
        emit_decode_step_kernels(inst_mask_begin, inst_mask_end, asmr_enabled);
        llm_gpu_ras_sample_kernel<<<1, 256, 0, stream>>>(
            d_topk, d_probs, d_stop_flags, d_out_tokens, d_fast_state,
            c.llm_speech_vocab, k_eff, c.top_p, c.win_size, c.tau_r, max_seq);
        cap_guard.active = false;
        HIP_CHECK(hipStreamEndCapture(stream, &graph_owner.gr));
        HIP_CHECK(hipGraphInstantiate(&decode_fast_graph, graph_owner.gr, nullptr, nullptr, 0));
        fast_graph_lora = asmr_enabled;
        fast_graph_mask_begin = inst_mask_begin;
        fast_graph_mask_end = inst_mask_end;
        fast_graph_temp = c.temperature;
        fast_graph_topk = k_eff;
        fast_graph_topp = c.top_p;
        fast_graph_win  = c.win_size;
        fast_graph_taur = c.tau_r;
    }

    // Build prefill input embeddings [N_total, 896] F32 on host & run batched prefill + step-0 probs!
    // Matches exact CosyVoice3 sequence: [SOS, prompt_text..., text..., TASK, (prompt_speech_tokens...)]
    void build_and_run_prefill_logits(
            const std::vector<int>& prompt_text,
            const std::vector<int>& text_tokens,
            const std::vector<int>& prompt_speech_tokens,
            Cv3InferenceMode mode,
            const std::vector<int>& prefix_toks,
            int eop_token_id) {
        const auto& c = model->cfg;
        cur_kv_len = 0;

        auto [mb, me] = compute_instruct_mask_range(
            mode, prompt_speech_tokens.size(), asmr_enabled, prompt_text, prefix_toks, eop_token_id, max_seq);
        inst_mask_begin = mb;
        inst_mask_end = me;
        inst_query_start = 1 + static_cast<int>(prompt_text.size() + text_tokens.size());

        const size_t n_total = 1 + prompt_text.size() + text_tokens.size() + 1 + prompt_speech_tokens.size();
        if ((int)n_total > max_prefill || (int)n_total >= max_seq) {
            throw Cv3EngineError(
                Cv3ErrorKind::ContextLengthExceeded, 400, "invalid_request_error", "input", "context_length_exceeded",
                "Prefill sequence exceeds LLM capacity.",
                "prefill=" + std::to_string(n_total) + " max_seq=" + std::to_string(max_seq));
        }

        const float* h_speech_emb = reinterpret_cast<const float*>(model->get("llm.speech_embedding.weight").host_ptr);
        std::vector<float> h_in(n_total * c.llm_dim);
        size_t row = 0;
        auto put_speech = [&](int tok) {
            if (tok < 0 || tok >= c.llm_speech_vocab)
                throw std::runtime_error("Speech token ID out of range");
            std::memcpy(h_in.data() + (row++) * c.llm_dim, h_speech_emb + (size_t)tok * c.llm_dim, c.llm_dim * sizeof(float));
        };
        auto put_text = [&](int tok) {
            if (tok < 0 || tok >= c.llm_vocab)
                throw std::runtime_error("Text token ID out of range");
            const __half* src = h_embed_tokens + (size_t)tok * c.llm_dim;
            float* dst = h_in.data() + (row++) * c.llm_dim;
            for (int d = 0; d < c.llm_dim; ++d) dst[d] = __half2float(src[d]);
        };

        put_speech(c.sos_token_id);
        for (int t : prompt_text) put_text(t);
        for (int t : text_tokens) put_text(t);
        put_speech(c.task_token_id);
        for (int t : prompt_speech_tokens) put_speech(t);

        HIP_CHECK(hipMemcpyAsync(d_x, h_in.data(), h_in.size() * sizeof(float), hipMemcpyHostToDevice, stream));
        for (int l = 0; l < c.llm_layers; ++l) run_layer_prefill(l, 0, static_cast<int>(n_total));
        cur_kv_len = static_cast<int>(n_total);

        GemmScratch gs{rb, d_x_f16, d_x_i8, d_x_sc};
        if (!std::isfinite(c.temperature) || c.temperature <= 0.0f || !std::isfinite(1.0f / c.temperature))
            throw std::runtime_error("LLM temperature must be finite and positive");
        int k_eff = std::min(std::max(c.top_k, 0), 64);
        const float* d_last_h = d_x + (n_total - 1) * c.llm_dim;
        llm_rmsnorm_kernel<<<1, 256, 0, stream>>>(d_last_h, d_final_norm, d_xnorm, c.llm_dim, c.llm_rms_eps);
        cv3_linear(gs, *t_decoder, d_xnorm, nullptr, d_logits, c.llm_speech_vocab, 1, c.llm_dim, false, stream);
        llm_softmax_topk_kernel<<<1, 256, 0, stream>>>(d_logits, d_probs, d_topk, c.llm_speech_vocab, 1.0f / c.temperature, k_eff);
        HIP_CHECK_KERNEL();
    }

    void prefill_and_compute_step0_probs(
            const std::vector<int>& prompt_text,
            const std::vector<int>& text_tokens,
            const std::vector<int>& prompt_speech_tokens,
            Cv3InferenceMode mode,
            const std::vector<int>& prefix_toks,
            int eop_token_id) {
        const auto& c = model->cfg;
        build_and_run_prefill_logits(prompt_text, text_tokens, prompt_speech_tokens, mode, prefix_toks, eop_token_id);
        int k_copy = std::min(std::max(c.top_k, 0), 64);
        if (k_copy > 0)
            HIP_CHECK(hipMemcpyAsync(h_topk_pinned, d_topk, k_copy * sizeof(Cv3TokProb), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(h_probs.data(), d_probs, c.llm_speech_vocab * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        full_probs_synced = true;
    }

    // Run 1 decode step using HIP Graph (copies ONLY Top-K to pinned host RAM!)
    void decode_one_token(int token_id) {
        const auto& c = model->cfg;
        if (cur_kv_len >= max_seq) {
            throw Cv3EngineError(
                Cv3ErrorKind::KvCacheLimitReached, 500, "server_error", nullptr, "token_limit_reached",
                "TTS generation failed: speech token/KV limit reached before stop token.",
                "kv_len=" + std::to_string(cur_kv_len) + " max_seq=" + std::to_string(max_seq));
        }
        h_dec_pair_pinned[0] = cur_kv_len;
        h_dec_pair_pinned[1] = token_id;
        HIP_CHECK(hipMemcpyAsync(d_dec_pos, h_dec_pair_pinned, 2 * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        ensure_decode_graph();
        HIP_CHECK(hipGraphLaunch(decode_graph, stream));
        ++cur_kv_len;
        int k_copy = std::min(std::max(c.top_k, 0), 64);
        if (k_copy > 0)
            HIP_CHECK(hipMemcpyAsync(h_topk_pinned, d_topk, k_copy * sizeof(Cv3TokProb), hipMemcpyDeviceToHost, stream));
        HIP_CHECK_KERNEL();
        HIP_CHECK(hipStreamSynchronize(stream));
        full_probs_synced = false;
    }

    // Exact Ras + Top-K + Top-P sampler: uses GPU-extracted Top-K for top_k<=64 and exact CPU partial_sort for top_k>64!
    int sample_from_probs(bool allow_stop, const std::vector<int>& accepted, std::mt19937& rng) {
        const auto& c = model->cfg;
        const int V = c.llm_speech_vocab;
        const int k_req = std::min(std::max(c.top_k, 0), V);
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        float fallback_r = dist(rng);

        auto ensure_full_probs = [&]() {
            if (!full_probs_synced) {
                HIP_CHECK(hipMemcpyAsync(h_probs.data(), d_probs, V * sizeof(float), hipMemcpyDeviceToHost, stream));
                HIP_CHECK(hipStreamSynchronize(stream));
                full_probs_synced = true;
            }
        };

        std::vector<Cv3TokProb> nuc_vec;
        const Cv3TokProb* topk_src = h_topk_pinned;
        if (k_req > 64) {
            ensure_full_probs();
            nuc_vec.resize(V);
            for (int j = 0; j < V; ++j) {
                float pj = h_probs[j];
                nuc_vec[j] = { j, (std::isfinite(pj) && pj >= 0.0f) ? pj : -1.0f };
            }
            std::partial_sort(nuc_vec.begin(), nuc_vec.begin() + k_req, nuc_vec.end(),
                [](const Cv3TokProb& a, const Cv3TokProb& b) {
                    return (a.prob > b.prob) || (a.prob == b.prob && a.id < b.id);
                });
            topk_src = nuc_vec.data();
        }

        std::vector<Cv3TokProb> nuc(static_cast<size_t>(k_req));
        float p_sum = 0.0f;
        int nuc_len = k_req;
        for (int i = 0; i < k_req; ++i) {
            nuc[i] = topk_src[i];
            if (nuc[i].id < 0 || nuc[i].id >= V || !std::isfinite(nuc[i].prob) || nuc[i].prob < 0.0f) nuc[i].prob = 0.0f;
            if (!allow_stop && c.stop_tokens.count(nuc[i].id)) nuc[i].prob = 0.0f;
            p_sum += nuc[i].prob;
            if (p_sum > 0.0f && p_sum >= c.top_p) { nuc_len = i + 1; break; }
        }

        if (k_req > 0 && p_sum > 0.0f) {
            float inv_p = 1.0f / p_sum;
            for (int i = 0; i < nuc_len; ++i) nuc[i].prob *= inv_p;

            float nuc_r = fallback_r;
            int cand = -1;
            int last_valid = -1;
            for (int i = 0; i < nuc_len; ++i) {
                if (nuc[i].prob <= 0.0f) continue;
                last_valid = nuc[i].id;
                nuc_r -= nuc[i].prob;
                if (nuc_r <= 0.0f) { cand = nuc[i].id; break; }
            }
            if (cand < 0) cand = last_valid;
            if (cand >= 0) {
                int rep = 0;
                int start = std::max(0, (int)accepted.size() - c.win_size);
                for (int t = start; t < (int)accepted.size(); ++t)
                    if (accepted[t] == cand) ++rep;
                if (rep < c.win_size * c.tau_r) return cand;
            }
        }

        // Full-distribution fallback (top_k==0, all-stop top-k, or repetition fallback — skipping masked stop tokens!)
        ensure_full_probs();
        float full_s = 0.0f;
        for (int j = 0; j < V; ++j) {
            if (!allow_stop && c.stop_tokens.count(j)) continue;
            if (std::isfinite(h_probs[j]) && h_probs[j] > 0.0f) full_s += h_probs[j];
        }
        if (full_s <= 0.0f) return -1;
        float fb_r = dist(rng);
        float target = fb_r * full_s;
        int fb_last_valid = -1;
        for (int j = 0; j < V; ++j) {
            if (!allow_stop && c.stop_tokens.count(j)) continue;
            float pj = h_probs[j];
            if (!std::isfinite(pj) || pj <= 0.0f) continue;
            fb_last_valid = j;
            target -= pj;
            if (target <= 0.0f) return j;
        }
        return fb_last_valid;
    }

    // Complete LLM generation job with automatic RAII mask cleanup & silent-token filter!
    struct GenerateResult {
        std::vector<int> accepted_tokens;
        std::vector<int> emitted_tokens; // silence runs > 5 filtered out for vocoder
        std::vector<float> step0_probs;
        bool stop_reached = false;
        bool cancelled = false;
    };

    GenerateResult generate(
            const std::vector<int>& prompt_text,
            const std::vector<int>& text_tokens,
            const std::vector<int>& prompt_speech_tokens,
            Cv3InferenceMode mode,
            const std::vector<int>& prefix_toks,
            int eop_token_id,
            uint32_t seed = 12345,
            int max_new_tokens = -1,
            std::atomic<bool>* cancel = nullptr,
            const std::function<void(uint64_t, uint64_t, uint64_t)>& on_step = nullptr) {
        const auto& c = model->cfg;
        struct MaskResetGuard { LlmEngine* self; ~MaskResetGuard() { self->clear_mask(); } } guard{this};

        GenerateResult res;
        prefill_and_compute_step0_probs(prompt_text, text_tokens, prompt_speech_tokens, mode, prefix_toks, eop_token_id);
        res.step0_probs = h_probs;

        std::mt19937 rng(seed);
        auto clamp_budget = [&](float ratio) -> int {
            if (!std::isfinite(ratio) || ratio <= 0.0f) return 0;
            double d = std::floor(static_cast<double>(text_tokens.size()) * static_cast<double>(ratio));
            if (!std::isfinite(d) || d <= 0.0) return 0;
            return (d >= static_cast<double>(max_seq)) ? max_seq : static_cast<int>(d);
        };
        const int min_len = clamp_budget(c.min_token_text_ratio);
        const int max_len = clamp_budget(c.max_token_text_ratio);
        const int limit = (max_new_tokens > 0) ? std::min(max_new_tokens, max_len) : max_len;
        if (limit <= 0) {
            if (max_new_tokens <= 0) {
                throw Cv3EngineError(
                    Cv3ErrorKind::TokenLimitReached, 500, "server_error", nullptr, "token_limit_reached",
                    "TTS generation failed: speech token limit reached before stop token.",
                    "accepted=0 max_len=" + std::to_string(max_len));
            }
            return res;
        }

        uint32_t silent_run = 0;
        for (int n = 0; ; ++n) {
            if (cancel && cancel->load(std::memory_order_acquire)) {
                res.cancelled = true;
                cur_kv_len = 0;
                return res;
            }
            if (n >= max_len) {
                cur_kv_len = 0;
                throw Cv3EngineError(
                    Cv3ErrorKind::TokenLimitReached, 500, "server_error", nullptr, "token_limit_reached",
                    "TTS generation failed: speech token limit reached before stop token.",
                    "accepted=" + std::to_string(res.accepted_tokens.size()) + " max_len=" + std::to_string(max_len));
            }
            bool allow_stop = (n > min_len);
            int tok = sample_from_probs(allow_stop, res.accepted_tokens, rng);
            if (tok < 0) {
                cur_kv_len = 0;
                throw Cv3EngineError(
                    Cv3ErrorKind::GenerationFailed, 500, "server_error", nullptr, "generation_failed",
                    "TTS generation failed: LLM produced an invalid numerical probability distribution.",
                    "cpu_sampler_invalid_distribution accepted=" + std::to_string(res.accepted_tokens.size()));
            }
            if (c.stop_tokens.count(tok)) {
                if (allow_stop) { res.stop_reached = true; break; }
                throw std::runtime_error("LLM sampler selected stop token before min_len");
            }
            res.accepted_tokens.push_back(tok);
            bool is_sil = c.silent_tokens.count(tok) != 0;
            silent_run = is_sil ? (silent_run + 1) : 0;
            if (silent_run <= 5) res.emitted_tokens.push_back(tok);
            if (on_step) on_step(res.accepted_tokens.size(), res.emitted_tokens.size(), (uint64_t)cur_kv_len);
            if (n + 1 >= limit) {
                if (max_new_tokens <= 0) {
                    cur_kv_len = 0;
                    throw Cv3EngineError(
                        Cv3ErrorKind::TokenLimitReached, 500, "server_error", nullptr, "token_limit_reached",
                        "TTS generation failed: speech token limit reached before stop token.",
                        "accepted=" + std::to_string(res.accepted_tokens.size()) + " max_len=" + std::to_string(max_len));
                }
                break;
            }
            decode_one_token(tok);
        }
        return res;
    }

    // Zero-WDDM-Sync Production Generator: runs GPU-side Ras sampler inside HIP Graph
    // in async batches of `batch_size` (default 16) with ONE WDDM sync per batch!
    // Optional `on_batch(emitted_tokens, stop_reached)` returns false to cancel immediately!
    GenerateResult generate_fast(
            const std::vector<int>& prompt_text,
            const std::vector<int>& text_tokens,
            const std::vector<int>& prompt_speech_tokens,
            Cv3InferenceMode mode,
            const std::vector<int>& prefix_toks,
            int eop_token_id,
            uint32_t seed = 12345,
            int max_new_tokens = -1,
            int batch_size = 16,
            const std::function<bool(const std::vector<int>&, size_t, bool)>& on_batch = nullptr,
            std::atomic<bool>* cancel = nullptr) {
        const auto& c = model->cfg;
        struct MaskResetGuard { LlmEngine* self; ~MaskResetGuard() { self->clear_mask(); } } guard{this};

        GenerateResult res;
        auto clamp_budget = [&](float ratio) -> int {
            if (!std::isfinite(ratio) || ratio <= 0.0f) return 0;
            double d = std::floor(static_cast<double>(text_tokens.size()) * static_cast<double>(ratio));
            if (!std::isfinite(d) || d <= 0.0) return 0;
            return (d >= static_cast<double>(max_seq)) ? max_seq : static_cast<int>(d);
        };
        const int min_len = clamp_budget(c.min_token_text_ratio);
        const int max_len = clamp_budget(c.max_token_text_ratio);
        const int limit = (max_new_tokens > 0) ? std::min(max_new_tokens, max_len) : max_len;
        if (limit <= 0) {
            if (max_new_tokens <= 0) {
                throw Cv3EngineError(
                    Cv3ErrorKind::TokenLimitReached, 500, "server_error", nullptr, "token_limit_reached",
                    "TTS generation failed: speech token limit reached before stop token.",
                    "accepted=0 max_len=" + std::to_string(max_len));
            }
            return res;
        }
        if (cancel && cancel->load(std::memory_order_acquire)) {
            res.cancelled = true;
            return res;
        }

        struct LlmStreamSyncGuard {
            hipStream_t s;
            bool synced = true;
            ~LlmStreamSyncGuard() { if (!synced) (void)hipStreamSynchronize(s); }
        } stream_guard{stream, true};

        stream_guard.synced = false;
        build_and_run_prefill_logits(prompt_text, text_tokens, prompt_speech_tokens, mode, prefix_toks, eop_token_id);
        const int n_total = cur_kv_len;

        // Initialize GPU fast-sampler state (dec_pos starts at n_total - 1; step 0 increments to n_total!)
        LlmFastState init_st{};
        init_st.dec_pos = static_cast<int32_t>(n_total) - 1;
        init_st.dec_tok = 0;
        init_st.step    = 0;
        init_st.stopped = 0;
        init_st.min_len = min_len;
        init_st.max_len = std::min(limit, max_seq);
        init_st.rng     = (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL) ^ 0xBF58476D1CE4E5B9ULL;
        *h_fast_state_pinned = init_st;
        HIP_CHECK(hipMemcpyAsync(d_fast_state, h_fast_state_pinned, sizeof(LlmFastState), hipMemcpyHostToDevice, stream));

        // Sample token 0 on GPU immediately!
        int k_eff = std::min(std::max(c.top_k, 0), 64);
        llm_gpu_ras_sample_kernel<<<1, 256, 0, stream>>>(
            d_topk, d_probs, d_stop_flags, d_out_tokens, d_fast_state,
            c.llm_speech_vocab, k_eff, c.top_p, c.win_size, c.tau_r, max_seq);

        ensure_decode_fast_graph();

        int fetched = 0;
        uint32_t silent_run = 0;
        int bs = std::max(1, std::min(batch_size, 64));

        while (true) {
            if (cancel && cancel->load(std::memory_order_acquire)) {
                res.cancelled = true;
                cur_kv_len = 0;
                return res; // LlmStreamSyncGuard drains pending H2D / kernels before returning!
            }
            // Note: on first iteration step 0 was already queued; queue (bs - 1) more so total = bs tokens!
            int steps_to_queue = (fetched == 0)
                ? std::min(bs - 1, std::max(0, init_st.max_len - 1))
                : std::min(bs, std::max(0, init_st.max_len - fetched));
            int max_copy = std::min(bs, std::max(0, init_st.max_len - fetched));

            // Re-ensure graph if streaming on_batch grew the shared scratch slab!
            ensure_decode_fast_graph();
            stream_guard.synced = false;
            for (int r = 0; r < steps_to_queue; ++r) {
                HIP_CHECK(hipGraphLaunch(decode_fast_graph, stream));
            }
            // Single coalesced async D2H readback (state + pinned token batch) -> ONE WDDM sync!
            HIP_CHECK(hipMemcpyAsync(h_fast_state_pinned, d_fast_state, sizeof(LlmFastState), hipMemcpyDeviceToHost, stream));
            if (max_copy > 0) {
                HIP_CHECK(hipMemcpyAsync(h_batch_toks_pinned, d_out_tokens + fetched, (size_t)max_copy * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            }
            HIP_CHECK_KERNEL();
            HIP_CHECK(hipStreamSynchronize(stream));
            stream_guard.synced = true;

            int cur_step = h_fast_state_pinned->step;
            int stopped  = h_fast_state_pinned->stopped;
            cur_kv_len   = h_fast_state_pinned->dec_pos + 1;
            if (cur_step > fetched) {
                int n_new = std::min(cur_step - fetched, max_copy);
                for (int i = 0; i < n_new; ++i) {
                    int tok = h_batch_toks_pinned[i];
                    res.accepted_tokens.push_back(tok);
                    bool is_sil = c.silent_tokens.count(tok) != 0;
                    silent_run = is_sil ? (silent_run + 1) : 0;
                    if (silent_run <= 5) res.emitted_tokens.push_back(tok);
                }
                fetched += n_new;
            }
            if (stopped != 0 || fetched >= init_st.max_len) {
                res.stop_reached = (stopped == 2);
                if (stopped == 4) {
                    cur_kv_len = 0;
                    throw Cv3EngineError(
                        Cv3ErrorKind::GenerationFailed, 500, "server_error", nullptr, "generation_failed",
                        "TTS generation failed: LLM produced an invalid numerical probability distribution.",
                        "invalid_distribution accepted=" + std::to_string(res.accepted_tokens.size()));
                }
                if (stopped == 3) {
                    int kv_at_fail = cur_kv_len;
                    cur_kv_len = 0;
                    throw Cv3EngineError(
                        Cv3ErrorKind::KvCacheLimitReached, 500, "server_error", nullptr, "token_limit_reached",
                        "TTS generation failed: speech token/KV limit reached before stop token.",
                        "kv_len=" + std::to_string(kv_at_fail) + " max_seq=" + std::to_string(max_seq));
                }
                if (max_new_tokens <= 0 && !res.stop_reached) {
                    cur_kv_len = 0;
                    throw Cv3EngineError(
                        Cv3ErrorKind::TokenLimitReached, 500, "server_error", nullptr, "token_limit_reached",
                        "TTS generation failed: speech token limit reached before stop token.",
                        "accepted=" + std::to_string(res.accepted_tokens.size()) + " max_len=" + std::to_string(init_st.max_len));
                }
                if (on_batch && !on_batch(res.emitted_tokens, res.accepted_tokens.size(), true)) {
                    res.cancelled = true;
                }
                break;
            }
            if (on_batch && !on_batch(res.emitted_tokens, res.accepted_tokens.size(), false)) {
                res.cancelled = true;
                cur_kv_len = 0;
                return res;
            }
        }
        return res;
    }

    void destroy() {
        invalidate_graph();
        if (d_kv_slab) { (void)hipFree(d_kv_slab); d_kv_slab = nullptr; }
        if (d_llm_ctrl) { (void)hipFree(d_llm_ctrl); d_llm_ctrl = nullptr; }
        if (owned_scratch) { (void)hipFree(owned_scratch); owned_scratch = nullptr; }
        if (d_asmr_lora) { (void)hipFree(d_asmr_lora); d_asmr_lora = nullptr; }
        if (h_topk_pinned) { (void)hipHostFree(h_topk_pinned); h_topk_pinned = nullptr; }
        if (h_dec_pair_pinned) { (void)hipHostFree(h_dec_pair_pinned); h_dec_pair_pinned = nullptr; }
        if (h_fast_state_pinned) { (void)hipHostFree(h_fast_state_pinned); h_fast_state_pinned = nullptr; }
        if (h_batch_toks_pinned) { (void)hipHostFree(h_batch_toks_pinned); h_batch_toks_pinned = nullptr; }
    }
    ~LlmEngine() { destroy(); }
};
