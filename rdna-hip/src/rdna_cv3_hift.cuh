#pragma once

#include "rdna_cv3_isa.cuh"
#include "rdna_cv3_format.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// ============================================================================
// Native 100% FP32 HIP CausalHiFTGenerator Vocoder (RDNA 4 + RDNA 3)
// Sacred Invariant #6: ZERO quantization in HiFT, F0, Snake, STFT/iSTFT!
// Channel-Last [T, C] Architecture:
//   - 100% coalesced float4 im2col & Snake activations (eliminates 32x stride-T scatter)
//   - Direct-to-output rocBLAS FP32 SGEMM (zero d_gemm_y copy, beta=1.0f residual add)
//   - Zero-copy K=1 convolutions (f0_classifier, source_downs.2) & zero-copy !finalize slicing
//   - Fused bias+Snake (36x) & bias+ELU (5x)
//   - 100% GPU-resident F32 STFT16 & iSTFT16 OLA (zero CPU round-trips!)
// ============================================================================

static constexpr float CV3_PI = 3.14159265358979323846f;

// 1. Exact GGML bilinear speed scaling in [T, 80] layout (coalesced across 80 channels)
__global__ __launch_bounds__(256, 4)
void hift_mel_speed_tc_kernel(
        const float* __restrict__ mel_in,  // [T_in, 80]
        float* __restrict__ mel_out,       // [T_out, 80]
        int T_in, int T_out) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T_out * 80;
    if (idx >= tot) return;
    int t = (int)(idx / 80);
    int c = (int)(idx % 80);
    float sf = (float)T_out / (float)T_in;
    float x = ((float)t + 0.5f) / sf - 0.5f;
    int x0 = max(0, min((int)floorf(x), T_in - 1));
    int x1 = max(0, min((int)floorf(x) + 1, T_in - 1));
    float dx = fmaxf(0.0f, fminf(x - (float)x0, 1.0f));
    float a = mel_in[(size_t)x0 * 80 + c];
    float b = mel_in[(size_t)x1 * 80 + c];
    mel_out[idx] = __fmaf_rn(b - a, dx, a);
}

// 2a. Vectorized float4 channel-last im2col: x [T_in, C_in] -> col [T_strip, K, C_in] (C_in % 4 == 0)
__global__ __launch_bounds__(256, 4)
void hift_im2col_tc_f4_kernel(
        const float4* __restrict__ x, // [T_in, C_in/4]
        float4* __restrict__ col,     // [T_strip, K, C_in/4]
        int C_in4, int T_in, int K, int stride, int dil, int left_pad,
        int t_out0, int T_strip) {
    int col_k4 = K * C_in4;
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T_strip * col_k4;
    if (idx >= tot) return;
    int ts = (int)(idx / col_k4);
    int rem = (int)(idx % col_k4);
    int k   = rem / C_in4;
    int ic4 = rem % C_in4;
    int t_src = (t_out0 + ts) * stride - left_pad + k * dil;
    col[idx] = (t_src >= 0 && t_src < T_in)
        ? x[(size_t)t_src * C_in4 + ic4]
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// 2b. Scalar fallback channel-last im2col (used only for source_downs with C_in = 18)
__global__ __launch_bounds__(256, 4)
void hift_im2col_tc_f1_kernel(
        const float* __restrict__ x, // [T_in, C_in]
        float* __restrict__ col,     // [T_strip, K, C_in]
        int C_in, int T_in, int K, int stride, int dil, int left_pad,
        int t_out0, int T_strip) {
    int col_k = K * C_in;
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T_strip * col_k;
    if (idx >= tot) return;
    int ts = (int)(idx / col_k);
    int rem = (int)(idx % col_k);
    int k  = rem / C_in;
    int ic = rem % C_in;
    int t_src = (t_out0 + ts) * stride - left_pad + k * dil;
    col[idx] = (t_src >= 0 && t_src < T_in) ? x[(size_t)t_src * C_in + ic] : 0.0f;
}

// 3. Coalesced in-place Bias + Activation on [T, C]
//    ACT_MODE: 0=none (bias only), 1=ELU, 3=abs(f0 classifier)
template <int ACT_MODE>
__global__ __launch_bounds__(256, 4)
void hift_bias_act_tc_kernel(
        float* __restrict__ y,          // [T, C]
        const float* __restrict__ bias, // [C]
        int C, int T) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T * C;
    if (idx >= tot) return;
    int c = (int)(idx % C);
    float v = y[idx] + bias[c];
    if constexpr (ACT_MODE == 1) v = elu_f(v);
    else if constexpr (ACT_MODE == 3) v = fabsf(v);
    y[idx] = v;
}

// 4a. Vectorized float4 Fused Snake Activation on [T, C] (C % 4 == 0: 64, 128, 256)
__global__ __launch_bounds__(256, 4)
void hift_snake_tc_f4_kernel(
        const float4* __restrict__ x,         // [T, C/4]
        const float4* __restrict__ alpha,     // [C/4]
        const float4* __restrict__ inv_alpha, // [C/4]
        float4* __restrict__ y,               // [T, C/4]
        int C4, int T) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T * C4;
    if (idx >= tot) return;
    int c4 = (int)(idx % C4);
    float4 xv = x[idx];
    float4 a  = alpha[c4];
    float4 ia = inv_alpha[c4];
    float s0 = sinf(xv.x * a.x), s1 = sinf(xv.y * a.y);
    float s2 = sinf(xv.z * a.z), s3 = sinf(xv.w * a.w);
    y[idx] = make_float4(
        __fmaf_rn(s0 * s0, ia.x, xv.x),
        __fmaf_rn(s1 * s1, ia.y, xv.y),
        __fmaf_rn(s2 * s2, ia.z, xv.z),
        __fmaf_rn(s3 * s3, ia.w, xv.w));
}

// 4b. Vectorized float4 Fused Bias + Snake in-place on [T, C] (eliminates 36 full-tensor passes!)
__global__ __launch_bounds__(256, 4)
void hift_bias_snake_tc_f4_kernel(
        float4* __restrict__ y,               // [T, C/4] (in/out)
        const float4* __restrict__ bias,      // [C/4]
        const float4* __restrict__ alpha,     // [C/4]
        const float4* __restrict__ inv_alpha, // [C/4]
        int C4, int T) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T * C4;
    if (idx >= tot) return;
    int c4 = (int)(idx % C4);
    float4 b  = bias[c4];
    float4 xv = y[idx];
    xv.x += b.x; xv.y += b.y; xv.z += b.z; xv.w += b.w;
    float4 a  = alpha[c4];
    float4 ia = inv_alpha[c4];
    float s0 = sinf(xv.x * a.x), s1 = sinf(xv.y * a.y);
    float s2 = sinf(xv.z * a.z), s3 = sinf(xv.w * a.w);
    y[idx] = make_float4(
        __fmaf_rn(s0 * s0, ia.x, xv.x),
        __fmaf_rn(s1 * s1, ia.y, xv.y),
        __fmaf_rn(s2 * s2, ia.z, xv.z),
        __fmaf_rn(s3 * s3, ia.w, xv.w));
}

// 5. Coalesced Elementwise LeakyReLU, Nearest Upsample, Reflect Pad Left-1, Add, Average-3
__global__ __launch_bounds__(256, 4)
void hift_leaky_relu_f4_kernel(float4* __restrict__ x, float slope, size_t n4) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n4) return;
    float4 v = x[i];
    v.x = leaky_relu_f(v.x, slope);
    v.y = leaky_relu_f(v.y, slope);
    v.z = leaky_relu_f(v.z, slope);
    v.w = leaky_relu_f(v.w, slope);
    x[i] = v;
}

__global__ __launch_bounds__(256, 4)
void hift_upsample_nearest_tc_f4_kernel(
        const float4* __restrict__ src, // [T_in, C/4]
        float4* __restrict__ dst,       // [T_in * rate, C/4]
        int C4, int T_in, int rate) {
    int T_out = T_in * rate;
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T_out * C4;
    if (idx >= tot) return;
    int t  = (int)(idx / C4);
    int c4 = (int)(idx % C4);
    dst[idx] = src[(size_t)(t / rate) * C4 + c4];
}

__global__ __launch_bounds__(256, 4)
void hift_pad_reflect_left1_tc_f4_kernel(
        const float4* __restrict__ src, // [T_in, C/4]
        float4* __restrict__ dst,       // [T_in + 1, C/4]
        int C4, int T_in) {
    int T_out = T_in + 1;
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T_out * C4;
    if (idx >= tot) return;
    int t  = (int)(idx / C4);
    int c4 = (int)(idx % C4);
    int ts = (t == 0) ? (T_in > 1 ? 1 : 0) : (t - 1);
    dst[idx] = src[(size_t)ts * C4 + c4];
}

__global__ __launch_bounds__(256, 4)
void hift_add_inplace_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, size_t n4) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n4) return;
    float4 a = dst[i], b = src[i];
    dst[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__global__ __launch_bounds__(256, 4)
void hift_add_scale_inplace_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, float scale, size_t n4) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n4) return;
    float4 a = dst[i], b = src[i];
    dst[i] = make_float4((a.x + b.x) * scale, (a.y + b.y) * scale, (a.z + b.z) * scale, (a.w + b.w) * scale);
}

// 6. SineGen2 + SourceModuleHnNSF (exact match to official PyTorch CausalHiFTGenerator!)
__global__ __launch_bounds__(32, 4)
void hift_sinegen_phase_kernel(
        const float* __restrict__ f0,       // [T_f0]
        const float* __restrict__ rand_ini, // [9]
        float* __restrict__ phase_out,      // [9, T_f0] (radians in [0, 2*pi))
        int T_f0, int sr, int scale_factor) {
    int k = blockIdx.x; // 0..8 (harmonic = k + 1)
    if (threadIdx.x != 0) return;
    float mult = (float)(k + 1) / (float)sr;
    float sf_f = (float)scale_factor;
    int T_wav = T_f0 * scale_factor;
    float r_ini = rand_ini[k];

    float cum = 0.0f;
    for (int i = 0; i < T_f0; ++i) {
        float x = ((float)i + 0.5f) * sf_f - 0.5f;
        int x0 = max(0, min((int)floorf(x), T_wav - 1));
        int x1 = max(0, min((int)floorf(x) + 1, T_wav - 1));
        float dx = fmaxf(0.0f, fminf(x - (float)x0, 1.0f));
        auto rad_at = [&](int t) -> float {
            float r = f0[t / scale_factor] * mult;
            r -= floorf(r);
            if (t == 0) r += r_ini;
            return r;
        };
        float rd = rad_at(x0) * (1.0f - dx) + rad_at(x1) * dx;
        cum += rd;
        float frac1 = cum - floorf(cum);
        float ph = frac1 * sf_f;
        ph = (ph - floorf(ph)) * (2.0f * CV3_PI);
        phase_out[(size_t)k * T_f0 + i] = ph;
    }
}

__global__ __launch_bounds__(256, 4)
void hift_source_excitation_kernel(
        const float* __restrict__ f0,       // [T_f0]
        const float* __restrict__ phase,    // [9, T_f0]
        const float* __restrict__ noise,    // [T_wav, 9]
        const float* __restrict__ l_w,      // [9]
        const float* __restrict__ l_b,      // [1]
        float* __restrict__ s_out,          // [T_wav]
        int T_f0, int scale_factor, float nsf_alpha, float nsf_sigma, float voiced_th) {
    int t = blockIdx.x * 256 + threadIdx.x;
    int T_wav = T_f0 * scale_factor;
    if (t >= T_wav) return;

    int fi = t / scale_factor;
    float f0_v = f0[fi];
    float x = f0_v - voiced_th;
    float uv = (x > 0.0f) ? (x / (fabsf(x) + 1e-7f)) : 0.0f;
    float noise_amp = uv * (nsf_sigma - nsf_alpha / 3.0f) + (nsf_alpha / 3.0f);

    float acc = l_b[0];
    const float* nr = noise + (size_t)t * 9;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        float sw = sinf(phase[(size_t)k * T_f0 + fi]) * nsf_alpha * uv + nr[k] * noise_amp;
        acc = __fmaf_rn(sw, l_w[k], acc);
    }
    s_out[t] = tanhf(acc);
}

// 7. 100% GPU F32 STFT (n_fft=16, hop=4, center=true reflect pad=8, periodic Hann)
//    Channel-last output: s_stft [n_frames, 18] (0..8 real, 9..17 imag contiguous!)
__global__ __launch_bounds__(256, 4)
void hift_stft16_tc_kernel(
        const float* __restrict__ s,
        float* __restrict__ s_stft, // [n_frames, 18]
        int T_wav, int n_frames) {
    int f = blockIdx.x * 256 + threadIdx.x;
    if (f >= n_frames) return;

    float wf[16];
    int base = f * 4 - 8;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        int idx = base + k;
        if (T_wav <= 1) {
            idx = 0;
        } else {
            while (idx < 0 || idx >= T_wav) {
                if (idx < 0) idx = -idx;
                if (idx >= T_wav) idx = 2 * (T_wav - 1) - idx;
            }
        }
        float win = 0.5f * (1.0f - cosf((2.0f * CV3_PI / 16.0f) * (float)k));
        wf[k] = s[idx] * win;
    }

    float* dst = s_stft + (size_t)f * 18;
#pragma unroll
    for (int b = 0; b <= 8; ++b) {
        float re = 0.0f, im = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float ang = (2.0f * CV3_PI / 16.0f) * (float)(b * k);
            re = __fmaf_rn(wf[k],  cosf(ang), re);
            im = __fmaf_rn(wf[k], -sinf(ang), im);
        }
        dst[b]     = re;
        dst[b + 9] = im;
    }
}

// 8. 100% GPU F32 Post-Conv Mag/Phase + iDFT16 -> windowed frames [T_post, 16]
//    Channel-last input: post_x [T_post, 18] (single L1 cache line per frame!)
__global__ __launch_bounds__(256, 4)
void hift_post_idft16_tc_kernel(
        const float* __restrict__ post_x, // [T_post, 18]
        float* __restrict__ frames,       // [T_post, 16]
        int T_post) {
    int f = blockIdx.x * 256 + threadIdx.x;
    if (f >= T_post) return;

    const float* px = post_x + (size_t)f * 18;
    float re[9], im[9];
#pragma unroll
    for (int b = 0; b <= 8; ++b) {
        float mag = fminf(fmaxf(expf(px[b]), 0.0f), 100.0f);
        float ph  = sinf(px[b + 9]);
        re[b] = mag * cosf(ph);
        im[b] = mag * sinf(ph);
    }

    float* fr = frames + (size_t)f * 16;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        float val = (re[0] + ((k & 1) ? -re[8] : re[8])) * (1.0f / 16.0f);
#pragma unroll
        for (int b = 1; b < 8; ++b) {
            float ang = (2.0f * CV3_PI / 16.0f) * (float)(b * k);
            val = __fmaf_rn(re[b],  (2.0f / 16.0f) * cosf(ang), val);
            val = __fmaf_rn(im[b], -(2.0f / 16.0f) * sinf(ang), val);
        }
        float win = 0.5f * (1.0f - cosf((2.0f * CV3_PI / 16.0f) * (float)k));
        fr[k] = val * win;
    }
}

// 9. Zero-Atomic Deterministic GPU Overlap-Add + Safe-Divide(1e-8) + Clamp(-audio_limit, +audio_limit)
__global__ __launch_bounds__(256, 4)
void hift_istft_ola_kernel(
        const float* __restrict__ frames, // [T_post, 16]
        float* __restrict__ pcm_out,      // [out_len]
        int T_post, int out_len, float audio_limit) {
    int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= out_len) return;

    int f0 = (n < 7) ? 0 : ((n - 7 + 3) / 4);
    int f1 = min(T_post - 1, (n + 8) / 4);

    float num = 0.0f, den = 0.0f;
    for (int f = f0; f <= f1; ++f) {
        int k = n - (f * 4 - 8);
        if (k >= 0 && k < 16) {
            float win = 0.5f * (1.0f - cosf((2.0f * CV3_PI / 16.0f) * (float)k));
            num += frames[(size_t)f * 16 + k];
            den += win * win;
        }
    }
    float v = (den > 1e-8f) ? (num / den) : 0.0f;
    pcm_out[n] = fminf(fmaxf(v, -audio_limit), audio_limit);
}

// ============================================================================
// HiFT Vocoder Engine Context (100% Native FP32, Channel-Last [T, C]!)
// ============================================================================
struct HiftConvPtrs {
    const float* w = nullptr; // [C_out, K, C_in] (row-major)
    const float* b = nullptr; // [C_out]
    int C_out = 0, C_in = 0, K = 0;
};

struct HiftSnakePtrs {
    const float* alpha = nullptr;
    const float* inv_alpha = nullptr;
};

struct HiftResBlockPtrs {
    HiftSnakePtrs a1[3], a2[3];
    HiftConvPtrs  c1[3], c2[3];
    int dil[3] = {1, 3, 5};
};

struct HiftEngine {
    const Rcv3Model* model = nullptr;
    rocblas_handle rb = nullptr;
    hipStream_t stream = nullptr;
    int max_mel = 1024;

    HiftConvPtrs f0_cond[5];
    HiftConvPtrs f0_cls;
    HiftConvPtrs src_lin;
    HiftConvPtrs conv_pre;
    HiftConvPtrs conv_post;
    HiftConvPtrs ups[3];
    HiftConvPtrs src_downs[3];
    HiftResBlockPtrs src_rbs[3];
    HiftResBlockPtrs rbs[9];

    // Fixed 32 MB im2col scratch (NO d_gemm_y needed in [T, C] layout!)
    static constexpr size_t IM2COL_BYTES = 32ULL * 1024 * 1024;

    float* d_mel_in   = nullptr; // [max_mel, 80]
    float* d_mel_tc   = nullptr; // [max_mel, 80]
    float* d_f0       = nullptr; // [max_mel]
    float* d_rand_ini = nullptr; // [9]
    float* d_phase    = nullptr; // [9, max_mel]
    float* d_noise    = nullptr; // alias of d_feat_b
    float* d_excit    = nullptr; // alias of d_feat_a
    float* d_stft     = nullptr; // [max_mel * 120 + 16, 18]
    float* d_feat_a   = nullptr;
    float* d_feat_b   = nullptr;
    float* d_feat_c   = nullptr;
    float* d_feat_d   = nullptr;
    float* d_im2col   = nullptr;
    size_t feat_cap_elems = 0;

    void* owned_scratch = nullptr;

    static size_t feat_elems_for_mel(int max_m) {
        size_t s1_up_in = (size_t)256 * ((size_t)max_m * 40 + 8);
        size_t s2_feat  = (size_t)64  * ((size_t)max_m * 120 + 8);
        size_t s2_up_in = (size_t)128 * ((size_t)max_m * 120 + 8);
        return std::max({s1_up_in, s2_feat, s2_up_in});
    }

    static size_t required_scratch_bytes(int max_m = 1024) {
        auto a256 = [](size_t n) { return (n + 255ull) & ~255ull; };
        size_t fe = feat_elems_for_mel(max_m);
        size_t s = 0;
        s += a256((size_t)max_m * 80 * 4) * 2;           // d_mel_in, d_mel_tc
        s += a256((size_t)max_m * 4);                    // d_f0
        s += a256(64);                                   // d_rand_ini
        s += a256((size_t)9 * max_m * 4);                // d_phase
        s += a256((size_t)(max_m * 120 + 16) * 18 * 4);  // d_stft
        s += a256(fe * 4) * 4;                           // d_feat_a, b, c, d
        s += a256(IM2COL_BYTES);                         // 32 MB
        return s;
    }

    void bind_scratch(void* slab, int max_m = 1024) {
        max_mel = max_m;
        feat_cap_elems = feat_elems_for_mel(max_m);
        auto a256 = [](size_t n) { return (n + 255ull) & ~255ull; };
        uint8_t* p = static_cast<uint8_t*>(slab);
        auto take = [&](size_t bytes) -> void* { void* r = p; p += a256(bytes); return r; };

        d_mel_in   = (float*)take((size_t)max_m * 80 * 4);
        d_mel_tc   = (float*)take((size_t)max_m * 80 * 4);
        d_f0       = (float*)take((size_t)max_m * 4);
        d_rand_ini = (float*)take(64);
        d_phase    = (float*)take((size_t)9 * max_m * 4);
        d_stft     = (float*)take((size_t)(max_m * 120 + 16) * 18 * 4);
        d_feat_a   = (float*)take(feat_cap_elems * 4);
        d_feat_b   = (float*)take(feat_cap_elems * 4);
        d_feat_c   = (float*)take(feat_cap_elems * 4);
        d_feat_d   = (float*)take(feat_cap_elems * 4);
        d_im2col   = (float*)take(IM2COL_BYTES);
        d_noise    = d_feat_b;
        d_excit    = d_feat_a;
    }

    void init(const Rcv3Model& m, rocblas_handle rb_h, hipStream_t st, void* external_scratch = nullptr, int max_m = 1024) {
        model = &m;
        rb = rb_h;
        stream = st;

        auto load_conv = [&](const std::string& p) -> HiftConvPtrs {
            const auto& tw = m.get(p + ".weight");
            HiftConvPtrs c;
            c.w = reinterpret_cast<const float*>(tw.dev_ptr);
            c.b = m.dev<float>(p + ".bias");
            if (tw.ndims == 3) {
                // Packed as [C_out, K, C_in]!
                c.C_out = (int)tw.ne[0]; c.K = (int)tw.ne[1]; c.C_in = (int)tw.ne[2];
            } else {
                c.C_out = (int)tw.ne[0]; c.C_in = (int)tw.ne[1]; c.K = 1;
            }
            return c;
        };
        auto load_snake = [&](const std::string& p) -> HiftSnakePtrs {
            return { m.dev<float>(p + ".alpha"), m.dev<float>(p + ".inv_alpha") };
        };

        int f0_idx[5] = {0, 2, 4, 6, 8};
        for (int i = 0; i < 5; ++i) f0_cond[i] = load_conv("hift.f0.condnet." + std::to_string(f0_idx[i]));
        f0_cls    = load_conv("hift.f0.classifier");
        src_lin   = load_conv("hift.m_source.l_linear");
        conv_pre  = load_conv("hift.conv_pre");
        conv_post = load_conv("hift.conv_post");

        for (int i = 0; i < 3; ++i) {
            ups[i]       = load_conv("hift.ups." + std::to_string(i));
            src_downs[i] = load_conv("hift.source_downs." + std::to_string(i));
            for (int k = 0; k < 3; ++k) {
                std::string p = "hift.source_resblocks." + std::to_string(i);
                src_rbs[i].a1[k] = load_snake(p + ".a1." + std::to_string(k));
                src_rbs[i].c1[k] = load_conv(p + ".c1." + std::to_string(k));
                src_rbs[i].a2[k] = load_snake(p + ".a2." + std::to_string(k));
                src_rbs[i].c2[k] = load_conv(p + ".c2." + std::to_string(k));
                src_rbs[i].dil[k] = m.cfg.res_dilations[k];
            }
        }
        for (int i = 0; i < 9; ++i) {
            for (int k = 0; k < 3; ++k) {
                std::string p = "hift.resblocks." + std::to_string(i);
                rbs[i].a1[k] = load_snake(p + ".a1." + std::to_string(k));
                rbs[i].c1[k] = load_conv(p + ".c1." + std::to_string(k));
                rbs[i].a2[k] = load_snake(p + ".a2." + std::to_string(k));
                rbs[i].c2[k] = load_conv(p + ".c2." + std::to_string(k));
                rbs[i].dil[k] = m.cfg.res_dilations[k];
            }
        }

        if (external_scratch) {
            bind_scratch(external_scratch, max_m);
        } else {
            HIP_CHECK(hipMalloc(&owned_scratch, required_scratch_bytes(max_m)));
            bind_scratch(owned_scratch, max_m);
        }
    }

    // Direct-to-output channel-last [T, C] F32 Conv1d (100% FP32 SGEMM!)
    // ACT_MODE: 0=bias only, 1=bias+ELU, 2=residual(beta=1.0f)+bias, 3=bias+abs, -1=SGEMM only (caller fuses bias+snake!)
    template <int ACT_MODE>
    int run_conv1d_tc(
            const HiftConvPtrs& c, const float* d_in, float* d_out,
            int T_in, int stride, int dil, int left_pad, int right_pad) {
        int T_out = (T_in + left_pad + right_pad - dil * (c.K - 1) - 1) / stride + 1;
        int col_k = c.K * c.C_in;
        ROCBLAS_CHECK(rocblas_set_stream(rb, stream));
        float alpha = 1.0f;
        float beta  = (ACT_MODE == 2) ? 1.0f : 0.0f;

        // Zero-copy fast path for K=1, stride=1, pad=0!
        if (c.K == 1 && stride == 1 && left_pad == 0 && right_pad == 0) {
            ROCBLAS_CHECK(rocblas_sgemm(
                rb, rocblas_operation_transpose, rocblas_operation_none,
                c.C_out, T_out, col_k,
                &alpha,
                c.w, col_k,
                d_in, col_k,
                &beta,
                d_out, c.C_out));
        } else {
            int strip = std::min(T_out, std::max(1, (int)(IM2COL_BYTES / ((size_t)col_k * sizeof(float)))));
            for (int t0 = 0; t0 < T_out; t0 += strip) {
                int ts = std::min(strip, T_out - t0);
                if ((c.C_in & 3) == 0) {
                    int C_in4 = c.C_in >> 2;
                    size_t n4 = (size_t)ts * c.K * C_in4;
                    hift_im2col_tc_f4_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
                        reinterpret_cast<const float4*>(d_in),
                        reinterpret_cast<float4*>(d_im2col),
                        C_in4, T_in, c.K, stride, dil, left_pad, t0, ts);
                } else {
                    size_t n1 = (size_t)ts * col_k;
                    hift_im2col_tc_f1_kernel<<<(n1 + 255) / 256, 256, 0, stream>>>(
                        d_in, d_im2col, c.C_in, T_in, c.K, stride, dil, left_pad, t0, ts);
                }
                ROCBLAS_CHECK(rocblas_sgemm(
                    rb, rocblas_operation_transpose, rocblas_operation_none,
                    c.C_out, ts, col_k,
                    &alpha,
                    c.w, col_k,
                    d_im2col, col_k,
                    &beta,
                    d_out + (size_t)t0 * c.C_out, c.C_out));
            }
        }

        if constexpr (ACT_MODE >= 0) {
            size_t tot = (size_t)T_out * c.C_out;
            constexpr int M_KERNEL = (ACT_MODE == 2) ? 0 : ACT_MODE;
            hift_bias_act_tc_kernel<M_KERNEL><<<(tot + 255) / 256, 256, 0, stream>>>(
                d_out, c.b, c.C_out, T_out);
        }
        return T_out;
    }

    static int causal_pad_len(int K, int d) {
        return ((K * d - d) / 2) * 2 + ((K + 1) % 2);
    }

    // Channel-last ResBlock: fuses conv1_bias + snake2 AND uses beta=1.0f residual SGEMM for conv2!
    // Uses ONLY ONE temp buffer `d_tmp` (>= C*T floats) — `d_in` may alias `d_out`!
    void run_resblock_tc(const HiftResBlockPtrs& rb_p, const float* d_in, float* d_out, float* d_tmp, float* d_tmp2, int C, int T) {
        int C4 = C >> 2;
        size_t n4 = (size_t)T * C4;
        if (d_in != d_out)
            HIP_CHECK(hipMemcpyAsync(d_out, d_in, (size_t)T * C * sizeof(float), hipMemcpyDeviceToDevice, stream));
        for (int k = 0; k < 3; ++k) {
            hift_snake_tc_f4_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const float4*>(d_out),
                reinterpret_cast<const float4*>(rb_p.a1[k].alpha),
                reinterpret_cast<const float4*>(rb_p.a1[k].inv_alpha),
                reinterpret_cast<float4*>(d_tmp), C4, T);
            int pad1 = causal_pad_len(rb_p.c1[k].K, rb_p.dil[k]);
            // SGEMM only -> fused bias + snake2 in-place on d_tmp2!
            run_conv1d_tc<-1>(rb_p.c1[k], d_tmp, d_tmp2, T, 1, rb_p.dil[k], pad1, 0);
            hift_bias_snake_tc_f4_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<float4*>(d_tmp2),
                reinterpret_cast<const float4*>(rb_p.c1[k].b),
                reinterpret_cast<const float4*>(rb_p.a2[k].alpha),
                reinterpret_cast<const float4*>(rb_p.a2[k].inv_alpha),
                C4, T);
            int pad2 = causal_pad_len(rb_p.c2[k].K, 1);
            // beta=1.0f residual SGEMM directly into d_out + bias!
            run_conv1d_tc<2>(rb_p.c2[k], d_tmp2, d_out, T, 1, 1, pad2, 0);
        }
    }

    struct DebugOutputs {
        std::vector<float> f0;
        std::vector<float> excitation;
    };

    // Overlap-discard chunked HiFT for long / slow-speed utterances (T_mel > max_mel) and O(K) streaming skip_mel:
    // Keeps GPU scratch strictly bounded at baseline (~281 MB, 0 extra VRAM, 0 WDDM Shared-RAM spill!)
    // while preserving bit-exact global F0, exact global cumulative SineGen2 phase, and seamless PCM!
    std::vector<float> synthesize_pcm_chunked(
            const float* mel_t80, int T_in, int T_mel,
            const float* rand_ini_9, const float* hift_noise,
            bool finalize, std::atomic<bool>* cancel,
            int skip_mel = 0, size_t* out_start_sample = nullptr) {
        if (out_start_sample) *out_start_sample = 0;
        const auto& c = model->cfg;
        const int c0_pad = causal_pad_len(f0_cond[0].K, 1); // 3
        const int cp_pad = causal_pad_len(conv_pre.K, 1);   // 4
        if (!finalize && T_mel <= c0_pad + cp_pad) return {};

        const int T_f0 = finalize ? T_mel : (T_mel - c0_pad);
        if (T_f0 <= 0) return {};
        const int T_x_pre_total = finalize ? T_f0 : (T_f0 - cp_pad);
        if (T_x_pre_total <= 0) return {};
        const int N_valid_mel = finalize ? T_x_pre_total : std::max(0, T_x_pre_total - 1);
        if (N_valid_mel <= 0) return {};
        const int v0_start = std::max(0, std::min(skip_mel, N_valid_mel));
        if (out_start_sample) *out_start_sample = static_cast<size_t>(v0_start) * c.scale_factor;
        if (v0_start >= N_valid_mel) return {};

        constexpr int F0_PAD_L = 16;
        constexpr int F0_PAD_R = 8;
        constexpr int DEC_PAD_L = 48;
        constexpr int DEC_PAD_R = 16;
        if (max_mel < DEC_PAD_L + DEC_PAD_R + 16)
            throw std::runtime_error("HiFT max_mel too small for overlap-discard chunking");

        // Declare ALL host DMA buffers BEFORE HiftStreamSyncGuard so LIFO unwinding ALWAYS syncs GPU before freeing host RAM!
        const int n_harm = c.nb_harmonics + 1;
        std::vector<float> mel_buf;
        std::vector<float> h_f0((size_t)T_f0, 0.0f);
        std::vector<float> pcm(static_cast<size_t>(N_valid_mel - v0_start) * c.scale_factor, 0.0f);
        std::vector<float> win_phase((size_t)n_harm * max_mel);
        struct HiftStreamSyncGuard {
            hipStream_t s;
            bool synced = false;
            ~HiftStreamSyncGuard() { if (!synced) (void)hipStreamSynchronize(s); }
        } stream_guard{stream, false};

        // 1. Exact bilinear speed resampling on host (matches hift_mel_speed_tc_kernel bit-for-bit)
        const float* mel_src = mel_t80;
        if (T_mel != T_in) {
            mel_buf.resize((size_t)T_mel * 80);
            const float sf = (float)T_mel / (float)T_in;
            for (int t = 0; t < T_mel; ++t) {
                float x = ((float)t + 0.5f) / sf - 0.5f;
                int x0 = std::max(0, std::min((int)std::floor(x), T_in - 1));
                int x1 = std::max(0, std::min((int)std::floor(x) + 1, T_in - 1));
                float dx = std::max(0.0f, std::min(x - (float)x0, 1.0f));
                const float* r0 = mel_t80 + (size_t)x0 * 80;
                const float* r1 = mel_t80 + (size_t)x1 * 80;
                float* dst = mel_buf.data() + (size_t)t * 80;
                for (int ch = 0; ch < 80; ++ch) dst[ch] = std::fma(r1[ch] - r0[ch], dx, r0[ch]);
            }
            mel_src = mel_buf.data();
        }

        // 2. Exact global F0 predictor in overlap-discard chunks (total F0 RF: 8 left, 3 right)
        {
            const int f0_step = max_mel - F0_PAD_L - F0_PAD_R;
            for (int v0 = 0; v0 < T_f0; v0 += f0_step) {
                if (cancel && cancel->load(std::memory_order_acquire)) {
                    (void)hipStreamSynchronize(stream);
                    stream_guard.synced = true;
                    return {};
                }
                const int v1 = std::min(T_f0, v0 + f0_step);
                const int f_start = std::max(0, v0 - F0_PAD_L);
                const int f_end = std::min(T_mel, v1 + F0_PAD_R);
                const int T_w = f_end - f_start;
                const int win_rpad = (f_end == T_mel && finalize) ? c0_pad : 0;

                HIP_CHECK(hipMemcpyAsync(d_mel_tc, mel_src + (size_t)f_start * 80,
                                         (size_t)T_w * 80 * sizeof(float), hipMemcpyHostToDevice, stream));
                int T_f0_w = run_conv1d_tc<1>(f0_cond[0], d_mel_tc, d_feat_a, T_w, 1, 1, 0, win_rpad);
                run_conv1d_tc<1>(f0_cond[1], d_feat_a, d_feat_b, T_f0_w, 1, 1, causal_pad_len(f0_cond[1].K, 1), 0);
                run_conv1d_tc<1>(f0_cond[2], d_feat_b, d_feat_a, T_f0_w, 1, 1, causal_pad_len(f0_cond[2].K, 1), 0);
                run_conv1d_tc<1>(f0_cond[3], d_feat_a, d_feat_b, T_f0_w, 1, 1, causal_pad_len(f0_cond[3].K, 1), 0);
                run_conv1d_tc<1>(f0_cond[4], d_feat_b, d_feat_a, T_f0_w, 1, 1, causal_pad_len(f0_cond[4].K, 1), 0);
                run_conv1d_tc<3>(f0_cls,     d_feat_a, d_f0,     T_f0_w, 1, 1, 0, 0);

                const int copy_off = v0 - f_start;
                const int copy_len = v1 - v0;
                HIP_CHECK(hipMemcpyAsync(h_f0.data() + v0, d_f0 + copy_off,
                                         (size_t)copy_len * sizeof(float), hipMemcpyDeviceToHost, stream));
            }
            HIP_CHECK(hipStreamSynchronize(stream));
        }

        // 3. Exact global cumulative SineGen2 phase on host (matches hift_sinegen_phase_kernel)
        std::vector<float> h_phase((size_t)n_harm * T_f0, 0.0f);
        {
            const float sf_f = (float)c.scale_factor;
            const int T_wav_total = T_f0 * c.scale_factor;
            for (int k = 0; k < n_harm; ++k) {
                const float mult = (float)(k + 1) / (float)c.sample_rate;
                const float r_ini = rand_ini_9[k];
                float cum = 0.0f;
                float* p_row = h_phase.data() + (size_t)k * T_f0;
                for (int i = 0; i < T_f0; ++i) {
                    float x = ((float)i + 0.5f) * sf_f - 0.5f;
                    int x0 = std::max(0, std::min((int)std::floor(x), T_wav_total - 1));
                    int x1 = std::max(0, std::min((int)std::floor(x) + 1, T_wav_total - 1));
                    float dx = std::max(0.0f, std::min(x - (float)x0, 1.0f));
                    auto rad_at = [&](int t) -> float {
                        float r = h_f0[t / c.scale_factor] * mult;
                        r -= std::floor(r);
                        if (t == 0) r += r_ini;
                        return r;
                    };
                    float rd = rad_at(x0) * (1.0f - dx) + rad_at(x1) * dx;
                    cum += rd;
                    float frac1 = cum - std::floor(cum);
                    float ph = frac1 * sf_f;
                    ph = (ph - std::floor(ph)) * (2.0f * CV3_PI);
                    p_row[i] = ph;
                }
            }
        }

        // 4. Overlap-discard HiFT decoder inside baseline scratch (left RF ~26 mel, right RF ~5 mel)
        const int dec_step = max_mel - DEC_PAD_L - DEC_PAD_R;

        const int sd_strides[3] = {15, 3, 1};
        for (int v0 = v0_start; v0 < N_valid_mel; v0 += dec_step) {
            if (cancel && cancel->load(std::memory_order_acquire)) {
                (void)hipStreamSynchronize(stream);
                stream_guard.synced = true;
                return {};
            }
            const int v1 = std::min(N_valid_mel, v0 + dec_step);
            const int f_start = std::max(0, v0 - DEC_PAD_L);
            const int f_end = std::min(T_f0, v1 + DEC_PAD_R);
            const int T_f0_w = f_end - f_start;
            const bool win_finalize = (f_end == T_f0 && finalize);
            const int T_wav_w = T_f0_w * c.scale_factor;
            const size_t n_noise_w = (size_t)T_wav_w * n_harm;
            if (T_f0_w > max_mel || n_noise_w > feat_cap_elems)
                throw std::runtime_error("HiFT chunk window exceeds scratch capacity");

            // Upload sliced mel, F0, global harmonic phase, and noise
            HIP_CHECK(hipMemcpyAsync(d_mel_tc, mel_src + (size_t)f_start * 80,
                                     (size_t)T_f0_w * 80 * sizeof(float), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_f0, h_f0.data() + f_start,
                                     (size_t)T_f0_w * sizeof(float), hipMemcpyHostToDevice, stream));
            for (int k = 0; k < n_harm; ++k) {
                std::memcpy(win_phase.data() + (size_t)k * T_f0_w,
                            h_phase.data() + (size_t)k * T_f0 + f_start,
                            (size_t)T_f0_w * sizeof(float));
            }
            HIP_CHECK(hipMemcpyAsync(d_phase, win_phase.data(),
                                     (size_t)n_harm * T_f0_w * sizeof(float), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_noise,
                                     hift_noise + (size_t)f_start * c.scale_factor * n_harm,
                                     n_noise_w * sizeof(float), hipMemcpyHostToDevice, stream));

            hift_source_excitation_kernel<<<(T_wav_w + 255) / 256, 256, 0, stream>>>(
                d_f0, d_phase, d_noise, src_lin.w, src_lin.b, d_excit,
                T_f0_w, c.scale_factor, c.nsf_alpha, c.nsf_sigma, (float)c.nsf_voiced_threshold);

            const int T_stft_full_w = T_wav_w / c.hop_len + 1;
            hift_stft16_tc_kernel<<<(T_stft_full_w + 255) / 256, 256, 0, stream>>>(d_excit, d_stft, T_wav_w, T_stft_full_w);
            const int T_stft_w = win_finalize ? T_stft_full_w : (T_stft_full_w - (c.scale_factor / c.hop_len) * cp_pad);
            if (T_stft_w <= 0) continue;

            int T_x = run_conv1d_tc<0>(conv_pre, d_mel_tc, d_feat_a, T_f0_w, 1, 1, 0, win_finalize ? cp_pad : 0);
            if (T_x <= 0) continue;
            int C_x = conv_pre.C_out;

            for (int i = 0; i < 3; ++i) {
                size_t n4_cur = ((size_t)T_x * C_x) >> 2;
                hift_leaky_relu_f4_kernel<<<(n4_cur + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<float4*>(d_feat_a), c.lrelu_slope, n4_cur);

                int rate = c.upsample_rates[i];
                int T_up = T_x * rate;
                size_t n4_up = ((size_t)T_up * C_x) >> 2;
                hift_upsample_nearest_tc_f4_kernel<<<(n4_up + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<const float4*>(d_feat_a), reinterpret_cast<float4*>(d_feat_b),
                    C_x >> 2, T_x, rate);
                T_x = run_conv1d_tc<0>(ups[i], d_feat_b, d_feat_a, T_up, 1, 1, ups[i].K - 1, 0);
                C_x = ups[i].C_out;

                if (i == 2) {
                    size_t n4_ref = ((size_t)(T_x + 1) * C_x) >> 2;
                    hift_pad_reflect_left1_tc_f4_kernel<<<(n4_ref + 255) / 256, 256, 0, stream>>>(
                        reinterpret_cast<const float4*>(d_feat_a), reinterpret_cast<float4*>(d_feat_b),
                        C_x >> 2, T_x);
                    T_x += 1;
                    HIP_CHECK(hipMemcpyAsync(d_feat_a, d_feat_b, n4_ref * 16, hipMemcpyDeviceToDevice, stream));
                }

                int sd_s = sd_strides[i];
                int sd_lpad = (i < 2) ? (sd_s - 1) : causal_pad_len(src_downs[i].K, 1);
                int T_si = run_conv1d_tc<0>(src_downs[i], d_stft, d_feat_b, T_stft_w, sd_s, 1, sd_lpad, 0);
                run_resblock_tc(src_rbs[i], d_feat_b, d_feat_b, d_feat_c, d_feat_d, C_x, T_si);
                size_t n_x = (size_t)T_x * C_x;
                size_t n4_x = n_x >> 2;
                hift_add_inplace_f4_kernel<<<(n4_x + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<float4*>(d_feat_a), reinterpret_cast<float4*>(d_feat_b), n4_x);

                run_resblock_tc(rbs[i * 3 + 0], d_feat_a, d_feat_b, d_feat_c, d_feat_d, C_x, T_x);
                run_resblock_tc(rbs[i * 3 + 1], d_feat_a, d_feat_c, d_feat_d, d_feat_d + n_x, C_x, T_x);
                hift_add_inplace_f4_kernel<<<(n4_x + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<float4*>(d_feat_b), reinterpret_cast<float4*>(d_feat_c), n4_x);
                run_resblock_tc(rbs[i * 3 + 2], d_feat_a, d_feat_a, d_feat_c, d_feat_d, C_x, T_x);
                hift_add_scale_inplace_f4_kernel<<<(n4_x + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<float4*>(d_feat_a), reinterpret_cast<const float4*>(d_feat_b), 1.0f / 3.0f, n4_x);
            }

            size_t n4_final = ((size_t)T_x * C_x) >> 2;
            hift_leaky_relu_f4_kernel<<<(n4_final + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<float4*>(d_feat_a), 0.01f, n4_final);
            int T_post = run_conv1d_tc<0>(conv_post, d_feat_a, d_feat_b, T_x, 1, 1, causal_pad_len(conv_post.K, 1), 0);

            hift_post_idft16_tc_kernel<<<(T_post + 255) / 256, 256, 0, stream>>>(d_feat_b, d_feat_c, T_post);
            int out_len_full_w = (T_post - 1) * c.hop_len;
            hift_istft_ola_kernel<<<(out_len_full_w + 255) / 256, 256, 0, stream>>>(
                d_feat_c, d_feat_a, T_post, out_len_full_w, c.audio_limit);
            HIP_CHECK_KERNEL();

            const size_t src_off = (size_t)(v0 - f_start) * c.scale_factor;
            const size_t copy_n  = (size_t)(v1 - v0) * c.scale_factor;
            HIP_CHECK(hipMemcpyAsync(pcm.data() + static_cast<size_t>(v0 - v0_start) * c.scale_factor,
                                     d_feat_a + src_off,
                                     copy_n * sizeof(float), hipMemcpyDeviceToHost, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
        }
        stream_guard.synced = true;
        return pcm;
    }

    // Full HiFT Synthesis: mel [T_in, 80] F32 -> PCM [T_pcm] F32!
    std::vector<float> synthesize_pcm(
            const float* mel_t80, int T_in, float speed,
            const float* rand_ini_9, const float* hift_noise,
            bool finalize = true, DebugOutputs* dbg = nullptr,
            const float* override_excit = nullptr,
            std::atomic<bool>* cancel = nullptr,
            int skip_mel = 0, size_t* out_start_sample = nullptr) {
        if (out_start_sample) *out_start_sample = 0;
        const auto& c = model->cfg;
        if (T_in <= 0 || !std::isfinite(speed) || speed <= 0.0f)
            throw std::runtime_error("HiFT invalid T_in or speed");
        int T_mel = (speed != 1.0f) ? static_cast<int>(T_in / speed) : T_in;
        if (T_mel <= 0)
            throw std::runtime_error("HiFT T_in/T_mel out of range: T_in=" + std::to_string(T_in) + " T_mel=" + std::to_string(T_mel));
        if ((T_in > max_mel || T_mel > max_mel || skip_mel > 0) && !dbg && !override_excit) {
            return synthesize_pcm_chunked(mel_t80, T_in, T_mel, rand_ini_9, hift_noise, finalize, cancel, skip_mel, out_start_sample);
        }
        if (T_in > max_mel || T_mel > max_mel)
            throw std::runtime_error("HiFT T_in/T_mel out of range: T_in=" + std::to_string(T_in) + " T_mel=" + std::to_string(T_mel));

        int c0_pad = causal_pad_len(f0_cond[0].K, 1); // 3
        int cp_pad = causal_pad_len(conv_pre.K, 1);   // 4
        if (!finalize && T_mel <= c0_pad + cp_pad) return {};

        // 1. Upload mel [T_in, 80] (zero-transpose! optional bilinear speed interp) -> d_mel_tc [T_mel, 80]
        if (T_mel == T_in) {
            HIP_CHECK(hipMemcpyAsync(d_mel_tc, mel_t80, (size_t)T_in * 80 * sizeof(float), hipMemcpyHostToDevice, stream));
        } else {
            HIP_CHECK(hipMemcpyAsync(d_mel_in, mel_t80, (size_t)T_in * 80 * sizeof(float), hipMemcpyHostToDevice, stream));
            size_t n_mel = (size_t)T_mel * 80;
            hift_mel_speed_tc_kernel<<<(n_mel + 255) / 256, 256, 0, stream>>>(d_mel_in, d_mel_tc, T_in, T_mel);
        }

        // 2. CausalConvRNNF0Predictor (condnet 0 right-causal, 2/4/6/8 left-causal + ELU + classifier + abs)
        int T_f0 = run_conv1d_tc<1>(f0_cond[0], d_mel_tc, d_feat_a, T_mel, 1, 1, 0, finalize ? c0_pad : 0);
        if (T_f0 <= 0) return {};
        run_conv1d_tc<1>(f0_cond[1], d_feat_a, d_feat_b, T_f0, 1, 1, causal_pad_len(f0_cond[1].K, 1), 0);
        run_conv1d_tc<1>(f0_cond[2], d_feat_b, d_feat_a, T_f0, 1, 1, causal_pad_len(f0_cond[2].K, 1), 0);
        run_conv1d_tc<1>(f0_cond[3], d_feat_a, d_feat_b, T_f0, 1, 1, causal_pad_len(f0_cond[3].K, 1), 0);
        run_conv1d_tc<1>(f0_cond[4], d_feat_b, d_feat_a, T_f0, 1, 1, causal_pad_len(f0_cond[4].K, 1), 0);
        run_conv1d_tc<3>(f0_cls,     d_feat_a, d_f0,     T_f0, 1, 1, 0, 0);

        if (dbg) {
            dbg->f0.resize(T_f0);
            HIP_CHECK(hipMemcpyAsync(dbg->f0.data(), d_f0, T_f0 * sizeof(float), hipMemcpyDeviceToHost, stream));
        }

        // 3. SineGen2 + SourceModuleHnNSF -> excitation [T_wav]
        int T_wav = T_f0 * c.scale_factor;
        if (override_excit) {
            HIP_CHECK(hipMemcpyAsync(d_excit, override_excit, (size_t)T_wav * sizeof(float), hipMemcpyHostToDevice, stream));
        } else {
            size_t n_noise = (size_t)T_wav * (c.nb_harmonics + 1);
            if (n_noise > feat_cap_elems)
                throw std::runtime_error("HiFT noise exceeds scratch capacity");
            HIP_CHECK(hipMemcpyAsync(d_rand_ini, rand_ini_9, (c.nb_harmonics + 1) * sizeof(float), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_noise, hift_noise, n_noise * sizeof(float), hipMemcpyHostToDevice, stream));

            hift_sinegen_phase_kernel<<<c.nb_harmonics + 1, 32, 0, stream>>>(d_f0, d_rand_ini, d_phase, T_f0, c.sample_rate, c.scale_factor);
            hift_source_excitation_kernel<<<(T_wav + 255) / 256, 256, 0, stream>>>(
                d_f0, d_phase, d_noise, src_lin.w, src_lin.b, d_excit,
                T_f0, c.scale_factor, c.nsf_alpha, c.nsf_sigma, (float)c.nsf_voiced_threshold);
        }

        if (dbg) {
            dbg->excitation.resize(T_wav);
            HIP_CHECK(hipMemcpyAsync(dbg->excitation.data(), d_excit, T_wav * sizeof(float), hipMemcpyDeviceToHost, stream));
        }

        // 4. GPU STFT16 of excitation -> d_stft [T_stft_full, 18] (zero-copy slice if !finalize!)
        int T_stft_full = T_wav / c.hop_len + 1;
        hift_stft16_tc_kernel<<<(T_stft_full + 255) / 256, 256, 0, stream>>>(d_excit, d_stft, T_wav, T_stft_full);
        int T_stft = finalize ? T_stft_full : (T_stft_full - (c.scale_factor / c.hop_len) * cp_pad);
        if (T_stft <= 0) return {};

        // 5. conv_pre (right-causal, zero-copy slice of d_mel_tc!) -> d_feat_a [T_x, 512]
        int T_pre_in = finalize ? T_mel : (T_mel - c0_pad);
        int T_x = run_conv1d_tc<0>(conv_pre, d_mel_tc, d_feat_a, T_pre_in, 1, 1, 0, finalize ? cp_pad : 0);
        if (T_x <= 0) return {};
        int C_x = conv_pre.C_out; // 512

        // 6. 3 Upsample + Source Fusion + 3-ResBlock Average Stages (all [T, C] float4 coalesced!)
        const int sd_strides[3] = {15, 3, 1};
        for (int i = 0; i < 3; ++i) {
            size_t n4_cur = ((size_t)T_x * C_x) >> 2;
            hift_leaky_relu_f4_kernel<<<(n4_cur + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<float4*>(d_feat_a), c.lrelu_slope, n4_cur);

            int rate = c.upsample_rates[i];
            int T_up = T_x * rate;
            size_t n4_up = ((size_t)T_up * C_x) >> 2;
            hift_upsample_nearest_tc_f4_kernel<<<(n4_up + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const float4*>(d_feat_a), reinterpret_cast<float4*>(d_feat_b),
                C_x >> 2, T_x, rate);
            T_x = run_conv1d_tc<0>(ups[i], d_feat_b, d_feat_a, T_up, 1, 1, ups[i].K - 1, 0);
            C_x = ups[i].C_out; // 256, 128, 64

            if (i == 2) {
                size_t n4_ref = ((size_t)(T_x + 1) * C_x) >> 2;
                hift_pad_reflect_left1_tc_f4_kernel<<<(n4_ref + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<const float4*>(d_feat_a), reinterpret_cast<float4*>(d_feat_b),
                    C_x >> 2, T_x);
                T_x += 1;
                HIP_CHECK(hipMemcpyAsync(d_feat_a, d_feat_b, n4_ref * 16, hipMemcpyDeviceToDevice, stream));
            }

            // Source downsample + source_resblock -> add into d_feat_a
            int sd_s = sd_strides[i];
            int sd_lpad = (i < 2) ? (sd_s - 1) : causal_pad_len(src_downs[i].K, 1);
            int T_si = run_conv1d_tc<0>(src_downs[i], d_stft, d_feat_b, T_stft, sd_s, 1, sd_lpad, 0);
            run_resblock_tc(src_rbs[i], d_feat_b, d_feat_b, d_feat_c, d_feat_d, C_x, T_si);
            size_t n_x = (size_t)T_x * C_x;
            size_t n4_x = n_x >> 2;
            hift_add_inplace_f4_kernel<<<(n4_x + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<float4*>(d_feat_a), reinterpret_cast<const float4*>(d_feat_b), n4_x);

            // 3 parallel ResBlocks averaged (d_feat_d holds 2*n_x safely at all stages!)
            run_resblock_tc(rbs[i * 3 + 0], d_feat_a, d_feat_b, d_feat_c, d_feat_d, C_x, T_x);
            run_resblock_tc(rbs[i * 3 + 1], d_feat_a, d_feat_c, d_feat_d, d_feat_d + n_x, C_x, T_x);
            hift_add_inplace_f4_kernel<<<(n4_x + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<float4*>(d_feat_b), reinterpret_cast<const float4*>(d_feat_c), n4_x);
            run_resblock_tc(rbs[i * 3 + 2], d_feat_a, d_feat_a, d_feat_c, d_feat_d, C_x, T_x);
            hift_add_scale_inplace_f4_kernel<<<(n4_x + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<float4*>(d_feat_a), reinterpret_cast<const float4*>(d_feat_b), 1.0f / 3.0f, n4_x);
        }

        // 7. Final LeakyReLU(0.01) + conv_post (left-causal, k=7, pad=6) -> d_feat_b [T_post, 18]
        size_t n4_final = ((size_t)T_x * C_x) >> 2;
        hift_leaky_relu_f4_kernel<<<(n4_final + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<float4*>(d_feat_a), 0.01f, n4_final);
        int T_post = run_conv1d_tc<0>(conv_post, d_feat_a, d_feat_b, T_x, 1, 1, causal_pad_len(conv_post.K, 1), 0);

        // 8. 100% GPU Mag/Phase + iDFT16 -> d_feat_c [T_post, 16] -> OLA -> d_feat_a [out_len]
        hift_post_idft16_tc_kernel<<<(T_post + 255) / 256, 256, 0, stream>>>(d_feat_b, d_feat_c, T_post);
        int out_len_full = (T_post - 1) * c.hop_len;
        int out_len = finalize ? out_len_full : std::max(0, out_len_full - c.scale_factor);
        if (out_len <= 0) {
            HIP_CHECK_KERNEL();
            return {};
        }
        hift_istft_ola_kernel<<<(out_len + 255) / 256, 256, 0, stream>>>(d_feat_c, d_feat_a, T_post, out_len, c.audio_limit);
        HIP_CHECK_KERNEL();

        std::vector<float> pcm(out_len);
        HIP_CHECK(hipMemcpyAsync(pcm.data(), d_feat_a, out_len * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        return pcm;
    }

    void destroy() {
        if (owned_scratch) { (void)hipFree(owned_scratch); owned_scratch = nullptr; }
    }
    ~HiftEngine() { destroy(); }
};
