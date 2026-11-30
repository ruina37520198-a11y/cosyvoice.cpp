#pragma once

#include "rdna_cv3_isa.cuh"
#include "rdna_cv3_format.hpp"
#include "rdna_cv3_gemm.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// Native RDNA 4 + RDNA 3 HIP 24kHz -> 48kHz Neural Bandwidth Extension Engine
// Exact port of AP-BWE (24kto48k, MIT License):
//   - 2x symmetric 32-tap Kaiser-sinc GPU upsampler (24k -> 48k)
//   - 100% GPU in-LDS 1024-pt Radix-2 FFT/iFFT (ZERO rocFFT/external DLL deps!)
//   - Dual-branch 8-layer ConvNeXt1D (F16 lossless or Wave32-SoA Q8I-G64 pwconv)
//   - Overlap-discard chunking (32-frame context > 27-frame receptive field)
//     -> mathematically IDENTICAL to full-sequence inference at 0 extra scratch VRAM!
//   - Default lossless_low mode: 0-10.5 kHz 100% lossless original 24k spectrum,
//     10.5-24 kHz AP-BWE reconstructed air + silence floor gate (-100 dB pauses)!
// ============================================================================

struct RbweModel {
    uint32_t quant_mode = 0; // 0=F16, 1=Q8I_G64
    int n_fft = 1024, hop_size = 80, win_size = 320, channels = 512, layers = 8;
    int lr_sr = 24000, hr_sr = 48000;

    std::unordered_map<std::string, Rcv3Tensor> tensors;
    void* d_weight_slab = nullptr;
    size_t vram_weight_bytes = 0;

    void load(const std::string& path) {
        free_gpu();
        std::ifstream f = cv3_open_ifstream(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Cannot open .rbwe model");
        std::streamoff fsz_off = f.tellg();
        if (fsz_off < 40) throw std::runtime_error("Truncated .rbwe header");
        const uint64_t file_size = static_cast<uint64_t>(fsz_off);
        f.seekg(0, std::ios::beg);

        char magic[8] = {};
        uint32_t ver = 0, qm = 0, n_t = 0, pre_pad = 0;
        uint64_t meta_len = 0, tok_len = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&ver), 4);
        f.read(reinterpret_cast<char*>(&qm), 4);
        f.read(reinterpret_cast<char*>(&n_t), 4);
        f.read(reinterpret_cast<char*>(&pre_pad), 4);
        f.read(reinterpret_cast<char*>(&meta_len), 8);
        f.read(reinterpret_cast<char*>(&tok_len), 8);
        if (!f) throw std::runtime_error("Truncated .rbwe header");
        if (std::memcmp(magic, "RCV3RDNA", 8) != 0)
            throw std::runtime_error("Invalid .rbwe magic");
        if (ver != 1u)
            throw std::runtime_error("Unsupported .rbwe version: " + std::to_string(ver));
        if (qm > 1u)
            throw std::runtime_error("Unsupported .rbwe quant_mode: " + std::to_string(qm));
        if (n_t == 0 || n_t > 2048u)
            throw std::runtime_error("Invalid .rbwe tensor count: " + std::to_string(n_t));
        if (pre_pad > 4096u || tok_len != 0)
            throw std::runtime_error("Invalid .rbwe header padding/tok_len");
        if (meta_len == 0 || meta_len > 1048576ull || 40ull + meta_len > file_size)
            throw std::runtime_error("Invalid or truncated .rbwe metadata");
        quant_mode = qm;

        std::string meta_str(static_cast<size_t>(meta_len), '\0');
        f.read(meta_str.data(), static_cast<std::streamsize>(meta_len));
        if (!f) throw std::runtime_error("Truncated .rbwe metadata");

        std::string fmt = rcv3_json::get_str(meta_str, "format");
        if (fmt != "ap_bwe_24kto48k")
            throw std::runtime_error("Unsupported .rbwe format: " + fmt);
        n_fft    = rcv3_json::get_int(meta_str, "n_fft",    1024);
        hop_size = rcv3_json::get_int(meta_str, "hop_size", 80);
        win_size = rcv3_json::get_int(meta_str, "win_size", 320);
        channels = rcv3_json::get_int(meta_str, "channels", 512);
        layers   = rcv3_json::get_int(meta_str, "layers",   8);
        lr_sr    = rcv3_json::get_int(meta_str, "lr_sr",    24000);
        hr_sr    = rcv3_json::get_int(meta_str, "hr_sr",    48000);
        if (n_fft != 1024 || hop_size != 80 || win_size != 320 || channels != 512 || layers != 8 || lr_sr != 24000 || hr_sr != 48000) {
            throw std::runtime_error("Incompatible .rbwe architecture parameters");
        }

        struct Entry { std::string name; uint8_t dt, nd; uint32_t ne[4]; uint64_t off, nb; };
        std::vector<Entry> entries(n_t);
        std::unordered_set<std::string> seen_names;
        seen_names.reserve(n_t);
        uint64_t max_end = 0;
        for (uint32_t i = 0; i < n_t; ++i) {
            uint16_t nlen = 0;
            f.read(reinterpret_cast<char*>(&nlen), 2);
            f.read(reinterpret_cast<char*>(&entries[i].dt), 1);
            f.read(reinterpret_cast<char*>(&entries[i].nd), 1);
            f.read(reinterpret_cast<char*>(entries[i].ne), 16);
            f.read(reinterpret_cast<char*>(&entries[i].off), 8);
            f.read(reinterpret_cast<char*>(&entries[i].nb), 8);
            if (!f || nlen == 0 || nlen > 512u)
                throw std::runtime_error("Corrupt .rbwe directory entry");
            entries[i].name.resize(nlen);
            f.read(entries[i].name.data(), nlen);
            if (!f) throw std::runtime_error("Truncated .rbwe tensor name");
            if (!seen_names.insert(entries[i].name).second)
                throw std::runtime_error("Duplicate .rbwe tensor name: " + entries[i].name);

            const auto& e = entries[i];
            if (e.dt > RCV3_DTYPE_Q8I_G64)
                throw std::runtime_error("Unsupported .rbwe tensor dtype: " + e.name);
            if (e.nd < 1 || e.nd > 4)
                throw std::runtime_error("Invalid .rbwe tensor ndims: " + e.name);

            uint64_t expected_nb = 0;
            if (e.dt == RCV3_DTYPE_Q8I_G64) {
                if (e.nd != 2 || e.ne[0] == 0 || e.ne[1] == 0 || (e.ne[0] % 64u) != 0 || (e.ne[1] % 64u) != 0)
                    throw std::runtime_error("Invalid Q8I-G64 shape in .rbwe: " + e.name);
                expected_nb = (static_cast<uint64_t>(e.ne[0]) >> 5) * (static_cast<uint64_t>(e.ne[1]) >> 6) * 2176ull;
            } else {
                uint64_t nelem = 1;
                for (uint32_t d = 0; d < e.nd; ++d) {
                    if (e.ne[d] == 0 || nelem > (std::numeric_limits<uint64_t>::max() / e.ne[d]))
                        throw std::runtime_error("Invalid shape in .rbwe: " + e.name);
                    nelem *= e.ne[d];
                }
                uint64_t esz = (e.dt == RCV3_DTYPE_F32) ? 4ull : 2ull;
                if (nelem > (std::numeric_limits<uint64_t>::max() / esz))
                    throw std::runtime_error("Tensor byte size overflow in .rbwe: " + e.name);
                expected_nb = nelem * esz;
            }
            if (e.nb != expected_nb || e.nb == 0)
                throw std::runtime_error("Tensor nbytes mismatch in .rbwe: " + e.name);
            if (e.off > std::numeric_limits<uint64_t>::max() - e.nb)
                throw std::runtime_error("Tensor offset overflow in .rbwe: " + e.name);
            max_end = std::max(max_end, e.off + e.nb);
        }

        std::streamoff dir_end_off = f.tellg();
        if (dir_end_off < 0) throw std::runtime_error("Failed to read .rbwe directory end");
        const uint64_t payload_start = static_cast<uint64_t>(dir_end_off) + pre_pad;
        if (payload_start > file_size || max_end == 0 || max_end > file_size - payload_start)
            throw std::runtime_error("Truncated or out-of-bounds .rbwe payload");
        if (pre_pad) f.seekg(static_cast<std::streamoff>(pre_pad), std::ios::cur);

        std::vector<uint8_t> blob(static_cast<size_t>(max_end));
        f.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(max_end));
        if (!f) throw std::runtime_error("Truncated .rbwe payload");

        vram_weight_bytes = static_cast<size_t>((max_end + 255ull) & ~255ull);
        HIP_CHECK(hipMalloc(&d_weight_slab, vram_weight_bytes));
        HIP_CHECK(hipMemcpy(d_weight_slab, blob.data(), static_cast<size_t>(max_end), hipMemcpyHostToDevice));

        tensors.clear();
        for (const auto& e : entries) {
            Rcv3Tensor t{};
            t.name = e.name;
            t.dtype = e.dt;
            t.ndims = e.nd;
            for (int k = 0; k < 4; ++k) t.ne[k] = e.ne[k];
            t.nbytes = e.nb;
            t.dev_ptr = static_cast<uint8_t*>(d_weight_slab) + e.off;
            tensors.emplace(t.name, t);
        }
    }

    const Rcv3Tensor& get(const std::string& nm) const {
        auto it = tensors.find(nm);
        if (it == tensors.end()) throw std::runtime_error("Missing .rbwe tensor: " + nm);
        return it->second;
    }

    template <typename T>
    const T* dev(const std::string& nm) const {
        return reinterpret_cast<const T*>(get(nm).dev_ptr);
    }

    void free_gpu() {
        if (d_weight_slab) { (void)hipFree(d_weight_slab); d_weight_slab = nullptr; }
        tensors.clear();
    }
    ~RbweModel() { free_gpu(); }
};

// ============================================================================
// GPU Kernels for AP-BWE 24k -> 48k (All 0-spill on RDNA 4 & RDNA 3!)
// ============================================================================
__device__ __forceinline__ int bwe_reflect_idx(int p, int L) {
    if (L <= 1) return 0;
    while (p < 0 || p >= L) {
        if (p < 0) p = -p;
        if (p >= L) p = 2 * L - 2 - p;
    }
    return p;
}

// 1. Symmetric 32-tap Kaiser-Sinc 2x Upsampler (24k -> 48k)
__global__ __launch_bounds__(256, 4)
void bwe_upsample2x_kaiser_kernel(
        const float* __restrict__ x24,
        const float* __restrict__ h_odd32, // [32] symmetric taps for fractional +0.5
        float* __restrict__ y48,
        int N24) {
    int n = blockIdx.x * 256 + threadIdx.x;
    int N48 = N24 * 2;
    if (n >= N48) return;
    int i = n >> 1;
    if ((n & 1) == 0) {
        y48[n] = x24[i];
    } else {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            int idx = bwe_reflect_idx(i + k - 15, N24);
            acc = __fmaf_rn(h_odd32[k], x24[idx], acc);
        }
        y48[n] = acc;
    }
}

// 2. In-LDS 1024-pt Radix-2 FFT Helper (blockDim.x = 256, 4 elements / 2 butterflies per thread)
__device__ __forceinline__ void bwe_fft1024_lds(float* sr, float* si, bool inverse) {
    int tid = threadIdx.x; // 0..255
    const float sign = inverse ? 1.0f : -1.0f;
    for (int half = 1; half < 1024; half <<= 1) {
        int step = half << 1;
        float ang_step = sign * (CV3_PI / (float)half);
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int bf = tid + pass * 256; // 0..511
            int grp = bf / half;
            int j   = bf - grp * half;
            int i0  = grp * step + j;
            int i1  = i0 + half;
            float ang = (float)j * ang_step;
            float wr = cosf(ang), wi = sinf(ang);
            float r0 = sr[i0], x0 = si[i0];
            float r1 = sr[i1], x1 = si[i1];
            float tr = r1 * wr - x1 * wi;
            float ti = r1 * wi + x1 * wr;
            sr[i0] = r0 + tr; si[i0] = x0 + ti;
            sr[i1] = r0 - tr; si[i1] = x0 - ti;
        }
        __syncthreads();
    }
}

// 3. STFT (n_fft=1024, hop=80, win=320 centered at [352..671], reflect-pad=512)
//    Produces log_mag [T_c, 513], pha [T_c, 513], orig_re/im [T_c, 513], and frame_rms [T_c]!
__global__ __launch_bounds__(256, 2)
void bwe_stft1024_chunk_kernel(
        const float* __restrict__ wav48,
        float* __restrict__ mag_nb,    // [T_c, 513]
        float* __restrict__ pha_nb,    // [T_c, 513]
        float* __restrict__ orig_re,   // [T_c, 513]
        float* __restrict__ orig_im,   // [T_c, 513]
        float* __restrict__ frame_rms, // [T_c]
        int L48, int f_start, int T_c) {
    int ft = blockIdx.x;
    if (ft >= T_c) return;
    int f = f_start + ft;
    int tid = threadIdx.x;

    __shared__ float sr[1024];
    __shared__ float si[1024];
    __shared__ float sm_e[8];

    float local_e = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int m = tid + p * 256;
        float val = 0.0f;
        if (m >= 352 && m < 672) {
            int wm = m - 352;
            float w = 0.5f * (1.0f - cosf((2.0f * CV3_PI / 320.0f) * (float)wm));
            int raw_idx = f * 80 + m - 512;
            float s = wav48[bwe_reflect_idx(raw_idx, L48)];
            val = s * w;
            local_e += s * s;
        }
        uint32_t br = __brev((uint32_t)m) >> 22;
        sr[br] = val;
        si[br] = 0.0f;
    }

    // Frame RMS reduction for silence gating (separate sm_e array -> 0 WAR race!)
    int wid = tid >> 5, lane = tid & 31;
    local_e = warp_reduce_sum32(local_e);
    if (lane == 0) sm_e[wid] = local_e;
    __syncthreads();
    if (tid == 0) {
        float tot = sm_e[0]+sm_e[1]+sm_e[2]+sm_e[3]+sm_e[4]+sm_e[5]+sm_e[6]+sm_e[7];
        frame_rms[ft] = sqrtf(tot * (1.0f / 320.0f));
    }

    bwe_fft1024_lds(sr, si, false);

    size_t row_off = (size_t)ft * 513;
    for (int b = tid; b < 513; b += 256) {
        float re = sr[b], im = si[b];
        orig_re[row_off + b] = re;
        orig_im[row_off + b] = im;
        mag_nb[row_off + b]  = logf(hypotf(re, im) + 1e-4f);
        pha_nb[row_off + b]  = atan2f(im, re);
    }
}

// 4. conv_pre im2col strip [ts, 7, 513] from [T_c, 513] (pad=3, zero-padded!)
__global__ __launch_bounds__(256, 4)
void bwe_im2col_pre_kernel(
        const float* __restrict__ in_tc, // [T_c, 513]
        float* __restrict__ col,         // [ts, 7 * 513]
        int T_c, int t0, int ts) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)ts * (7 * 513);
    if (idx >= tot) return;
    int col_k = (int)(idx % (7 * 513));
    int dt    = (int)(idx / (7 * 513));
    int k     = col_k / 513;
    int c     = col_k - k * 513;
    int t_src = t0 + dt + k - 3;
    col[idx] = (t_src >= 0 && t_src < T_c) ? in_tc[(size_t)t_src * 513 + c] : 0.0f;
}

// 5. LayerNorm(512, eps=1e-6) with optional pre-add bias (ZERO WAR race: separate sm_m/sm_v/s_mean/s_inv!)
//    grid = T_c, block = 128 (4 warps x 32 lanes x float4 = 512 exact!)
template <bool ADD_BIAS>
__global__ __launch_bounds__(128, 4)
void bwe_layernorm512_kernel(
        const float* __restrict__ x,        // [T_c, 512]
        const float* __restrict__ pre_bias, // [512] or null
        const float* __restrict__ ln_w,     // [512]
        const float* __restrict__ ln_b,     // [512]
        float* __restrict__ out,            // [T_c, 512] (may alias x)
        int T_c) {
    int t = blockIdx.x;
    if (t >= T_c) return;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;

    float4 v = reinterpret_cast<const float4*>(x + (size_t)t * 512)[tid];
    if constexpr (ADD_BIAS) {
        float4 pb = reinterpret_cast<const float4*>(pre_bias)[tid];
        v.x += pb.x; v.y += pb.y; v.z += pb.z; v.w += pb.w;
    }

    __shared__ float sm_m[4], sm_v[4];
    __shared__ float s_mean, s_inv;

    float s1 = warp_reduce_sum32(v.x + v.y + v.z + v.w);
    if (lane == 0) sm_m[wid] = s1;
    __syncthreads();
    if (tid == 0) s_mean = (sm_m[0] + sm_m[1] + sm_m[2] + sm_m[3]) * (1.0f / 512.0f);
    __syncthreads();
    float mean = s_mean;

    float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
    float s2 = warp_reduce_sum32(dx*dx + dy*dy + dz*dz + dw*dw);
    if (lane == 0) sm_v[wid] = s2;
    __syncthreads();
    if (tid == 0) s_inv = rsqrtf((sm_v[0] + sm_v[1] + sm_v[2] + sm_v[3]) * (1.0f / 512.0f) + 1e-6f);
    __syncthreads();
    float inv = s_inv;

    float4 w4 = reinterpret_cast<const float4*>(ln_w)[tid];
    float4 b4 = reinterpret_cast<const float4*>(ln_b)[tid];
    reinterpret_cast<float4*>(out + (size_t)t * 512)[tid] = make_float4(
        __fmaf_rn(dx * inv, w4.x, b4.x),
        __fmaf_rn(dy * inv, w4.y, b4.y),
        __fmaf_rn(dz * inv, w4.z, b4.z),
        __fmaf_rn(dw * inv, w4.w, b4.w));
}

// 6. Cross-branch coupling (exact AP-BWE order: x_mag += x_pha; x_pha += x_mag;)
__global__ __launch_bounds__(256, 4)
void bwe_cross_couple_f4_kernel(float4* __restrict__ x_mag, float4* __restrict__ x_pha, size_t n4) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n4) return;
    float4 m = x_mag[i];
    float4 p = x_pha[i];
    m.x += p.x; m.y += p.y; m.z += p.z; m.w += p.w;
    p.x += m.x; p.y += m.y; p.z += m.z; p.w += m.w;
    x_mag[i] = m;
    x_pha[i] = p;
}

// 7. Fused Depthwise Conv1d (512, k=7, pad=3) + LayerNorm(512, eps=1e-6) — ZERO WAR race!
__global__ __launch_bounds__(128, 4)
void bwe_dwconv7_ln512_kernel(
        const float* __restrict__ x,     // [T_c, 512]
        const float* __restrict__ dw_w,  // [512, 7]
        const float* __restrict__ dw_b,  // [512]
        const float* __restrict__ ln_w,  // [512]
        const float* __restrict__ ln_b,  // [512]
        float* __restrict__ out,         // [T_c, 512]
        int T_c) {
    int t = blockIdx.x;
    if (t >= T_c) return;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int c0 = tid * 4;

    float4 v = reinterpret_cast<const float4*>(dw_b)[tid];
#pragma unroll
    for (int k = 0; k < 7; ++k) {
        int ts = t + k - 3;
        if (ts >= 0 && ts < T_c) {
            float4 xs = reinterpret_cast<const float4*>(x + (size_t)ts * 512)[tid];
            v.x = __fmaf_rn(xs.x, dw_w[(c0 + 0) * 7 + k], v.x);
            v.y = __fmaf_rn(xs.y, dw_w[(c0 + 1) * 7 + k], v.y);
            v.z = __fmaf_rn(xs.z, dw_w[(c0 + 2) * 7 + k], v.z);
            v.w = __fmaf_rn(xs.w, dw_w[(c0 + 3) * 7 + k], v.w);
        }
    }

    __shared__ float sm_m[4], sm_v[4];
    __shared__ float s_mean, s_inv;

    float s1 = warp_reduce_sum32(v.x + v.y + v.z + v.w);
    if (lane == 0) sm_m[wid] = s1;
    __syncthreads();
    if (tid == 0) s_mean = (sm_m[0] + sm_m[1] + sm_m[2] + sm_m[3]) * (1.0f / 512.0f);
    __syncthreads();
    float mean = s_mean;

    float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
    float s2 = warp_reduce_sum32(dx*dx + dy*dy + dz*dz + dw*dw);
    if (lane == 0) sm_v[wid] = s2;
    __syncthreads();
    if (tid == 0) s_inv = rsqrtf((sm_v[0] + sm_v[1] + sm_v[2] + sm_v[3]) * (1.0f / 512.0f) + 1e-6f);
    __syncthreads();
    float inv = s_inv;

    float4 w4 = reinterpret_cast<const float4*>(ln_w)[tid];
    float4 b4 = reinterpret_cast<const float4*>(ln_b)[tid];
    reinterpret_cast<float4*>(out + (size_t)t * 512)[tid] = make_float4(
        __fmaf_rn(dx * inv, w4.x, b4.x),
        __fmaf_rn(dy * inv, w4.y, b4.y),
        __fmaf_rn(dz * inv, w4.z, b4.z),
        __fmaf_rn(dw * inv, w4.w, b4.w));
}

// 8. ConvNeXt Exact Erf GELU + Gamma-Scaled Residual: x[t, c] += gamma[c] * y[t, c]
__global__ __launch_bounds__(256, 4)
void bwe_gelu_erf_kernel(float* __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = gelu_erf_f(x[i]);
}

__global__ __launch_bounds__(256, 4)
void bwe_gamma_residual_f4_kernel(
        float4* __restrict__ x,
        const float4* __restrict__ y,
        const float4* __restrict__ gamma, // [128] float4 (= 512)
        int T_c) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)T_c * 128;
    if (idx >= tot) return;
    int c4 = (int)(idx & 127);
    float4 xv = x[idx], yv = y[idx], gv = gamma[c4];
    x[idx] = make_float4(
        __fmaf_rn(yv.x, gv.x, xv.x),
        __fmaf_rn(yv.y, gv.y, xv.y),
        __fmaf_rn(yv.z, gv.z, xv.z),
        __fmaf_rn(yv.w, gv.w, xv.w));
}

// 9. Post Spectral Blend (optional lossless_low + silence gate) + In-LDS 1024-pt IFFT -> 320-sample frames!
__global__ __launch_bounds__(256, 2)
void bwe_blend_ifft1024_chunk_kernel(
        const float* __restrict__ mag_nb,    // [T_c, 513]
        const float* __restrict__ orig_re,   // [T_c, 513]
        const float* __restrict__ orig_im,   // [T_c, 513]
        const float* __restrict__ delta_mag, // [T_c, 513]
        const float* __restrict__ pha_r,     // [T_c, 513]
        const float* __restrict__ pha_i,     // [T_c, 513]
        const float* __restrict__ frame_rms, // [T_c]
        float* __restrict__ out_frames320,   // [T_out, 320]
        int local_f0, int T_out, int lossless_low) {
    int fo = blockIdx.x;
    if (fo >= T_out) return;
    int ft = local_f0 + fo;
    int tid = threadIdx.x;

    __shared__ float sr[1024];
    __shared__ float si[1024];

    float rms = frame_rms[ft];
    float gate = lossless_low ? fminf(1.0f, fmaxf(0.0f, (rms - 2.0e-4f) * (1.0f / 8.0e-4f))) : 1.0f;
    size_t row = (size_t)ft * 513;

    // Populate Hermitian-symmetric 1024-pt spectrum directly into bit-reversed LDS!
    for (int b = tid; b < 513; b += 256) {
        float m_wb = mag_nb[row + b] + delta_mag[row + b];
        float amp  = expf(fminf(m_wb, 20.0f));
        float ph   = atan2f(pha_i[row + b], pha_r[row + b]);
        float wr   = amp * cosf(ph);
        float wi   = amp * sinf(ph);

        float re = wr, im = wi;
        if (lossless_low) {
            float m_hi = 0.0f;
            if (b >= 252) m_hi = 1.0f;
            else if (b > 224) {
                float u = (float)(b - 224) * (1.0f / 28.0f);
                m_hi = 0.5f - 0.5f * cosf(CV3_PI * u);
            }
            float w = m_hi * gate;
            re = (1.0f - w) * orig_re[row + b] + w * wr;
            im = (1.0f - w) * orig_im[row + b] + w * wi;
        }
        if (b == 0 || b == 512) im = 0.0f;

        uint32_t br = __brev((uint32_t)b) >> 22;
        sr[br] = re;
        si[br] = im;
        if (b > 0 && b < 512) {
            uint32_t br_c = __brev((uint32_t)(1024 - b)) >> 22;
            sr[br_c] = re;
            si[br_c] = -im;
        }
    }
    __syncthreads();

    bwe_fft1024_lds(sr, si, true);

    // Extract centered 320 samples [352..671] scaled by (1/1024) * hann_window(320)!
    float* dst = out_frames320 + (size_t)fo * 320;
    for (int wm = tid; wm < 320; wm += 256) {
        float win = 0.5f * (1.0f - cosf((2.0f * CV3_PI / 320.0f) * (float)wm));
        dst[wm] = (sr[352 + wm] * (1.0f / 1024.0f)) * win;
    }
}

// 10. Overlap-Add Chunk iSTFT (win=320, hop=80, center=True pad=512 -> <= 4 frames/sample!)
__global__ __launch_bounds__(256, 4)
void bwe_istft_ola_chunk_kernel(
        const float* __restrict__ frames320, // [T_out, 320] for global frames [o0 .. o0 + T_out)
        float* __restrict__ wav48_out,       // [L48]
        int o0, int T_out, int n0, int n1, int T_total) {
    int n = n0 + blockIdx.x * 256 + threadIdx.x;
    if (n >= n1) return;

    // Frame f covers sample n iff 0 <= (n + 512) - f*80 - 352 < 320  <=>  0 <= n + 160 - f*80 < 320
    int f_lo = max(0, (n - 159) / 80);
    int f_hi = min(T_total - 1, (n + 160) / 80);
    float num = 0.0f, den = 0.0f;
    for (int f = f_lo; f <= f_hi; ++f) {
        int wm = n + 160 - f * 80;
        if (wm >= 0 && wm < 320) {
            int fo = f - o0;
            if (fo >= 0 && fo < T_out) {
                float win = 0.5f * (1.0f - cosf((2.0f * CV3_PI / 320.0f) * (float)wm));
                num += frames320[(size_t)fo * 320 + wm];
                den += win * win;
            }
        }
    }
    float v = (den > 1e-8f) ? (num / den) : 0.0f;
    wav48_out[n] = fminf(fmaxf(v, -0.999f), 0.999f);
}

// ============================================================================
// Native RDNA HIP AP-BWE 24k -> 48k Engine Context
// Reuses caller's `d_shared_scratch` -> ZERO extra scratch VRAM!
// ============================================================================
struct BweBlockPtrs {
    const float* dw_w = nullptr;
    const float* dw_b = nullptr;
    const float* ln_w = nullptr;
    const float* ln_b = nullptr;
    const Rcv3Tensor* pw1_w = nullptr;
    const float* pw1_b = nullptr;
    const Rcv3Tensor* pw2_w = nullptr;
    const float* pw2_b = nullptr;
    const float* gamma = nullptr;
};

struct BweEngine {
    RbweModel model;
    rocblas_handle rb = nullptr;
    hipStream_t stream = nullptr;
    bool loaded = false;
    bool lossless_low = true; // default: 0-10.5 kHz lossless original + silence floor gate!

    const float* d_cp_mag_w = nullptr; const float* d_cp_mag_b = nullptr;
    const float* d_np_mag_w = nullptr; const float* d_np_mag_b = nullptr;
    const float* d_cp_pha_w = nullptr; const float* d_cp_pha_b = nullptr;
    const float* d_np_pha_w = nullptr; const float* d_np_pha_b = nullptr;
    std::vector<BweBlockPtrs> mag_blks, pha_blks;
    const float* d_npost_mag_w = nullptr; const float* d_npost_mag_b = nullptr;
    const float* d_npost_pha_w = nullptr; const float* d_npost_pha_b = nullptr;
    const float* d_post_mag_w = nullptr;  const float* d_post_mag_b = nullptr;
    const float* d_post_pr_w  = nullptr;  const float* d_post_pr_b  = nullptr;
    const float* d_post_pi_w  = nullptr;  const float* d_post_pi_b  = nullptr;

    float* d_kaiser32 = nullptr;

    // Chunking constants: 32-frame context > 27-frame receptive field -> 100% exact!
    static constexpr int CHUNK_VALID = 1920;
    static constexpr int PAD_CTX     = 32;
    static constexpr int MAX_TC      = CHUNK_VALID + 2 * PAD_CTX; // 1984
    static constexpr int IM2COL_STRIP = 256;

    // Scratch pointers (bound inside engine's shared scratch slab -> 0 extra scratch VRAM!)
    float* d_mag_nb    = nullptr; // [MAX_TC, 513]
    float* d_pha_nb    = nullptr; // [MAX_TC, 513]
    float* d_orig_re   = nullptr; // [MAX_TC, 513]
    float* d_orig_im   = nullptr; // [MAX_TC, 513]
    float* d_frame_rms = nullptr; // [MAX_TC]
    float* d_x_mag     = nullptr; // [MAX_TC, 512]
    float* d_x_pha     = nullptr; // [MAX_TC, 512]
    float* d_x_norm    = nullptr; // [MAX_TC, 512]
    float* d_pw_mid    = nullptr; // [MAX_TC, 1536]
    float* d_pw_out    = nullptr; // [MAX_TC, 512]
    float* d_post_mag  = nullptr; // [MAX_TC, 513] (aliased with d_pw_mid)
    float* d_post_pr   = nullptr; // [MAX_TC, 513] (aliased with d_pw_mid + 1*...)
    float* d_post_pi   = nullptr; // [MAX_TC, 513] (aliased with d_pw_mid + 2*...)
    float* d_im2col    = nullptr; // [IM2COL_STRIP, 7 * 513]
    float* d_frames320 = nullptr; // [MAX_TC, 320]
    __half* d_x_f16    = nullptr; // [MAX_TC, 1536]
    int8_t* d_x_i8     = nullptr; // [MAX_TC, 1536]
    float*  d_x_sc     = nullptr; // [24, MAX_TC]
    float*  d_wav24    = nullptr; // dynamically sized tail of shared scratch or small owned buf
    float*  d_wav48_in = nullptr;
    float*  d_wav48_out = nullptr;
    size_t  wav_cap_24 = 0;

    void* owned_scratch = nullptr;
    float* d_owned_wav  = nullptr;
    size_t owned_wav_cap24 = 0;

    static double bessel_i0(double x) {
        double sum = 1.0, term = 1.0, x2 = (x * 0.5) * (x * 0.5);
        for (int k = 1; k <= 25; ++k) {
            term *= x2 / ((double)k * (double)k);
            sum += term;
        }
        return sum;
    }

    static size_t required_scratch_bytes() {
        auto a256 = [](size_t n) { return (n + 255ull) & ~255ull; };
        size_t s = 0;
        s += a256((size_t)MAX_TC * 513 * 4) * 4;     // mag_nb, pha_nb, orig_re, orig_im (~16.3 MB)
        s += a256((size_t)MAX_TC * 4);               // frame_rms
        s += a256((size_t)MAX_TC * 512 * 4) * 4;     // x_mag, x_pha, x_norm, pw_out (~16.3 MB)
        s += a256((size_t)MAX_TC * 1539 * 4);        // pw_mid / aliased post_mag+pr+pi (~12.2 MB)
        s += a256((size_t)IM2COL_STRIP * 7 * 513 * 4); // ~3.7 MB
        s += a256((size_t)MAX_TC * 320 * 4);         // frames320 (~2.5 MB)
        s += a256((size_t)MAX_TC * 1536 * 2);        // d_x_f16 (~6.1 MB)
        s += a256((size_t)MAX_TC * 1536 * 1);        // d_x_i8 (~3.0 MB)
        s += a256((size_t)MAX_TC * 24 * 4);          // d_x_sc (~0.2 MB)
        // Plus inline waveform workspace for up to 35s audio (840k x 24k + 2 x 1.68M x 48k = ~16.8 MB -> total ~77 MB << 281 MB!)
        s += a256(840000ull * 4);
        s += a256(1680000ull * 4) * 2;
        return s;
    }

    void bind_scratch(void* slab) {
        auto a256 = [](size_t n) { return (n + 255ull) & ~255ull; };
        uint8_t* p = static_cast<uint8_t*>(slab);
        auto take = [&](size_t bytes) -> void* { void* r = p; p += a256(bytes); return r; };

        d_mag_nb    = (float*)take((size_t)MAX_TC * 513 * 4);
        d_pha_nb    = (float*)take((size_t)MAX_TC * 513 * 4);
        d_orig_re   = (float*)take((size_t)MAX_TC * 513 * 4);
        d_orig_im   = (float*)take((size_t)MAX_TC * 513 * 4);
        d_frame_rms = (float*)take((size_t)MAX_TC * 4);
        d_x_mag     = (float*)take((size_t)MAX_TC * 512 * 4);
        d_x_pha     = (float*)take((size_t)MAX_TC * 512 * 4);
        d_x_norm    = (float*)take((size_t)MAX_TC * 512 * 4);
        d_pw_out    = (float*)take((size_t)MAX_TC * 512 * 4);
        // Note: 3 * 513 = 1539 > 1536, allocate 1539 to fit both pw_mid(1536) and 3*513!
        d_pw_mid    = (float*)take((size_t)MAX_TC * 1539 * 4);
        d_post_mag  = d_pw_mid;
        d_post_pr   = d_pw_mid + (size_t)MAX_TC * 513;
        d_post_pi   = d_pw_mid + (size_t)MAX_TC * 1026;
        d_im2col    = (float*)take((size_t)IM2COL_STRIP * 7 * 513 * 4);
        d_frames320 = (float*)take((size_t)MAX_TC * 320 * 4);
        d_x_f16     = (__half*)take((size_t)MAX_TC * 1536 * 2);
        d_x_i8      = (int8_t*)take((size_t)MAX_TC * 1536 * 1);
        d_x_sc      = (float*)take((size_t)MAX_TC * 24 * 4);
        wav_cap_24  = 840000;
        d_wav24     = (float*)take(wav_cap_24 * 4);
        d_wav48_in  = (float*)take(wav_cap_24 * 2 * 4);
        d_wav48_out = (float*)take(wav_cap_24 * 2 * 4);
    }

    void init(const std::string& rbwe_path, rocblas_handle rb_h, hipStream_t st, void* external_scratch = nullptr) {
        destroy();
        rb = rb_h;
        stream = st;
        model.load(rbwe_path);

        auto req_f32 = [&](const std::string& nm, uint64_t expected_elems) -> const float* {
            const auto& t = model.get(nm);
            if (t.dtype != RCV3_DTYPE_F32 || t.nbytes != expected_elems * sizeof(float))
                throw std::runtime_error("Invalid .rbwe F32 tensor shape/dtype: " + nm);
            return reinterpret_cast<const float*>(t.dev_ptr);
        };
        auto req_mat = [&](const std::string& nm, uint64_t m, uint64_t k) -> const Rcv3Tensor* {
            const auto& t = model.get(nm);
            if (t.ndims != 2 || t.ne[0] != m || t.ne[1] != k ||
                (t.dtype != RCV3_DTYPE_F16 && t.dtype != RCV3_DTYPE_Q8I_G64 && t.dtype != RCV3_DTYPE_F32))
                throw std::runtime_error("Invalid .rbwe matrix shape/dtype: " + nm);
            return &t;
        };

        d_cp_mag_w = req_f32("bwe.conv_pre_mag.weight", 512ull * 7 * 513);
        d_cp_mag_b = req_f32("bwe.conv_pre_mag.bias",   512ull);
        d_np_mag_w = req_f32("bwe.norm_pre_mag.weight", 512ull);
        d_np_mag_b = req_f32("bwe.norm_pre_mag.bias",   512ull);
        d_cp_pha_w = req_f32("bwe.conv_pre_pha.weight", 512ull * 7 * 513);
        d_cp_pha_b = req_f32("bwe.conv_pre_pha.bias",   512ull);
        d_np_pha_w = req_f32("bwe.norm_pre_pha.weight", 512ull);
        d_np_pha_b = req_f32("bwe.norm_pre_pha.bias",   512ull);

        mag_blks.resize(model.layers);
        pha_blks.resize(model.layers);
        for (int l = 0; l < model.layers; ++l) {
            auto load_blk = [&](const char* br, BweBlockPtrs& bp) {
                std::string p = std::string("bwe.") + br + ".L" + std::to_string(l);
                bp.dw_w  = req_f32(p + ".dw.weight", 512ull * 7);
                bp.dw_b  = req_f32(p + ".dw.bias",   512ull);
                bp.ln_w  = req_f32(p + ".norm.weight", 512ull);
                bp.ln_b  = req_f32(p + ".norm.bias",   512ull);
                bp.pw1_w = req_mat(p + ".pwconv1.weight", 1536ull, 512ull);
                bp.pw1_b = req_f32(p + ".pwconv1.bias",   1536ull);
                bp.pw2_w = req_mat(p + ".pwconv2.weight", 512ull, 1536ull);
                bp.pw2_b = req_f32(p + ".pwconv2.bias",   512ull);
                bp.gamma = req_f32(p + ".gamma",          512ull);
            };
            load_blk("mag", mag_blks[l]);
            load_blk("pha", pha_blks[l]);
        }

        d_npost_mag_w = req_f32("bwe.norm_post_mag.weight",   512ull);
        d_npost_mag_b = req_f32("bwe.norm_post_mag.bias",     512ull);
        d_npost_pha_w = req_f32("bwe.norm_post_pha.weight",   512ull);
        d_npost_pha_b = req_f32("bwe.norm_post_pha.bias",     512ull);
        d_post_mag_w  = req_f32("bwe.linear_post_mag.weight", 513ull * 512);
        d_post_mag_b  = req_f32("bwe.linear_post_mag.bias",   513ull);
        d_post_pr_w   = req_f32("bwe.linear_post_pha_r.weight", 513ull * 512);
        d_post_pr_b   = req_f32("bwe.linear_post_pha_r.bias",   513ull);
        d_post_pi_w   = req_f32("bwe.linear_post_pha_i.weight", 513ull * 512);
        d_post_pi_b   = req_f32("bwe.linear_post_pha_i.bias",   513ull);

        // Precompute exact 32-tap symmetric Kaiser-sinc filter (beta = 5.0) for 2x upsampling
        float h_odd[32];
        double sum = 0.0;
        const double beta = 5.0;
        const double inv_i0 = 1.0 / bessel_i0(beta);
        for (int k = 0; k < 32; ++k) {
            double x = (double)(k - 15) - 0.5; // -15.5 .. +15.5
            double sinc = std::sin(3.14159265358979323846 * x) / (3.14159265358979323846 * x);
            double r = x / 16.0;
            double win = (std::fabs(r) < 1.0) ? (bessel_i0(beta * std::sqrt(1.0 - r * r)) * inv_i0) : 0.0;
            double v = sinc * win;
            h_odd[k] = static_cast<float>(v);
            sum += v;
        }
        for (int k = 0; k < 32; ++k) h_odd[k] = static_cast<float>((double)h_odd[k] / sum);
        HIP_CHECK(hipMalloc(&d_kaiser32, 32 * sizeof(float)));
        HIP_CHECK(hipMemcpy(d_kaiser32, h_odd, 32 * sizeof(float), hipMemcpyHostToDevice));

        if (external_scratch) {
            bind_scratch(external_scratch);
        } else {
            HIP_CHECK(hipMalloc(&owned_scratch, required_scratch_bytes() + 4096));
            bind_scratch(owned_scratch);
        }
        loaded = true;
    }

    void run_conv_pre(const float* d_in, const float* d_w, const float* d_b,
                      const float* d_lnw, const float* d_lnb, float* d_out, int T_c) {
        ROCBLAS_CHECK(rocblas_set_stream(rb, stream));
        float alpha = 1.0f, beta = 0.0f;
        for (int t0 = 0; t0 < T_c; t0 += IM2COL_STRIP) {
            int ts = std::min(IM2COL_STRIP, T_c - t0);
            size_t tot = (size_t)ts * (7 * 513);
            bwe_im2col_pre_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_in, d_im2col, T_c, t0, ts);
            ROCBLAS_CHECK(rocblas_sgemm(
                rb, rocblas_operation_transpose, rocblas_operation_none,
                512, ts, 7 * 513, &alpha,
                d_w, 7 * 513,
                d_im2col, 7 * 513,
                &beta,
                d_out + (size_t)t0 * 512, 512));
        }
        bwe_layernorm512_kernel<true><<<T_c, 128, 0, stream>>>(d_out, d_b, d_lnw, d_lnb, d_out, T_c);
    }

    void run_convnext_block(const BweBlockPtrs& blk, float* d_x, int T_c) {
        GemmScratch gs{rb, d_x_f16, d_x_i8, d_x_sc};
        bwe_dwconv7_ln512_kernel<<<T_c, 128, 0, stream>>>(d_x, blk.dw_w, blk.dw_b, blk.ln_w, blk.ln_b, d_x_norm, T_c);
        cv3_linear(gs, *blk.pw1_w, d_x_norm, blk.pw1_b, d_pw_mid, 1536, T_c, 512, false, stream);
        size_t n_mid = (size_t)T_c * 1536;
        bwe_gelu_erf_kernel<<<(n_mid + 255) / 256, 256, 0, stream>>>(d_pw_mid, n_mid);
        cv3_linear(gs, *blk.pw2_w, d_pw_mid, blk.pw2_b, d_pw_out, 512, T_c, 1536, false, stream);
        size_t n4 = (size_t)T_c * 128;
        bwe_gamma_residual_f4_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<float4*>(d_x),
            reinterpret_cast<const float4*>(d_pw_out),
            reinterpret_cast<const float4*>(blk.gamma), T_c);
    }

    void run_linear_post_513(const float* d_in, const float* d_w, const float* d_b, float* d_out, int T_c) {
        ROCBLAS_CHECK(rocblas_set_stream(rb, stream));
        float alpha = 1.0f, beta = 0.0f;
        ROCBLAS_CHECK(rocblas_sgemm(
            rb, rocblas_operation_transpose, rocblas_operation_none,
            513, T_c, 512, &alpha,
            d_w, 512,
            d_in, 512,
            &beta,
            d_out, 513));
        size_t tot = (size_t)T_c * 513;
        add_bias_2d_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(d_out, d_b, 513, T_c);
    }

    void release_temp_wav() {
        if (d_owned_wav) {
            if (stream) (void)hipStreamSynchronize(stream);
            (void)hipFree(d_owned_wav);
            d_owned_wav = nullptr;
            owned_wav_cap24 = 0;
        }
    }

    // Upsample 24kHz PCM [N24] -> 48kHz PCM [2 * N24] on GPU!
    std::vector<float> process_24k_to_48k(const float* pcm24, size_t n24, std::atomic<bool>* cancel = nullptr) {
        if (!loaded || n24 == 0) return {};
        if (cancel && cancel->load(std::memory_order_acquire)) return {};
        if (n24 > 100000000ull) throw std::runtime_error("BWE input audio length exceeds limit");
        struct TempWavGuard { BweEngine* self; ~TempWavGuard() { self->release_temp_wav(); } } temp_guard{this};
        const int N24 = static_cast<int>(n24);
        const int L48 = N24 * 2;
        const int T_total = L48 / 80 + 1;

        float* p24 = d_wav24;
        float* p48_in = d_wav48_in;
        float* p48_out = d_wav48_out;
        if (n24 > wav_cap_24) {
            if (n24 > owned_wav_cap24) {
                release_temp_wav();
                size_t new_cap = (n24 + 65535ull) & ~65535ull;
                HIP_CHECK(hipMalloc(&d_owned_wav, new_cap * 5 * sizeof(float)));
                owned_wav_cap24 = new_cap;
            }
            p24     = d_owned_wav;
            p48_in  = d_owned_wav + owned_wav_cap24;
            p48_out = d_owned_wav + owned_wav_cap24 * 3;
        }

        // 1. Upload 24k PCM & 2x Kaiser-sinc upsample to 48kHz on GPU
        HIP_CHECK(hipMemcpyAsync(p24, pcm24, (size_t)N24 * sizeof(float), hipMemcpyHostToDevice, stream));
        bwe_upsample2x_kaiser_kernel<<<(L48 + 255) / 256, 256, 0, stream>>>(p24, d_kaiser32, p48_in, N24);

        // 2. Overlap-discard chunked AP-BWE (32-frame context > 27-frame RF -> 0 boundary error!)
        for (int v0 = 0; v0 < T_total; v0 += CHUNK_VALID) {
            if (cancel && cancel->load(std::memory_order_acquire)) {
                (void)hipStreamSynchronize(stream);
                return {};
            }
            int v1 = std::min(T_total, v0 + CHUNK_VALID);
            int f_start = std::max(0, v0 - PAD_CTX);
            int f_end   = std::min(T_total, v1 + PAD_CTX);
            int T_c     = f_end - f_start;

            bwe_stft1024_chunk_kernel<<<T_c, 256, 0, stream>>>(
                p48_in, d_mag_nb, d_pha_nb, d_orig_re, d_orig_im, d_frame_rms, L48, f_start, T_c);

            run_conv_pre(d_mag_nb, d_cp_mag_w, d_cp_mag_b, d_np_mag_w, d_np_mag_b, d_x_mag, T_c);
            run_conv_pre(d_pha_nb, d_cp_pha_w, d_cp_pha_b, d_np_pha_w, d_np_pha_b, d_x_pha, T_c);

            size_t n4 = (size_t)T_c * 128;
            for (int l = 0; l < model.layers; ++l) {
                bwe_cross_couple_f4_kernel<<<(n4 + 255) / 256, 256, 0, stream>>>(
                    reinterpret_cast<float4*>(d_x_mag), reinterpret_cast<float4*>(d_x_pha), n4);
                run_convnext_block(mag_blks[l], d_x_mag, T_c);
                run_convnext_block(pha_blks[l], d_x_pha, T_c);
            }

            bwe_layernorm512_kernel<false><<<T_c, 128, 0, stream>>>(d_x_mag, nullptr, d_npost_mag_w, d_npost_mag_b, d_x_norm, T_c);
            run_linear_post_513(d_x_norm, d_post_mag_w, d_post_mag_b, d_post_mag, T_c);

            bwe_layernorm512_kernel<false><<<T_c, 128, 0, stream>>>(d_x_pha, nullptr, d_npost_pha_w, d_npost_pha_b, d_x_norm, T_c);
            run_linear_post_513(d_x_norm, d_post_pr_w, d_post_pr_b, d_post_pr, T_c);
            run_linear_post_513(d_x_norm, d_post_pi_w, d_post_pi_b, d_post_pi, T_c);

            // Include +/- 3 neighbor frames for exact OLA on output sample slice [n0, n1)
            int o0 = std::max(0, v0 - 3);
            int o1 = std::min(T_total, v1 + 3);
            int T_out = o1 - o0;
            int local_f0 = o0 - f_start;

            bwe_blend_ifft1024_chunk_kernel<<<T_out, 256, 0, stream>>>(
                d_mag_nb, d_orig_re, d_orig_im, d_post_mag, d_post_pr, d_post_pi, d_frame_rms,
                d_frames320, local_f0, T_out, lossless_low ? 1 : 0);

            int n0 = (v0 == 0) ? 0 : (v0 * 80);
            int n1 = (v1 == T_total) ? L48 : (v1 * 80);
            int n_len = n1 - n0;
            if (n_len > 0) {
                bwe_istft_ola_chunk_kernel<<<(n_len + 255) / 256, 256, 0, stream>>>(
                    d_frames320, p48_out, o0, T_out, n0, n1, T_total);
            }
        }

        std::vector<float> out(L48);
        HIP_CHECK_KERNEL();
        HIP_CHECK(hipMemcpyAsync(out.data(), p48_out, (size_t)L48 * sizeof(float), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        return out;
    }

    void destroy() {
        if (d_kaiser32) { (void)hipFree(d_kaiser32); d_kaiser32 = nullptr; }
        if (owned_scratch) { (void)hipFree(owned_scratch); owned_scratch = nullptr; }
        if (d_owned_wav) { (void)hipFree(d_owned_wav); d_owned_wav = nullptr; }
        model.free_gpu();
        loaded = false;
    }
    ~BweEngine() { destroy(); }
};
