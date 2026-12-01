#pragma once

#include "rdna_cv3_isa.cuh"
#include "rdna_cv3_format.hpp"
#include "rdna_cv3_tokenizer.hpp"
#include "rdna_cv3_gemm.cuh"
#include "rdna_cv3_llm.cuh"
#include "rdna_cv3_dit.cuh"
#include "rdna_cv3_hift.cuh"
#include "rdna_cv3_bwe.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// ============================================================================
// GPU In-Place Voice Overlay Patcher Kernels (Supports F16, F32 & Q8I-G64!)
// Applies W[row_off : row_off + M_slice, :] += eff_scale * (B @ A) (or full
// replacement) on GPU in < 10 ms total with ZERO extra VRAM!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void apply_voice_overlay_f16_kernel(
        __half* __restrict__ W,
        const float* __restrict__ A, // [rank, K]
        const float* __restrict__ B, // [M_slice, rank]
        int* __restrict__ d_err_flag,
        float eff_scale, int row_off, int M_slice, int K, int rank) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)M_slice * K;
    if (idx >= tot) return;
    int r_loc = (int)(idx / K);
    int k     = (int)(idx % K);
    float delta = 0.0f;
    const float* br = B + (size_t)r_loc * rank;
    for (int t = 0; t < rank; ++t) {
        delta = __fmaf_rn(br[t], A[(size_t)t * K + k], delta);
    }
    size_t w_idx = (size_t)(row_off + r_loc) * K + k;
    float v = __half2float(W[w_idx]) + eff_scale * delta;
    if (!isfinite(v) || fabsf(v) > 65504.0f) {
        atomicOr(d_err_flag, 1);
        return;
    }
    W[w_idx] = __float2half_rn(v);
}

__global__ __launch_bounds__(256, 4)
void apply_voice_overlay_f32_kernel(
        float* __restrict__ W,
        const float* __restrict__ A, // [rank, K]
        const float* __restrict__ B, // [M_slice, rank]
        int* __restrict__ d_err_flag,
        float eff_scale, int row_off, int M_slice, int K, int rank) {
    size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
    size_t tot = (size_t)M_slice * K;
    if (idx >= tot) return;
    int r_loc = (int)(idx / K);
    int k     = (int)(idx % K);
    float delta = 0.0f;
    const float* br = B + (size_t)r_loc * rank;
    for (int t = 0; t < rank; ++t) {
        delta = __fmaf_rn(br[t], A[(size_t)t * K + k], delta);
    }
    size_t w_idx = (size_t)(row_off + r_loc) * K + k;
    float v = W[w_idx] + eff_scale * delta;
    if (!isfinite(v)) {
        atomicOr(d_err_flag, 1);
        return;
    }
    W[w_idx] = v;
}

// 1 warp (32 lanes = 32 rows) per (tile32, kg64) group!
// Dequantizes 64 int8 weights -> adds eff_scale * (B @ A) -> re-quantizes exact Q8I-G64 in-place!
__global__ __launch_bounds__(32, 8)
void apply_voice_overlay_q8i_kernel(
        uint32_t* __restrict__ w_soa,
        const float* __restrict__ A, // [rank, K]
        const float* __restrict__ B, // [M_slice, rank]
        int* __restrict__ d_err_flag,
        float eff_scale, int tile_off, int n_kg, int K, int rank) {
    int local_tile = blockIdx.x;
    int kg = blockIdx.y;
    int lane = threadIdx.x; // 0..31 -> local row inside tile
    int r_loc = local_tile * 32 + lane;
    int tile = tile_off + local_tile;

    uint32_t* wp = w_soa + ((size_t)tile * n_kg + kg) * (17 * 32) + lane;
    float d_old = __uint_as_float(wp[16 * 32]);
    const float* br = B + (size_t)r_loc * rank;

    float vals[64];
    float amax = 0.0f;
    int k_base = kg * 64;
    for (int w = 0; w < 16; ++w) {
        uint32_t pk = wp[w * 32];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int8_t q = static_cast<int8_t>((pk >> (j * 8)) & 0xFFu);
            int k = k_base + w * 4 + j;
            float delta = 0.0f;
            for (int t = 0; t < rank; ++t) {
                delta = __fmaf_rn(br[t], A[(size_t)t * K + k], delta);
            }
            float v = static_cast<float>(q) * d_old + eff_scale * delta;
            if (!isfinite(v)) {
                atomicOr(d_err_flag, 1);
                return;
            }
            vals[w * 4 + j] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }

    float d_new = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    for (int w = 0; w < 16; ++w) {
        uint32_t pk = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q = max(-127, min(127, (int)rintf(vals[w * 4 + j] * inv_d)));
            pk |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (j * 8));
        }
        wp[w * 32] = pk;
    }
    wp[16 * 32] = __float_as_uint(d_new);
}

// Full-tensor replacement onto a Q8I-G64 matrix slice (1 warp = 32 rows per (tile32, kg64))
__global__ __launch_bounds__(32, 8)
void replace_voice_overlay_q8i_kernel(
        uint32_t* __restrict__ w_soa,
        const float* __restrict__ src_f32, // [M_slice, K]
        int* __restrict__ d_err_flag,
        int tile_off, int n_kg, int K) {
    int local_tile = blockIdx.x;
    int kg = blockIdx.y;
    int lane = threadIdx.x;
    int r_loc = local_tile * 32 + lane;
    int tile = tile_off + local_tile;

    uint32_t* wp = w_soa + ((size_t)tile * n_kg + kg) * (17 * 32) + lane;
    const float* sr = src_f32 + (size_t)r_loc * K + kg * 64;

    float vals[64];
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) {
        float v = sr[i];
        if (!isfinite(v)) {
            atomicOr(d_err_flag, 1);
            return;
        }
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }

    float d_new = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_d = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    for (int w = 0; w < 16; ++w) {
        uint32_t pk = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q = max(-127, min(127, (int)rintf(vals[w * 4 + j] * inv_d)));
            pk |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (j * 8));
        }
        wp[w * 32] = pk;
    }
    wp[16 * 32] = __float_as_uint(d_new);
}

// ============================================================================
// Official CosyVoice Text Utilities (Emoji Strip + Sentence Budget Splitter)
// Exact parity with cosyvoice-tts.cpp & cosyvoice-text-chunk.cpp!
// ============================================================================
namespace cv3_text {

inline constexpr bool is_emoji_cp(uint32_t cp) {
    if (cp >= 0x1F000 && cp <= 0x1FAFF) return true;
    if (cp >= 0x2600 && cp <= 0x27BF) return true;
    if (cp >= 0x2B00 && cp <= 0x2BFF) return true;
    if ((cp >= 0x231A && cp <= 0x231B) || (cp >= 0x23E9 && cp <= 0x23EC)
        || cp == 0x23F0 || cp == 0x23F3 || (cp >= 0x23F8 && cp <= 0x23FA)) return true;
    if (cp == 0x25AA || cp == 0x25AB || cp == 0x25B6 || cp == 0x25C0
        || (cp >= 0x25FB && cp <= 0x25FE)) return true;
    if (cp >= 0x1F1E6 && cp <= 0x1F1FF) return true;
    if (cp >= 0x1F3FB && cp <= 0x1F3FF) return true;
    if (cp == 0xFE0F) return true;
    return false;
}

inline uint32_t decode_utf8_cp(std::string_view text, size_t i, size_t& len) {
    const auto b0 = static_cast<unsigned char>(text[i]);
    if ((b0 & 0x80) == 0) { len = 1; return b0; }
    if ((b0 & 0xE0) == 0xC0) len = 2;
    else if ((b0 & 0xF0) == 0xE0) len = 3;
    else if ((b0 & 0xF8) == 0xF0) len = 4;
    else { len = 1; return b0; }
    if (i + len > text.size()) { len = 1; return b0; }
    for (size_t k = 1; k < len; ++k)
        if ((static_cast<unsigned char>(text[i + k]) & 0xC0) != 0x80) { len = 1; return b0; }
    uint32_t cp = b0 & (0x7F >> len);
    for (size_t k = 1; k < len; ++k)
        cp = (cp << 6) | (static_cast<unsigned char>(text[i + k]) & 0x3F);
    return cp;
}

inline std::string strip_emoji(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    bool prev_emoji = false;
    size_t i = 0;
    while (i < text.size()) {
        size_t len = 0;
        uint32_t cp = decode_utf8_cp(text, i, len);
        bool drop = is_emoji_cp(cp);
        if (!drop && (cp == 0x200D || cp == 0x20E3) && prev_emoji) drop = true;
        if (!drop && (cp == 0x00A9 || cp == 0x00AE || cp == 0x2122) && i + len < text.size()) {
            size_t nl = 0;
            if (decode_utf8_cp(text, i + len, nl) == 0xFE0F) { drop = true; len += nl; }
        }
        if (drop) { prev_emoji = true; i += len; continue; }
        prev_emoji = false;
        out.append(text, i, len);
        i += len;
    }
    return out;
}

inline std::vector<std::string> split_into_fragments(std::string_view text) {
    static constexpr std::array<std::string_view, 7> hard_enders = {
        "\n", ".", "?", "!", "\xE3\x80\x82", "\xEF\xBC\x9F", "\xEF\xBC\x81"
    };
    static constexpr std::array<std::string_view, 5> soft_seps = {
        ",", ";", ":", "\xE3\x80\x81", "\xEF\xBC\x9B"
    };
    auto match_at = [&](size_t pos, std::string_view pat) {
        return pos + pat.size() <= text.size() && std::memcmp(text.data() + pos, pat.data(), pat.size()) == 0;
    };
    auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
    auto emit_trimmed = [&](std::vector<std::string>& out, size_t lo, size_t hi) {
        while (lo < hi && is_ws(text[lo])) ++lo;
        while (hi > lo && is_ws(text[hi - 1])) --hi;
        if (lo < hi) out.emplace_back(text.substr(lo, hi - lo));
    };

    std::vector<std::string> frags;
    if (text.empty()) return frags;
    size_t start = 0, i = 0;
    while (i < text.size()) {
        bool matched = false;
        for (const auto& e : hard_enders) {
            if (match_at(i, e)) {
                size_t end = i + e.size();
                emit_trimmed(frags, start, end);
                start = i = end;
                matched = true;
                break;
            }
        }
        if (matched) continue;
        for (const auto& s : soft_seps) {
            if (match_at(i, s)) {
                size_t end = i + s.size();
                emit_trimmed(frags, start, end);
                start = i = end;
                matched = true;
                break;
            }
        }
        if (matched) continue;
        size_t len = 1;
        (void)decode_utf8_cp(text, i, len);
        i += len;
    }
    if (start < text.size()) emit_trimmed(frags, start, text.size());
    return frags;
}

inline std::vector<std::vector<int>> reassemble_token_chunks(
        const std::vector<std::vector<int>>& frag_toks, size_t max_tokens) {
    std::vector<std::vector<int>> chunks;
    if (frag_toks.empty() || max_tokens == 0) return chunks;
    std::vector<int> cur;
    for (const auto& t : frag_toks) {
        if (!cur.empty() && cur.size() + t.size() > max_tokens) {
            chunks.push_back(std::move(cur));
            cur.clear();
        }
        cur.insert(cur.end(), t.begin(), t.end());
    }
    if (!cur.empty()) chunks.push_back(std::move(cur));
    return chunks;
}

inline std::vector<std::string> reassemble_string_chunks(
        const std::vector<std::string>& frags,
        size_t max_tokens,
        const std::function<size_t(const std::string&)>& token_count) {
    std::vector<std::string> chunks;
    if (frags.empty() || max_tokens == 0) return chunks;
    std::string cur;
    size_t cur_toks = 0;
    for (const auto& f : frags) {
        size_t ft = token_count(f);
        if (ft == 0) continue;
        if (!cur.empty() && cur_toks + ft > max_tokens) {
            chunks.push_back(std::move(cur));
            cur.clear();
            cur_toks = 0;
        }
        if (!cur.empty() && static_cast<unsigned char>(cur.back()) < 0x80 &&
            static_cast<unsigned char>(f.front()) < 0x80) {
            cur.push_back(' ');
        }
        cur.append(f);
        cur_toks += ft;
    }
    if (!cur.empty()) chunks.push_back(std::move(cur));
    return chunks;
}

} // namespace cv3_text

// ============================================================================
// WAV / PCM16 Helpers & Sacred Invariant #7: Deferred 44-byte WAV File Writer
// ============================================================================
inline int16_t cv3_float_to_pcm16(float x) {
    float c = std::fmax(-1.0f, std::fmin(1.0f, x));
    int v = static_cast<int>(std::lrintf(c * 32767.0f));
    if (v > 32767) v = 32767;
    if (v < -32768) v = -32768;
    return static_cast<int16_t>(v);
}

inline std::string cv3_build_wav_header(uint32_t sample_rate, uint32_t data_bytes = 0x7FFFFFFFu) {
    constexpr uint16_t channels = 1;
    constexpr uint16_t bits = 16;
    uint32_t byte_rate = sample_rate * channels * (bits / 8);
    uint16_t block_align = channels * (bits / 8);
    uint32_t chunk_size = 36u + data_bytes;
    uint32_t fmt_size = 16u;
    uint16_t audio_fmt = 1u;
    std::string h;
    h.reserve(44);
    h.append("RIFF", 4);
    h.append(reinterpret_cast<const char*>(&chunk_size), 4);
    h.append("WAVE", 4);
    h.append("fmt ", 4);
    h.append(reinterpret_cast<const char*>(&fmt_size), 4);
    h.append(reinterpret_cast<const char*>(&audio_fmt), 2);
    h.append(reinterpret_cast<const char*>(&channels), 2);
    h.append(reinterpret_cast<const char*>(&sample_rate), 4);
    h.append(reinterpret_cast<const char*>(&byte_rate), 4);
    h.append(reinterpret_cast<const char*>(&block_align), 2);
    h.append(reinterpret_cast<const char*>(&bits), 2);
    h.append("data", 4);
    h.append(reinterpret_cast<const char*>(&data_bytes), 4);
    return h;
}

// Deferred WAV Writer: NEVER creates or writes a 44-byte header until first valid PCM samples arrive!
struct DeferredWavWriter {
    std::string path;
    uint32_t sample_rate = 24000;
    bool raw_pcm = false;
    std::ofstream file;
    bool header_written = false;
    bool open_failed = false;
    uint32_t total_samples = 0;

    DeferredWavWriter(std::string p, uint32_t sr, bool pcm_only = false)
        : path(std::move(p)), sample_rate(sr), raw_pcm(pcm_only) {}

    bool write_chunk(const float* pcm, size_t n) {
        if (!pcm || n == 0) return true; // ignore empty chunks; NEVER write header yet!
        if (!file.is_open()) {
            file = cv3_open_ofstream(path, std::ios::binary | std::ios::trunc);
            if (!file) { open_failed = true; return false; }
            if (!raw_pcm) {
                auto hdr = cv3_build_wav_header(sample_rate, 0);
                file.write(hdr.data(), 44);
                header_written = true;
            }
        }
        std::vector<int16_t> buf(n);
        for (size_t i = 0; i < n; ++i) buf[i] = cv3_float_to_pcm16(pcm[i]);
        file.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n * 2));
        total_samples += static_cast<uint32_t>(n);
        return static_cast<bool>(file);
    }

    bool finalize() {
        if (!file.is_open()) return false; // 0 samples -> file was NEVER created (0 bytes!)
        if (!raw_pcm && header_written) {
            uint32_t data_bytes = total_samples * 2u;
            uint32_t riff_size  = 36u + data_bytes;
            file.seekp(4);
            file.write(reinterpret_cast<const char*>(&riff_size), 4);
            file.seekp(40);
            file.write(reinterpret_cast<const char*>(&data_bytes), 4);
        }
        file.flush();
        file.close();
        return true;
    }
};

// ============================================================================
// Unified RDNA 4 + RDNA 3 CosyVoice3 End-to-End Inference Engine
// Single Shared Scratch Slab across LLM -> Flow DiT -> HiFT Vocoder!
// ============================================================================
struct SynthesizeOptions {
    std::string text;
    std::string instruction;
    std::string mode = "auto"; // auto | zero_shot | instruct | cross_lingual
    float speed = 1.0f;
    uint32_t seed = 12345;
    bool stream = true;
    uint32_t chunk_tokens = 125;
    bool fade_in = true;
    bool split_text = true;
    bool fast_split = true;
    bool asmr_adapter = false;
    bool exact_cpu_rng = false; // false = zero-WDDM-sync GPU Ras (fast), true = std::mt19937 parity mode

    // Optional per-request sampling overrides (<=0 / NaN = use model default)
    float temperature = -1.0f;
    int   top_k = -1;
    float top_p = -1.0f;
    int   win_size = -1;
    float tau_r = -1.0f;
    float min_token_text_ratio = -1.0f;
    float max_token_text_ratio = -1.0f;
    size_t max_total_text_tokens = 0; // 0 = unlimited (CLI); HTTP sets 2048 to bound single-request latency!

    std::atomic<bool>* cancel = nullptr;
    std::function<void(const char* stage, const char* phase, uint64_t samples, uint64_t accepted, uint64_t kv_len)> on_progress = nullptr;
};

struct SynthesizeStats {
    double llm_ms = 0.0;
    double flow_ms = 0.0;
    double hift_ms = 0.0;
    double bwe_ms = 0.0;
    double total_ms = 0.0;
    double first_chunk_ms = 0.0;
    size_t llm_accepted_tokens = 0;
    size_t llm_emitted_tokens = 0;
    size_t total_samples = 0;
    int    stream_chunks = 0;
    float  max_seam_jump = 0.0f;
    bool   cancelled = false;
};

struct RdnaCosyVoiceEngine {
    Rcv3Model model;
    Rcv3Tokenizer tokenizer;
    rocblas_handle rb = nullptr;
    hipStream_t stream = nullptr;

    // Single Shared Scratch Slab reused sequentially by LLM, Flow DiT, and HiFT!
    void*  d_shared_scratch = nullptr;
    size_t shared_scratch_bytes = 0;
    size_t base_scratch_bytes = 0;
    int    base_llm_prefill = 1024;
    int    base_dit_mel     = 2048;
    int    base_hift_mel    = 1024;

    LlmEngine  llm;
    DitEngine  dit;
    HiftEngine hift;
    BweEngine  bwe;

    int output_sample_rate() const {
        return bwe.loaded ? bwe.model.hr_sr : model.cfg.sample_rate;
    }

    // Pre-tokenized instruction prefix & EOP id
    std::vector<int> prefix_toks;
    int eop_id = -1;

    // Runtime diagnostics & ASMR adapter state
    std::string gpu_name;
    double model_load_ms = 0.0;
    size_t init_vram_used_bytes = 0;
    int      asmr_state_code = 0; // 0=unloaded, 1=disabled, 2=enabled
    uint64_t asmr_generation = 0;
    size_t   asmr_bytes      = 0;

    void init(const std::string& rcv3_path,
              const std::string& voice_adapter_path = "",
              float voice_adapter_scale = 1.0f,
              int max_llm_seq = 4096) {
        auto t0 = std::chrono::steady_clock::now();
        hipDeviceProp_t prop{};
        HIP_CHECK(hipGetDeviceProperties(&prop, 0));
        gpu_name = prop.name;

        size_t free_before = 0, total_vram = 0;
        HIP_CHECK(hipMemGetInfo(&free_before, &total_vram));

        model.load(rcv3_path);
        tokenizer.load_from_blob(model.tok_blob, model.tok_blob_len);

        ROCBLAS_CHECK(rocblas_create_handle(&rb));
        HIP_CHECK(hipStreamCreate(&stream));

        // Compute single shared scratch slab size = max(LLM, DiT, HiFT) -> ZERO redundant scratch VRAM!
        size_t sz_llm  = LlmEngine::required_scratch_bytes(base_llm_prefill);
        size_t sz_dit  = DitEngine::required_scratch_bytes(base_dit_mel);
        size_t sz_hift = HiftEngine::required_scratch_bytes(base_hift_mel);
        shared_scratch_bytes = std::max({sz_llm, sz_dit, sz_hift});
        base_scratch_bytes = shared_scratch_bytes;
        HIP_CHECK(hipMalloc(&d_shared_scratch, shared_scratch_bytes));

        // Optional runtime voice overlay (cosyvoice3-voice-overlay-v1 .gguf) patched directly on GPU!
        if (!voice_adapter_path.empty()) {
            apply_voice_overlay_gpu(voice_adapter_path, voice_adapter_scale);
            model.voice_adapter_loaded = true;
        }

        llm.init(model, rb, stream, d_shared_scratch, max_llm_seq, 1024);
        dit.init(model, rb, stream, d_shared_scratch, 2048);
        hift.init(model, rb, stream, d_shared_scratch, 1024);

        prefix_toks = tokenizer.encode(model.cfg.instruction_prefix, true);
        auto eop_toks = tokenizer.encode("<|endofprompt|>", true);
        eop_id = eop_toks.empty() ? -1 : eop_toks[0];

        HIP_CHECK(hipDeviceSynchronize());
        size_t free_after = 0;
        HIP_CHECK(hipMemGetInfo(&free_after, &total_vram));
        init_vram_used_bytes = (free_before > free_after) ? (free_before - free_after) : 0;
        model_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    void apply_voice_overlay_gpu(const std::string& overlay_path, float user_scale) {
        auto ov = load_voice_overlay_gguf(overlay_path, user_scale);
        if (!d_shared_scratch || shared_scratch_bytes < 4096)
            throw std::runtime_error("voice overlay: engine scratch buffer not initialized");

        auto parse_strict_idx = [](const std::string& s, int max_n) -> int {
            if (s.empty() || s.size() > 6) return -1;
            int v = 0;
            for (char c : s) {
                if (c < '0' || c > '9') return -1;
                v = v * 10 + (c - '0');
            }
            return (v >= 0 && v < max_n) ? v : -1;
        };

        struct ResolvedTarget {
            std::string rcv_name;
            bool is_2d = false;
            int row_off = 0;
            int slice_rows = 0;
            int slice_cols = 1;
            Rcv3Tensor* tw = nullptr;
        };

        auto resolve_target = [&](const std::string& name) -> ResolvedTarget {
            ResolvedTarget rt{};
            const auto& cfg = model.cfg;
            if (name.rfind("layers.", 0) == 0) {
                size_t dot = name.find('.', 7);
                if (dot == std::string::npos)
                    throw std::runtime_error("voice overlay: malformed layer target: " + name);
                int layer = parse_strict_idx(name.substr(7, dot - 7), cfg.llm_layers);
                if (layer < 0)
                    throw std::runtime_error("voice overlay: out-of-range LLM layer target: " + name);
                std::string sub = name.substr(dot + 1);
                std::string lp = "llm.L" + std::to_string(layer);
                if      (sub == "self_attn.q_proj.weight") { rt = {lp + ".qkv.weight", true, 0, cfg.llm_dim, cfg.llm_dim, nullptr}; }
                else if (sub == "self_attn.k_proj.weight") { rt = {lp + ".qkv.weight", true, cfg.llm_dim, cfg.llm_kv_heads * cfg.llm_head_dim, cfg.llm_dim, nullptr}; }
                else if (sub == "self_attn.v_proj.weight") { rt = {lp + ".qkv.weight", true, cfg.llm_dim + cfg.llm_kv_heads * cfg.llm_head_dim, cfg.llm_kv_heads * cfg.llm_head_dim, cfg.llm_dim, nullptr}; }
                else if (sub == "self_attn.o_proj.weight") { rt = {lp + ".o.weight", true, 0, cfg.llm_dim, cfg.llm_dim, nullptr}; }
                else if (sub == "mlp.gate_proj.weight")    { rt = {lp + ".gate_up.weight", true, 0, cfg.llm_ffn, cfg.llm_dim, nullptr}; }
                else if (sub == "mlp.up_proj.weight")      { rt = {lp + ".gate_up.weight", true, cfg.llm_ffn, cfg.llm_ffn, cfg.llm_dim, nullptr}; }
                else if (sub == "mlp.down_proj.weight")    { rt = {lp + ".down.weight", true, 0, cfg.llm_dim, cfg.llm_ffn, nullptr}; }
                else if (sub == "self_attn.q_proj.bias")   { rt = {lp + ".qkv.bias", false, 0, cfg.llm_dim, 1, nullptr}; }
                else if (sub == "self_attn.k_proj.bias")   { rt = {lp + ".qkv.bias", false, cfg.llm_dim, cfg.llm_kv_heads * cfg.llm_head_dim, 1, nullptr}; }
                else if (sub == "self_attn.v_proj.bias")   { rt = {lp + ".qkv.bias", false, cfg.llm_dim + cfg.llm_kv_heads * cfg.llm_head_dim, cfg.llm_kv_heads * cfg.llm_head_dim, 1, nullptr}; }
                else if (sub == "input_layernorm.weight")  { rt = {lp + ".in_norm", false, 0, cfg.llm_dim, 1, nullptr}; }
                else if (sub == "post_attention_layernorm.weight") { rt = {lp + ".post_norm", false, 0, cfg.llm_dim, 1, nullptr}; }
                else throw std::runtime_error("voice overlay: unsupported LLM runtime target: " + name);
            } else if (name.rfind("decoder.estimator.transformer_blocks.", 0) == 0) {
                const size_t pfx_len = 37;
                size_t dot = name.find('.', pfx_len);
                if (dot == std::string::npos)
                    throw std::runtime_error("voice overlay: malformed DiT block target: " + name);
                int blk = parse_strict_idx(name.substr(pfx_len, dot - pfx_len), cfg.dit_depth);
                if (blk < 0)
                    throw std::runtime_error("voice overlay: out-of-range DiT block target: " + name);
                std::string sub = name.substr(dot + 1);
                std::string bp = "dit.B" + std::to_string(blk);
                if      (sub == "attn.to_q.weight")    { rt = {bp + ".qkv.weight", true, 0, cfg.dit_dim, cfg.dit_dim, nullptr}; }
                else if (sub == "attn.to_k.weight")    { rt = {bp + ".qkv.weight", true, cfg.dit_dim, cfg.dit_dim, cfg.dit_dim, nullptr}; }
                else if (sub == "attn.to_v.weight")    { rt = {bp + ".qkv.weight", true, cfg.dit_dim * 2, cfg.dit_dim, cfg.dit_dim, nullptr}; }
                else if (sub == "attn.to_q.bias")      { rt = {bp + ".qkv.bias", false, 0, cfg.dit_dim, 1, nullptr}; }
                else if (sub == "attn.to_k.bias")      { rt = {bp + ".qkv.bias", false, cfg.dit_dim, cfg.dit_dim, 1, nullptr}; }
                else if (sub == "attn.to_v.bias")      { rt = {bp + ".qkv.bias", false, cfg.dit_dim * 2, cfg.dit_dim, 1, nullptr}; }
                else if (sub == "attn.to_out.0.weight"){ rt = {bp + ".out.weight", true, 0, cfg.dit_dim, cfg.dit_dim, nullptr}; }
                else if (sub == "attn.to_out.0.bias")  { rt = {bp + ".out.bias", false, 0, cfg.dit_dim, 1, nullptr}; }
                else if (sub == "ff.ff.0.0.weight")    { rt = {bp + ".ff0.weight", true, 0, cfg.dit_ffn, cfg.dit_dim, nullptr}; }
                else if (sub == "ff.ff.0.0.bias")      { rt = {bp + ".ff0.bias", false, 0, cfg.dit_ffn, 1, nullptr}; }
                else if (sub == "ff.ff.2.weight")      { rt = {bp + ".ff2.weight", true, 0, cfg.dit_dim, cfg.dit_ffn, nullptr}; }
                else if (sub == "ff.ff.2.bias")        { rt = {bp + ".ff2.bias", false, 0, cfg.dit_dim, 1, nullptr}; }
                else throw std::runtime_error("voice overlay: unsupported DiT runtime target: " + name);
            } else if (name == "speech_embedding.weight") {
                rt = {"llm.speech_embedding.weight", true, 0, cfg.llm_speech_vocab, cfg.llm_dim, nullptr};
            } else if (name == "norm.weight") {
                rt = {"llm.norm.weight", false, 0, cfg.llm_dim, 1, nullptr};
            } else if (name == "llm_decoder.weight") {
                rt = {"llm.llm_decoder.weight", true, 0, cfg.llm_speech_vocab, cfg.llm_dim, nullptr};
            } else if (name == "input_embedding.weight") {
                rt = {"flow.input_embedding.weight", true, 0, 6561, cfg.mel_dim, nullptr};
            } else if (name == "spk_embed_affine_layer.weight") {
                rt = {"flow.spk_affine.weight", true, 0, cfg.mel_dim, 192, nullptr};
            } else if (name == "spk_embed_affine_layer.bias") {
                rt = {"flow.spk_affine.bias", false, 0, cfg.mel_dim, 1, nullptr};
            } else if (name == "decoder.estimator.input_embed.proj.weight") {
                rt = {"dit.input_proj.weight", true, 0, cfg.dit_dim, 320, nullptr};
            } else if (name == "decoder.estimator.input_embed.proj.bias") {
                rt = {"dit.input_proj.bias", false, 0, cfg.dit_dim, 1, nullptr};
            } else if (name == "decoder.estimator.proj_out.weight") {
                rt = {"dit.proj_out.weight", true, 0, cfg.mel_dim, cfg.dit_dim, nullptr};
            } else if (name == "decoder.estimator.proj_out.bias") {
                rt = {"dit.proj_out.bias", false, 0, cfg.mel_dim, 1, nullptr};
            } else {
                throw std::runtime_error("voice overlay: unsupported runtime target (use offline packer for pre-folded tensors): " + name);
            }

            rt.tw = &model.get_mut(rt.rcv_name);
            if (!rt.tw->vram_resident || !rt.tw->dev_ptr)
                throw std::runtime_error("voice overlay: target tensor is not VRAM-resident: " + name);
            if (rt.is_2d) {
                if (rt.tw->ndims != 2 || (uint64_t)(rt.row_off + rt.slice_rows) > rt.tw->ne[0] ||
                    (uint64_t)rt.slice_cols != rt.tw->ne[1])
                    throw std::runtime_error("voice overlay: base tensor shape mismatch for " + name);
            } else {
                if (rt.tw->ndims != 1 || (uint64_t)(rt.row_off + rt.slice_rows) > rt.tw->ne[0])
                    throw std::runtime_error("voice overlay: base 1D tensor shape mismatch for " + name);
            }
            return rt;
        };

        // Pass 1: Strict all-or-nothing validation BEFORE mutating any GPU weights!
        std::vector<ResolvedTarget> targets;
        targets.reserve(ov.edits.size());
        const size_t scratch_avail = shared_scratch_bytes - 256;

        for (const auto& ed : ov.edits) {
            ResolvedTarget rt = resolve_target(ed.target_name);
            if (ed.is_replacement) {
                size_t exp_elems = (size_t)rt.slice_rows * (size_t)rt.slice_cols;
                if (ed.rep.size() != exp_elems)
                    throw std::runtime_error("voice overlay: replacement element count mismatch for " + ed.target_name);
                if (rt.is_2d) {
                    if (ed.rep_ndims != 2 || ed.rep_ne[0] != (uint64_t)rt.slice_cols || ed.rep_ne[1] != (uint64_t)rt.slice_rows)
                        throw std::runtime_error("voice overlay: replacement 2D shape mismatch for " + ed.target_name);
                } else {
                    if (ed.rep_ndims != 1 || ed.rep_ne[0] != (uint64_t)rt.slice_rows)
                        throw std::runtime_error("voice overlay: replacement 1D shape mismatch for " + ed.target_name);
                }
                if (rt.tw->dtype == RCV3_DTYPE_F16) {
                    for (float v : ed.rep) {
                        if (!std::isfinite(v) || std::fabs(v) > 65504.0f)
                            throw std::runtime_error("voice overlay: FP16 overflow in replacement for " + ed.target_name);
                    }
                } else if (rt.tw->dtype == RCV3_DTYPE_Q8I_G64) {
                    if ((rt.row_off % 32) != 0 || (rt.slice_rows % 32) != 0 || (rt.slice_cols % 64) != 0)
                        throw std::runtime_error("voice overlay: unaligned Q8I replacement slice for " + ed.target_name);
                    if (ed.rep.size() * sizeof(float) > scratch_avail)
                        throw std::runtime_error("voice overlay: replacement exceeds scratch capacity for " + ed.target_name);
                }
            } else {
                if (!rt.is_2d)
                    throw std::runtime_error("voice overlay: LoRA edit cannot target 1D tensor: " + ed.target_name);
                if (ed.out_dim != rt.slice_rows || ed.in_dim != rt.slice_cols || ed.rank <= 0)
                    throw std::runtime_error("voice overlay: LoRA shape mismatch for " + ed.target_name);
                if (rt.tw->dtype == RCV3_DTYPE_Q8I_G64 &&
                    ((rt.row_off % 32) != 0 || (rt.slice_rows % 32) != 0 || (rt.slice_cols % 64) != 0))
                    throw std::runtime_error("voice overlay: unaligned Q8I LoRA slice for " + ed.target_name);
                size_t a_aligned = ((ed.a.size() + 63ull) & ~63ull) * sizeof(float);
                size_t b_bytes   = ed.b.size() * sizeof(float);
                if (a_aligned + b_bytes > scratch_avail)
                    throw std::runtime_error("voice overlay: LoRA factors exceed scratch capacity for " + ed.target_name);
            }
            targets.push_back(std::move(rt));
        }

        // Pass 2: Apply all validated edits on GPU
        HIP_CHECK(hipStreamSynchronize(stream));
        int* d_err_flag = reinterpret_cast<int*>(d_shared_scratch);
        float* d_work   = reinterpret_cast<float*>(static_cast<uint8_t*>(d_shared_scratch) + 256);
        HIP_CHECK(hipMemsetAsync(d_err_flag, 0, sizeof(int), stream));

        for (size_t i = 0; i < ov.edits.size(); ++i) {
            const auto& ed = ov.edits[i];
            const auto& rt = targets[i];
            auto& tw = *rt.tw;

            if (ed.is_replacement) {
                if (tw.dtype == RCV3_DTYPE_F32) {
                    float* dst = reinterpret_cast<float*>(tw.dev_ptr) + (size_t)rt.row_off * rt.slice_cols;
                    HIP_CHECK(hipMemcpyAsync(dst, ed.rep.data(), ed.rep.size() * sizeof(float), hipMemcpyHostToDevice, stream));
                } else if (tw.dtype == RCV3_DTYPE_F16) {
                    std::vector<__half> hbuf(ed.rep.size());
                    for (size_t k = 0; k < ed.rep.size(); ++k) hbuf[k] = __float2half_rn(ed.rep[k]);
                    __half* dst = reinterpret_cast<__half*>(tw.dev_ptr) + (size_t)rt.row_off * rt.slice_cols;
                    HIP_CHECK(hipMemcpyAsync(dst, hbuf.data(), hbuf.size() * sizeof(__half), hipMemcpyHostToDevice, stream));
                    HIP_CHECK(hipStreamSynchronize(stream));
                } else if (tw.dtype == RCV3_DTYPE_Q8I_G64) {
                    HIP_CHECK(hipMemcpyAsync(d_work, ed.rep.data(), ed.rep.size() * sizeof(float), hipMemcpyHostToDevice, stream));
                    int n_tiles = rt.slice_rows >> 5;
                    int n_kg    = rt.slice_cols >> 6;
                    dim3 gr(n_tiles, n_kg);
                    replace_voice_overlay_q8i_kernel<<<gr, 32, 0, stream>>>(
                        reinterpret_cast<uint32_t*>(tw.dev_ptr), d_work, d_err_flag,
                        rt.row_off >> 5, n_kg, rt.slice_cols);
                }
            } else {
                size_t a_bytes = ed.a.size() * sizeof(float);
                size_t b_bytes = ed.b.size() * sizeof(float);
                float* d_A = d_work;
                float* d_B = d_work + ((ed.a.size() + 63ull) & ~63ull);
                HIP_CHECK(hipMemcpyAsync(d_A, ed.a.data(), a_bytes, hipMemcpyHostToDevice, stream));
                HIP_CHECK(hipMemcpyAsync(d_B, ed.b.data(), b_bytes, hipMemcpyHostToDevice, stream));

                if (tw.dtype == RCV3_DTYPE_F16) {
                    size_t tot = (size_t)ed.out_dim * ed.in_dim;
                    apply_voice_overlay_f16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                        reinterpret_cast<__half*>(tw.dev_ptr), d_A, d_B, d_err_flag,
                        ed.scale, rt.row_off, ed.out_dim, ed.in_dim, ed.rank);
                } else if (tw.dtype == RCV3_DTYPE_F32) {
                    size_t tot = (size_t)ed.out_dim * ed.in_dim;
                    apply_voice_overlay_f32_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                        reinterpret_cast<float*>(tw.dev_ptr), d_A, d_B, d_err_flag,
                        ed.scale, rt.row_off, ed.out_dim, ed.in_dim, ed.rank);
                } else if (tw.dtype == RCV3_DTYPE_Q8I_G64) {
                    int n_tiles = ed.out_dim >> 5;
                    int n_kg    = ed.in_dim  >> 6;
                    dim3 gr(n_tiles, n_kg);
                    apply_voice_overlay_q8i_kernel<<<gr, 32, 0, stream>>>(
                        reinterpret_cast<uint32_t*>(tw.dev_ptr), d_A, d_B, d_err_flag,
                        ed.scale, rt.row_off >> 5, n_kg, ed.in_dim, ed.rank);
                }
            }
            HIP_CHECK_KERNEL();
        }
        HIP_CHECK(hipStreamSynchronize(stream));

        int h_err = 0;
        HIP_CHECK(hipMemcpy(&h_err, d_err_flag, sizeof(int), hipMemcpyDeviceToHost));
        if (h_err != 0)
            throw std::runtime_error("voice overlay: non-finite or FP16 overflow produced during GPU merge");

        // Keep CPU-read tensors (specifically llm.speech_embedding.weight used in LLM prefill) in sync with GPU!
        for (const auto& rt : targets) {
            if (rt.rcv_name == "llm.speech_embedding.weight") {
                auto& tw = *rt.tw;
                auto& hcopy = model.patched_host_copies[rt.rcv_name];
                hcopy.resize(static_cast<size_t>(tw.nbytes));
                HIP_CHECK(hipMemcpy(hcopy.data(), tw.dev_ptr, hcopy.size(), hipMemcpyDeviceToHost));
                tw.host_ptr = hcopy.data();
                break;
            }
        }
        if (llm.model != nullptr) llm.invalidate_graph();
        if (dit.model != nullptr) dit.invalidate_graphs();
    }

    void load_asmr_lora(const std::string& path) {
        llm.load_asmr_lora(path);
        asmr_state_code = 1; // loaded, disabled (generation increments only on enable/disable transition)
        asmr_bytes = 270336 * sizeof(float);
    }

    void set_asmr_enabled(bool en) {
        if (en && asmr_state_code == 0)
            throw std::runtime_error("ASMR LoRA not loaded");
        if (asmr_state_code != 0) {
            bool prev = (asmr_state_code == 2);
            llm.set_asmr_enabled(en);
            asmr_state_code = en ? 2 : 1;
            if (prev != en) ++asmr_generation;
        }
    }

    void ensure_scratch_capacity(int need_prefill, int need_dit_mel, int need_hift_mel) {
        // Hard safety ceiling (~340s single chunk) prevents extreme speed (e.g. 1e-4) DoS / WDDM thrashing!
        static constexpr int MAX_SCRATCH_MEL = 16384;
        if (need_dit_mel > MAX_SCRATCH_MEL || need_hift_mel > MAX_SCRATCH_MEL) {
            throw HipRuntimeError(hipErrorOutOfMemory,
                "[HIP ERROR] requested synthesis scratch frames exceed safe limit [out of memory]");
        }

        int new_prefill  = llm.max_prefill;
        int new_dit_max  = dit.max_mel;
        int new_hift_max = hift.max_mel;
        bool prefill_grew = false, dit_grew = false, hift_grew = false;

        if (need_prefill > llm.max_prefill) {
            if (need_prefill > llm.max_seq) {
                throw Cv3EngineError(
                    Cv3ErrorKind::ContextLengthExceeded, 400, "invalid_request_error", "input", "context_length_exceeded",
                    "Prefill sequence exceeds LLM capacity.",
                    "prefill=" + std::to_string(need_prefill) + " max_seq=" + std::to_string(llm.max_seq));
            }
            new_prefill = std::min(llm.max_seq, (need_prefill + 255) & ~255);
            prefill_grew = true;
        }
        if (need_dit_mel > dit.max_mel) {
            new_dit_max = (need_dit_mel + 255) & ~255;
            dit_grew = true;
        }
        if (need_hift_mel > hift.max_mel) {
            new_hift_max = (need_hift_mel + 255) & ~255;
            hift_grew = true;
        }
        if (!prefill_grew && !dit_grew && !hift_grew && d_shared_scratch != nullptr) return;

        size_t sz_llm  = LlmEngine::required_scratch_bytes(new_prefill);
        size_t sz_dit  = DitEngine::required_scratch_bytes(new_dit_max);
        size_t sz_hift = HiftEngine::required_scratch_bytes(new_hift_max);
        size_t sz_bwe  = bwe.loaded ? BweEngine::required_scratch_bytes() : 0;
        size_t new_sz  = std::max({sz_llm, sz_dit, sz_hift, sz_bwe});

        if (new_sz > shared_scratch_bytes || d_shared_scratch == nullptr) {
            // Pre-check against BOTH total VRAM and actual free VRAM (with WDDM headroom) so
            // Windows WDDM never quietly demotes d_shared_scratch into slow PCIe Shared System RAM!
            size_t free_vram = 0, total_vram = 0;
            if (hipMemGetInfo(&free_vram, &total_vram) == hipSuccess && total_vram > 0) {
                constexpr size_t WDDM_HEADROOM = 512ULL * 1024 * 1024;
                size_t avail_after_free = free_vram + shared_scratch_bytes;
                size_t safe_budget = (avail_after_free > WDDM_HEADROOM) ? (avail_after_free - WDDM_HEADROOM) : 0;
                if (new_sz > (total_vram / 2) || new_sz > safe_budget) {
                    throw HipRuntimeError(hipErrorOutOfMemory,
                        "[HIP ERROR] requested scratch exceeds safe GPU VRAM budget [out of memory]");
                }
            }

            // Exception-safe atomic swap: try allocating BEFORE freeing old slab; if we must free first
            // and the retry still OOMs, immediately restore old_sz so sub-engines NEVER hold dangling pointers!
            void* new_slab = nullptr;
            hipError_t merr = hipMalloc(&new_slab, new_sz);
            if (merr == hipSuccess) {
                HIP_CHECK(hipStreamSynchronize(stream));
                llm.invalidate_graph();
                dit.invalidate_graphs();
                if (d_shared_scratch) (void)hipFree(d_shared_scratch);
            } else {
                const size_t old_sz = shared_scratch_bytes;
                const int old_prefill = llm.max_prefill, old_dit = dit.max_mel, old_hift = hift.max_mel;
                HIP_CHECK(hipStreamSynchronize(stream));
                llm.invalidate_graph();
                dit.invalidate_graphs();
                if (d_shared_scratch) {
                    (void)hipFree(d_shared_scratch);
                    d_shared_scratch = nullptr;
                    shared_scratch_bytes = 0;
                }
                merr = hipMalloc(&new_slab, new_sz);
                if (merr != hipSuccess) {
                    void* restored = nullptr;
                    if (old_sz > 0 && hipMalloc(&restored, old_sz) == hipSuccess) {
                        d_shared_scratch = restored;
                        shared_scratch_bytes = old_sz;
                        llm.bind_scratch(d_shared_scratch, old_prefill);
                        dit.bind_scratch(d_shared_scratch, old_dit);
                        hift.bind_scratch(d_shared_scratch, old_hift);
                        if (bwe.loaded) bwe.bind_scratch(d_shared_scratch);
                    }
                    throw HipRuntimeError(merr, merr == hipErrorOutOfMemory
                        ? "[HIP ERROR] out of memory growing shared scratch"
                        : "[HIP ERROR] hipMalloc failed growing shared scratch");
                }
            }
            d_shared_scratch = new_slab;
            shared_scratch_bytes = new_sz;
            llm.bind_scratch(d_shared_scratch, new_prefill);
            dit.bind_scratch(d_shared_scratch, new_dit_max);
            hift.bind_scratch(d_shared_scratch, new_hift_max);
            if (bwe.loaded) bwe.bind_scratch(d_shared_scratch);
        } else {
            if (prefill_grew) llm.bind_scratch(d_shared_scratch, new_prefill);
            if (dit_grew)     dit.bind_scratch(d_shared_scratch, new_dit_max);
            if (hift_grew)    hift.bind_scratch(d_shared_scratch, new_hift_max);
        }
    }

    // Reclaim temporary high-water scratch VRAM & reset component bindings back to baseline after oversized requests!
    void shrink_scratch_to_base() {
        bwe.release_temp_wav();
        if (base_scratch_bytes == 0 || !d_shared_scratch) return;
        if (shared_scratch_bytes <= base_scratch_bytes) {
            if (llm.max_prefill != base_llm_prefill || dit.max_mel != base_dit_mel || hift.max_mel != base_hift_mel) {
                (void)hipStreamSynchronize(stream);
                llm.bind_scratch(d_shared_scratch, base_llm_prefill);
                dit.bind_scratch(d_shared_scratch, base_dit_mel);
                hift.bind_scratch(d_shared_scratch, base_hift_mel);
                if (bwe.loaded) bwe.bind_scratch(d_shared_scratch);
            }
            return;
        }
        (void)hipStreamSynchronize(stream);
        llm.invalidate_graph();
        dit.invalidate_graphs();
        (void)hipFree(d_shared_scratch);
        d_shared_scratch = nullptr;
        shared_scratch_bytes = 0;
        void* base_slab = nullptr;
        if (hipMalloc(&base_slab, base_scratch_bytes) == hipSuccess) {
            d_shared_scratch = base_slab;
            shared_scratch_bytes = base_scratch_bytes;
            llm.bind_scratch(d_shared_scratch, base_llm_prefill);
            dit.bind_scratch(d_shared_scratch, base_dit_mel);
            hift.bind_scratch(d_shared_scratch, base_hift_mel);
            if (bwe.loaded) bwe.bind_scratch(d_shared_scratch);
        } else {
            // Reset capacities so the next request cleanly re-allocates & rebinds instead of using freed pointers
            llm.max_prefill = 0;
            dit.max_mel = 0;
            hift.max_mel = 0;
        }
    }

    void ensure_hift_capacity(int needed_mel) {
        ensure_scratch_capacity(0, 0, needed_mel);
    }

    void init_bwe(const std::string& rbwe_path, bool lossless_low_band = true) {
        if (rbwe_path.empty()) return;
        size_t need_bwe = BweEngine::required_scratch_bytes();
        if (need_bwe > shared_scratch_bytes || d_shared_scratch == nullptr) {
            void* new_slab = nullptr;
            hipError_t merr = hipMalloc(&new_slab, need_bwe);
            if (merr == hipSuccess) {
                HIP_CHECK(hipStreamSynchronize(stream));
                llm.invalidate_graph();
                dit.invalidate_graphs();
                if (d_shared_scratch) (void)hipFree(d_shared_scratch);
            } else {
                const size_t old_sz = shared_scratch_bytes;
                HIP_CHECK(hipStreamSynchronize(stream));
                llm.invalidate_graph();
                dit.invalidate_graphs();
                if (d_shared_scratch) {
                    (void)hipFree(d_shared_scratch);
                    d_shared_scratch = nullptr;
                    shared_scratch_bytes = 0;
                }
                merr = hipMalloc(&new_slab, need_bwe);
                if (merr != hipSuccess) {
                    void* restored = nullptr;
                    if (old_sz > 0 && hipMalloc(&restored, old_sz) == hipSuccess) {
                        d_shared_scratch = restored;
                        shared_scratch_bytes = old_sz;
                        llm.bind_scratch(d_shared_scratch, llm.max_prefill);
                        dit.bind_scratch(d_shared_scratch, dit.max_mel);
                        hift.bind_scratch(d_shared_scratch, hift.max_mel);
                    }
                    throw HipRuntimeError(merr, merr == hipErrorOutOfMemory
                        ? "[HIP ERROR] out of memory growing scratch for BWE"
                        : "[HIP ERROR] hipMalloc failed growing scratch for BWE");
                }
            }
            d_shared_scratch = new_slab;
            shared_scratch_bytes = need_bwe;
            llm.bind_scratch(d_shared_scratch, llm.max_prefill);
            dit.bind_scratch(d_shared_scratch, dit.max_mel);
            hift.bind_scratch(d_shared_scratch, hift.max_mel);
        }
        base_scratch_bytes = std::max(base_scratch_bytes, shared_scratch_bytes);
        bwe.lossless_low = lossless_low_band;
        bwe.init(rbwe_path, rb, stream, d_shared_scratch);
    }

    // Build deterministic Gaussian noise pool (matches cosyvoice.cpp strict_seed noise pool, cancel-aware!)
    static bool generate_gaussian_noise(uint32_t seed, size_t n, std::vector<float>& out, uint32_t salt,
                                        std::atomic<bool>* cancel = nullptr) {
        std::mt19937 rng(seed ^ salt);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            if (cancel && (i & 65535u) == 0 && cancel->load(std::memory_order_acquire))
                return false;
            out[i] = dist(rng);
        }
        return true;
    }

    static void generate_hift_rand_ini(uint32_t seed, std::array<float, 9>& out) {
        std::mt19937 rng(seed ^ 0x51A7E213u);
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        out[0] = 0.0f; // fundamental harmonic initial phase is always 0 in SineGen2!
        for (int k = 1; k < 9; ++k) out[k] = dist(rng);
    }

    enum Cv3ScriptFamily : int {
        CV3_SCRIPT_UNKNOWN = 0,
        CV3_SCRIPT_JA      = 1,
        CV3_SCRIPT_KO      = 2,
        CV3_SCRIPT_ZH      = 3,
        CV3_SCRIPT_LATIN   = 4
    };

    static Cv3ScriptFamily detect_script_family(const std::string& s) {
        bool has_kana = false, has_hangul = false, has_han = false, has_latin = false;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(s.data());
        const size_t n = s.size();
        size_t i = 0;
        while (i < n) {
            // Skip bracketed vocal tags like [laughter]/[breath] and <|...|> markers
            if (p[i] == '[') {
                size_t j = i + 1;
                while (j < n && ((p[j] >= 'a' && p[j] <= 'z') || (p[j] >= 'A' && p[j] <= 'Z') || p[j] == '_' || p[j] == '-')) ++j;
                if (j > i + 1 && j < n && p[j] == ']') { i = j + 1; continue; }
            }
            if (p[i] == '<' && i + 1 < n && p[i + 1] == '|') {
                size_t j = s.find("|>", i + 2);
                if (j != std::string::npos) { i = j + 2; continue; }
            }
            uint32_t cp = 0;
            if (!cv3_decode_utf8_scalar(p, n, i, cp)) return CV3_SCRIPT_UNKNOWN;

            // Strict script-bearing letter ranges (exclude punctuation/prolonged marks '・' U+30FB, 'ー' U+30FC, 'ｰ' U+FF70, '×', '÷'!)
            if ((cp >= 0x3041 && cp <= 0x3096) || (cp >= 0x30A1 && cp <= 0x30FA) ||
                (cp >= 0xFF66 && cp <= 0xFF9D && cp != 0xFF70)) {
                has_kana = true;
            } else if ((cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3131 && cp <= 0x318E)) {
                has_hangul = true;
            } else if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
                       (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x20000 && cp <= 0x2EE5F)) {
                has_han = true;
            } else if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') ||
                       (cp >= 0x00C0 && cp <= 0x024F && cp != 0x00D7 && cp != 0x00F7)) {
                has_latin = true;
            }
        }
        if (has_kana)   return CV3_SCRIPT_JA;
        if (has_hangul) return CV3_SCRIPT_KO;
        if (has_han)    return CV3_SCRIPT_ZH;
        if (has_latin)  return CV3_SCRIPT_LATIN;
        return CV3_SCRIPT_UNKNOWN;
    }

    Cv3InferenceMode resolve_mode(const std::string& mode_str, const std::string& inst,
                                  const PromptSpeechData& prompt, const std::string& clean_text = "") const {
        if (mode_str == "instruct")      return CV3_MODE_INSTRUCT;
        if (mode_str == "zero_shot")     return CV3_MODE_ZERO_SHOT;
        if (mode_str == "cross_lingual") return CV3_MODE_CROSS_LINGUAL;
        if (!inst.empty())               return CV3_MODE_INSTRUCT;
        if (prompt.text.empty())         return CV3_MODE_CROSS_LINGUAL;
        if (cv3_is_corrupted_prompt_text(prompt.text)) {
            return CV3_MODE_CROSS_LINGUAL; // Avoid poisoning LLM with corrupted/mojibake prompt transcript
        }
        if (!clean_text.empty()) {
            Cv3ScriptFamily ps = detect_script_family(prompt.text);
            Cv3ScriptFamily ts = detect_script_family(clean_text);
            if (ps != CV3_SCRIPT_UNKNOWN && ts != CV3_SCRIPT_UNKNOWN && ps != ts) {
                return CV3_MODE_CROSS_LINGUAL; // Cross-language prompt vs input -> official cross_lingual mode
            }
        }
        return CV3_MODE_ZERO_SHOT;
    }

    // Synthesize a single text-token chunk with full streaming (ct=125, ditkv0, cosine crossfade, FP32 HiFT)!
    bool synthesize_token_chunk(
            const PromptSpeechData& prompt,
            const std::vector<int>& prompt_text_toks,
            const std::vector<int>& text_toks,
            const std::vector<int>& prompt_speech_toks,
            Cv3InferenceMode mode,
            const SynthesizeOptions& opts,
            uint32_t chunk_seed,
            bool& first_pcm_emitted,
            uint32_t& fade_processed,
            const std::function<bool(const float*, size_t)>& pcm_cb,
            SynthesizeStats& stats,
            std::chrono::steady_clock::time_point t_start) {

        const uint32_t sr = static_cast<uint32_t>(output_sample_rate());
        const uint32_t fade_samples = opts.fade_in
            ? static_cast<uint32_t>(std::ceil(static_cast<double>(sr) * 0.02))
            : 0u;
        const size_t ct = (opts.stream && opts.chunk_tokens > 0) ? opts.chunk_tokens : 1000000ull;

        std::array<float, 9> rand_ini{};
        generate_hift_rand_ini(chunk_seed, rand_ini);
        std::vector<float> flow_noise_pool;
        std::vector<float> hift_noise_pool;

        // Streaming state (Sacred Invariant #5: ditkv0 + emitted_mel_frames lock + cosine crossfade + full-mel HiFT!)
        // RAII guard ensures flow_cache & emitted_mel_frames NEVER leak across cancelled/failed calls!
        dit.reset_stream_state();
        struct DitResetGuard { DitEngine* d; ~DitResetGuard() { d->reset_stream_state(); } } dit_guard{&dit};

        size_t wav_offset = 0;
        size_t next_trigger = ct;
        float prev_tail_sample = 0.0f;
        bool has_prev_chunk = false;
        bool cb_ok = true;

        auto render_vocoder_step = [&](const std::vector<int>& emitted_so_far, bool is_final) {
            if (!cb_ok || emitted_so_far.empty()) return;
            if (opts.cancel && opts.cancel->load(std::memory_order_acquire)) {
                stats.cancelled = true; cb_ok = false; return;
            }

            // 1. Flow Matching DiT (ditkv0 bidirectional + built-in emitted_mel_frames lock & cosine crossfade!)
            // Size BOTH scratch and noise pool from the exact token-derived T_mel (and >= prompt.mel_len1, T_tok)!
            const size_t total_toks = prompt.tokens.size() + emitted_so_far.size();
            const size_t tok_mel_T  = total_toks * static_cast<size_t>(model.cfg.token_mel_ratio);
            const size_t total_T    = std::max<size_t>(static_cast<size_t>(prompt.mel_len1) + emitted_so_far.size() * static_cast<size_t>(model.cfg.token_mel_ratio), tok_mel_T);
            ensure_scratch_capacity(0, static_cast<int>(std::max<size_t>(total_T, total_toks)), 0);
            if (flow_noise_pool.size() < total_T * 80) {
                if (!generate_gaussian_noise(chunk_seed, std::max<size_t>(total_T, 1024) * 80, flow_noise_pool, 0xF10B2025u, opts.cancel)) {
                    stats.cancelled = true; cb_ok = false; return;
                }
            }

            auto tf0 = std::chrono::steady_clock::now();
            auto full_mel = dit.synthesize_mel(emitted_so_far, prompt, flow_noise_pool.data(), flow_noise_pool.size(), opts.stream, is_final, opts.cancel);
            stats.flow_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
            if (opts.cancel && opts.cancel->load(std::memory_order_acquire)) {
                stats.cancelled = true; cb_ok = false; return;
            }
            size_t total_frames = full_mel.size() / 80;
            if (total_frames == 0) return;

            // 2. Sacred Invariant #6: 100% Native FP32 HiFT with O(K) streaming skip_mel + bounded scratch!
            // Chunked overlap-discard runs automatically inside baseline scratch (~281 MB) whenever
            // T_mel_scaled > hift.max_mel or streaming skips already-emitted prefix -> ZERO VRAM bloat & O(K) work!
            double scaled_d = (opts.speed != 1.0f) ? (static_cast<double>(total_frames) / static_cast<double>(opts.speed)) : static_cast<double>(total_frames);
            if (!std::isfinite(scaled_d) || scaled_d > 16384.0) {
                throw HipRuntimeError(hipErrorOutOfMemory,
                    "[HIP ERROR] HiFT speed-scaled frame count exceeds safe VRAM budget [out of memory]");
            }
            int T_mel_scaled = static_cast<int>(scaled_d);
            if (T_mel_scaled <= 0) return;
            size_t need_hift_noise = (size_t)(T_mel_scaled + 16) * (size_t)model.cfg.scale_factor * 9;
            if (hift_noise_pool.size() < need_hift_noise) {
                if (!generate_gaussian_noise(chunk_seed, need_hift_noise, hift_noise_pool, 0x41F79070u, opts.cancel)) {
                    stats.cancelled = true; cb_ok = false; return;
                }
            }

            const size_t out_mul = bwe.loaded ? 2ull : 1ull;
            const size_t wav24_need = wav_offset / out_mul;
            const size_t bwe_pad24 = bwe.loaded ? 2560ull : 0ull; // 5120 @ 48kHz = 64 STFT frames > 27-frame RF + 16 Kaiser taps
            const size_t hift_start24 = (wav24_need > bwe_pad24) ? (wav24_need - bwe_pad24) : 0ull;
            const int req_skip_mel = (opts.stream && wav_offset > 0)
                ? static_cast<int>(hift_start24 / static_cast<size_t>(model.cfg.scale_factor))
                : 0;
            const int eff_skip_mel = (req_skip_mel >= 128) ? req_skip_mel : 0;

            size_t hift_base24 = 0;
            auto th0 = std::chrono::steady_clock::now();
            auto pcm_win = hift.synthesize_pcm(
                full_mel.data(), static_cast<int>(total_frames), opts.speed,
                rand_ini.data(), hift_noise_pool.data(), is_final, nullptr, nullptr, opts.cancel,
                eff_skip_mel, &hift_base24);
            stats.hift_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
            if (opts.cancel && opts.cancel->load(std::memory_order_acquire)) {
                stats.cancelled = true; cb_ok = false; return;
            }

            // 2b. Optional Native RDNA-HIP AP-BWE 24kHz -> 48kHz Neural Bandwidth Extension (O(K) tail slice!)
            size_t pcm_base_out = hift_base24;
            if (bwe.loaded && !pcm_win.empty()) {
                size_t slice24_local = (opts.stream && hift_start24 > hift_base24) ? (hift_start24 - hift_base24) : 0ull;
                if (slice24_local < pcm_win.size()) {
                    size_t bwe_base24 = hift_base24 + slice24_local;
                    auto tb0 = std::chrono::steady_clock::now();
                    pcm_win = bwe.process_24k_to_48k(pcm_win.data() + slice24_local, pcm_win.size() - slice24_local, opts.cancel);
                    stats.bwe_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
                    if (opts.cancel && opts.cancel->load(std::memory_order_acquire)) {
                        stats.cancelled = true; cb_ok = false; return;
                    }
                    pcm_base_out = bwe_base24 * 2ull;
                } else {
                    pcm_win.clear();
                    pcm_base_out = wav_offset;
                }
            }

            // 3. Crop already-emitted prefix, retain 53ms BWE right-context tail on non-final chunks,
            //    apply 20ms fade-in, and measure seam continuity!
            size_t total_out_end = pcm_base_out + pcm_win.size();
            if (bwe.loaded && opts.stream && !is_final) {
                constexpr size_t BWE_RIGHT_HOLDBACK_48K = 2560ull; // 32 STFT frames @ hop 80 (53.3ms) > 27-frame RF
                total_out_end = (total_out_end > BWE_RIGHT_HOLDBACK_48K) ? (total_out_end - BWE_RIGHT_HOLDBACK_48K) : 0ull;
            }
            if (wav_offset < total_out_end) {
                size_t local_off = (wav_offset > pcm_base_out) ? (wav_offset - pcm_base_out) : 0ull;
                float* new_ptr = pcm_win.data() + local_off;
                size_t new_len = total_out_end - wav_offset;

                if (fade_processed < fade_samples) {
                    uint32_t fl = static_cast<uint32_t>(std::min<size_t>(fade_samples - fade_processed, new_len));
                    for (uint32_t i = 0; i < fl; ++i) {
                        float ramp = static_cast<float>(fade_processed + i + 1) / static_cast<float>(fade_samples + 1);
                        new_ptr[i] *= ramp;
                    }
                    fade_processed += fl;
                }

                if (has_prev_chunk && new_len > 0) {
                    float jump = std::fabs(new_ptr[0] - prev_tail_sample);
                    stats.max_seam_jump = std::max(stats.max_seam_jump, jump);
                }
                if (new_len > 0) {
                    prev_tail_sample = new_ptr[new_len - 1];
                    has_prev_chunk = true;
                }

                if (!first_pcm_emitted && new_len > 0) {
                    stats.first_chunk_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                    first_pcm_emitted = true;
                }
                wav_offset += new_len;
                uint32_t out_scale = bwe.loaded ? (uint32_t)(model.cfg.scale_factor * 2) : (uint32_t)model.cfg.scale_factor;
                dit.emitted_mel_frames = static_cast<uint32_t>(std::lround(
                    (static_cast<double>(wav_offset) / static_cast<double>(out_scale)) * static_cast<double>(opts.speed)));
                stats.total_samples += new_len;
                stats.stream_chunks += 1;

                if (!pcm_cb(new_ptr, new_len)) {
                    cb_ok = false;
                }
            }
        };

        // Ensure prefill scratch capacity before entering LLM!
        const int need_prefill = 1 + static_cast<int>(prompt_text_toks.size()) + static_cast<int>(text_toks.size()) +
                                 1 + static_cast<int>(prompt_speech_toks.size());
        ensure_scratch_capacity(need_prefill, 0, 0);

        // Run Speech LLM: zero-WDDM-sync GPU-Ras fast path for top_k<=64, exact CPU partial_sort path for exact_cpu_rng or top_k>64!
        if (opts.on_progress) opts.on_progress("compute_begin", "llm", 0, 0, 0);
        const size_t base_acc_toks  = stats.llm_accepted_tokens;
        const size_t base_emit_toks = stats.llm_emitted_tokens;
        auto tl0 = std::chrono::steady_clock::now();
        bool llm_timer_active = true;
        struct LlmTimerGuard {
            double& llm_ms;
            std::chrono::steady_clock::time_point& t0;
            bool& active;
            ~LlmTimerGuard() {
                if (active) llm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        } llm_timer_guard{stats.llm_ms, tl0, llm_timer_active};
        LlmEngine::GenerateResult llm_res;

        if (!opts.exact_cpu_rng && model.cfg.top_k <= 64) {
            auto on_batch = [&](const std::vector<int>& emitted_so_far, size_t accepted_cnt, bool eos_reached) -> bool {
                stats.llm_accepted_tokens = base_acc_toks + accepted_cnt;
                stats.llm_emitted_tokens  = base_emit_toks + emitted_so_far.size();
                if (opts.cancel && opts.cancel->load(std::memory_order_acquire)) {
                    stats.cancelled = true; cb_ok = false; return false;
                }
                if (opts.on_progress) opts.on_progress("sampling", "decode", accepted_cnt, emitted_so_far.size(), (uint64_t)llm.cur_kv_len);
                if (!eos_reached && opts.stream && emitted_so_far.size() >= next_trigger) {
                    // Pause LLM timer while Flow+HiFT runs on shared scratch slab!
                    auto t_pause = std::chrono::steady_clock::now();
                    stats.llm_ms += std::chrono::duration<double, std::milli>(t_pause - tl0).count();
                    llm_timer_active = false;
                    render_vocoder_step(emitted_so_far, false);
                    next_trigger = emitted_so_far.size() + ct;
                    tl0 = std::chrono::steady_clock::now();
                    llm_timer_active = true;
                }
                return cb_ok;
            };
            llm_res = llm.generate_fast(
                prompt_text_toks, text_toks, prompt_speech_toks,
                mode, prefix_toks, eop_id, chunk_seed, -1, 16, on_batch, opts.cancel);
            stats.llm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
            llm_timer_active = false;
        } else {
            auto on_step = [&](uint64_t samples_cnt, uint64_t emitted_cnt, uint64_t kv_len) {
                stats.llm_accepted_tokens = base_acc_toks + static_cast<size_t>(samples_cnt);
                stats.llm_emitted_tokens  = base_emit_toks + static_cast<size_t>(emitted_cnt);
                if (opts.on_progress) opts.on_progress("sampling", "decode", samples_cnt, emitted_cnt, kv_len);
            };
            llm_res = llm.generate(
                prompt_text_toks, text_toks, prompt_speech_toks,
                mode, prefix_toks, eop_id, chunk_seed, -1, opts.cancel, on_step);
            stats.llm_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
            llm_timer_active = false;
            // Simulate exact streaming chunk triggers if opts.stream
            if (!llm_res.cancelled && opts.stream && llm_res.emitted_tokens.size() > ct) {
                for (size_t end_i = ct; end_i < llm_res.emitted_tokens.size() && cb_ok; end_i += ct) {
                    std::vector<int> slice(llm_res.emitted_tokens.begin(), llm_res.emitted_tokens.begin() + end_i);
                    render_vocoder_step(slice, false);
                }
            }
        }

        if (llm_res.cancelled) {
            stats.cancelled = true;
            return false;
        }
        stats.llm_accepted_tokens = base_acc_toks + llm_res.accepted_tokens.size();
        stats.llm_emitted_tokens  = base_emit_toks + llm_res.emitted_tokens.size();

        if (!cb_ok || llm_res.emitted_tokens.empty()) return cb_ok && !llm_res.emitted_tokens.empty();

        // Finalize chunk through Flow + HiFT!
        render_vocoder_step(llm_res.emitted_tokens, true);
        return cb_ok;
    }

    // Complete Official-Parity E2E Streaming Synthesis
    bool synthesize_stream(
            const PromptSpeechData& prompt,
            const SynthesizeOptions& opts,
            const std::function<bool(const float*, size_t)>& pcm_cb,
            SynthesizeStats* stats_out = nullptr) {
        auto t_start = std::chrono::steady_clock::now();
        SynthesizeStats stats{};
        // Always flush accumulated stats AND reclaim any temporary oversized scratch even on exception!
        struct RequestCleanupGuard {
            RdnaCosyVoiceEngine* eng;
            SynthesizeStats& st;
            SynthesizeStats* out;
            std::chrono::steady_clock::time_point t0;
            ~RequestCleanupGuard() {
                st.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (out) *out = st;
                eng->shrink_scratch_to_base();
            }
        } cleanup_guard{this, stats, stats_out, t_start};

        if (!std::isfinite(opts.speed) || opts.speed <= 0.0f)
            throw std::runtime_error("Synthesis speed must be finite and > 0");
        if (!d_shared_scratch)
            ensure_scratch_capacity(base_llm_prefill, base_dit_mel, base_hift_mel);

        // RAII guard: restore model sampling config on exit even if exception/cancel occurs!
        Rcv3ModelConfig saved_cfg = model.cfg;
        struct CfgRestore { Rcv3ModelConfig& cur; Rcv3ModelConfig saved; ~CfgRestore() { cur = saved; } } cfg_guard{model.cfg, saved_cfg};
        if (opts.temperature > 0.0f) model.cfg.temperature = opts.temperature;
        if (opts.top_k >= 0)         model.cfg.top_k = opts.top_k;
        if (opts.top_p >= 0.0f)      model.cfg.top_p = opts.top_p;
        if (opts.win_size > 0)       model.cfg.win_size = opts.win_size;
        if (opts.tau_r >= 0.0f)      model.cfg.tau_r = opts.tau_r;
        if (opts.min_token_text_ratio >= 0.0f) model.cfg.min_token_text_ratio = opts.min_token_text_ratio;
        if (opts.max_token_text_ratio >= 0.0f) model.cfg.max_token_text_ratio = opts.max_token_text_ratio;

        // Apply dynamic ASMR toggle if configured
        if (opts.asmr_adapter || asmr_state_code != 0) {
            set_asmr_enabled(opts.asmr_adapter);
        }

        // 1. Clean text (strip emoji) & reject empty/whitespace-only input early
        std::string clean_text = cv3_text::strip_emoji(opts.text);
        if (clean_text.empty() || cv3_is_all_whitespace_utf8(clean_text)) {
            throw Cv3EngineError(
                Cv3ErrorKind::EmptyInput, 400, "invalid_request_error", "input", "invalid_value",
                "Input text contains no synthesizable content.", "empty_after_clean");
        }

        // 2. Resolve mode & build prompt_text / prompt_speech tokens
        Cv3InferenceMode mode = resolve_mode(opts.mode, opts.instruction, prompt, clean_text);
        std::vector<int> prompt_text_toks;
        std::vector<int> prompt_speech_toks;

        if (mode == CV3_MODE_INSTRUCT) {
            std::string full_inst = model.cfg.instruction_prefix;
            if (!opts.instruction.empty()) {
                full_inst.push_back(' ');
                full_inst.append(opts.instruction);
            }
            prompt_text_toks = tokenizer.encode(full_inst, false);
            if (eop_id >= 0) prompt_text_toks.push_back(eop_id);
        } else if (mode == CV3_MODE_ZERO_SHOT) {
            std::string full_pt = model.cfg.instruction_prefix;
            if (eop_id >= 0) {
                prompt_text_toks = tokenizer.encode(full_pt, false);
                prompt_text_toks.push_back(eop_id);
                auto pt_body = tokenizer.encode(prompt.text, false);
                prompt_text_toks.insert(prompt_text_toks.end(), pt_body.begin(), pt_body.end());
            } else {
                prompt_text_toks = tokenizer.encode(full_pt + prompt.text, false);
            }
            prompt_speech_toks = prompt.tokens;
        } else { // CROSS_LINGUAL
            prompt_text_toks = tokenizer.encode(model.cfg.instruction_prefix, false);
            if (eop_id >= 0) prompt_text_toks.push_back(eop_id);
        }

        // 3. Official Text Splitting for long utterances (matches cosyvoice-tts.cpp:131-300)
        std::vector<std::vector<int>> text_chunks;
        uint64_t o_hdr = 1ull + prompt_text_toks.size() + (prompt_speech_toks.empty() ? 0ull : (1ull + prompt_speech_toks.size()));
        float r_max = model.cfg.max_token_text_ratio;
        size_t max_text_toks = ((uint64_t)llm.max_seq > o_hdr + 1 && r_max > 0.0f)
            ? static_cast<size_t>(static_cast<float>(llm.max_seq - o_hdr - 1) / (1.0f + r_max))
            : 0;
        // Cap per-sentence chunk so DiT/HiFT stays comfortably within ~20s/chunk
        max_text_toks = std::min<size_t>(max_text_toks, 140);

        if (!opts.split_text) {
            text_chunks.push_back(tokenizer.encode(clean_text, true));
        } else {
            auto frags = cv3_text::split_into_fragments(clean_text);
            if (frags.size() <= 1 || max_text_toks == 0) {
                text_chunks.push_back(tokenizer.encode(clean_text, true));
            } else if (opts.fast_split) {
                std::vector<std::vector<int>> ftoks;
                for (const auto& f : frags) {
                    auto tk = tokenizer.encode(f, true);
                    if (!tk.empty()) ftoks.push_back(std::move(tk));
                }
                text_chunks = cv3_text::reassemble_token_chunks(ftoks, max_text_toks);
            } else {
                // Slow-split path: count tokens per fragment, reassemble strings, then re-tokenize each chunk
                auto str_chunks = cv3_text::reassemble_string_chunks(frags, max_text_toks, [&](const std::string& f) {
                    return tokenizer.encode(f, true).size();
                });
                if (str_chunks.size() <= 1) {
                    text_chunks.push_back(tokenizer.encode(clean_text, true));
                } else {
                    for (const auto& sc : str_chunks) {
                        auto tk = tokenizer.encode(sc, true);
                        if (!tk.empty()) text_chunks.push_back(std::move(tk));
                    }
                }
            }
            // Guard against punctuation-less long inputs exceeding max_text_toks
            if (max_text_toks > 0) {
                std::vector<std::vector<int>> bounded;
                bounded.reserve(text_chunks.size());
                for (auto& ch : text_chunks) {
                    if (ch.size() <= max_text_toks) {
                        bounded.push_back(std::move(ch));
                    } else {
                        for (size_t off = 0; off < ch.size(); off += max_text_toks) {
                            size_t len = std::min(max_text_toks, ch.size() - off);
                            bounded.emplace_back(ch.begin() + off, ch.begin() + off + len);
                        }
                    }
                }
                text_chunks = std::move(bounded);
            }
        }

        // 4. Pre-synthesis capacity & token-budget validation across ALL chunks BEFORE GPU work!
        //    Ensures over-capacity / over-budget inputs fail fast (<5ms) instead of wasting GPU time!
        size_t total_text_toks = 0;
        for (const auto& ch : text_chunks) total_text_toks += ch.size();
        if (total_text_toks == 0) {
            throw Cv3EngineError(
                Cv3ErrorKind::EmptyInput, 400, "invalid_request_error", "input", "invalid_value",
                "Input text produced zero tokens.", "zero_text_tokens");
        }
        if (opts.max_total_text_tokens > 0 && total_text_toks > opts.max_total_text_tokens) {
            throw Cv3EngineError(
                Cv3ErrorKind::InputTooLong, 400, "invalid_request_error", "input", "input_too_long",
                "Input text exceeds maximum tokenized length of " + std::to_string(opts.max_total_text_tokens) + " tokens.",
                "text_toks=" + std::to_string(total_text_toks) + " limit=" + std::to_string(opts.max_total_text_tokens));
        }
        if ((uint64_t)llm.max_seq <= o_hdr + 1 || (opts.split_text && r_max > 0.0f && max_text_toks == 0)) {
            throw Cv3EngineError(
                Cv3ErrorKind::ContextLengthExceeded, 400, "invalid_request_error", "input", "context_length_exceeded",
                "Prompt and instructions exceed LLM context capacity.",
                "o_hdr=" + std::to_string(o_hdr) + " max_seq=" + std::to_string(llm.max_seq));
        }
        for (size_t ci = 0; ci < text_chunks.size(); ++ci) {
            const auto& ch = text_chunks[ci];
            if (ch.empty()) continue;
            size_t need_prefill = 1ull + prompt_text_toks.size() + ch.size() + 1ull + prompt_speech_toks.size();
            double min_d = std::floor(static_cast<double>(ch.size()) * static_cast<double>(model.cfg.min_token_text_ratio));
            double max_d = std::floor(static_cast<double>(ch.size()) * static_cast<double>(model.cfg.max_token_text_ratio));
            const size_t max_seq_sz = static_cast<size_t>(llm.max_seq);
            const bool prefill_overflow = (need_prefill >= max_seq_sz);
            const size_t avail_decode = prefill_overflow ? 0ull : (max_seq_sz - need_prefill);
            if (prefill_overflow || !std::isfinite(min_d) || min_d < 0.0 || min_d >= static_cast<double>(avail_decode)) {
                size_t min_log = (!std::isfinite(min_d) || min_d >= static_cast<double>(max_seq_sz))
                    ? max_seq_sz : static_cast<size_t>(std::max(0.0, min_d));
                throw Cv3EngineError(
                    Cv3ErrorKind::ContextLengthExceeded, 400, "invalid_request_error", "input", "context_length_exceeded",
                    "Input and prompt exceed LLM context capacity.",
                    "chunk=" + std::to_string(ci) + " prefill=" + std::to_string(need_prefill) +
                    " min_len=" + std::to_string(min_log) + " max_seq=" + std::to_string(llm.max_seq));
            }
            if (!std::isfinite(max_d) || max_d < 1.0 || max_d <= min_d + 1.0) {
                std::string min_s = std::isfinite(min_d)
                    ? std::to_string(static_cast<size_t>(std::min(std::max(0.0, min_d), static_cast<double>(max_seq_sz))))
                    : "nonfinite";
                std::string max_s = std::isfinite(max_d)
                    ? std::to_string(static_cast<size_t>(std::min(std::max(0.0, max_d), static_cast<double>(max_seq_sz))))
                    : "nonfinite";
                throw Cv3EngineError(
                    Cv3ErrorKind::TokenLimitReached, 500, "server_error", nullptr, "token_limit_reached",
                    "TTS generation failed: speech token budget cannot reach stop token.",
                    "chunk=" + std::to_string(ci) + " text_toks=" + std::to_string(ch.size()) +
                    " min_len=" + min_s + " max_len=" + max_s);
            }
        }

        bool ok = !text_chunks.empty();
        bool first_pcm_emitted = false;
        uint32_t fade_processed = 0;

        for (size_t ci = 0; ci < text_chunks.size() && ok; ++ci) {
            if (opts.cancel && opts.cancel->load(std::memory_order_acquire)) {
                stats.cancelled = true;
                ok = false;
                break;
            }
            if (text_chunks[ci].empty()) continue;
            uint32_t c_seed = opts.seed + static_cast<uint32_t>(ci * 1000003u);
            ok = synthesize_token_chunk(
                prompt, prompt_text_toks, text_chunks[ci], prompt_speech_toks,
                mode, opts, c_seed, first_pcm_emitted, fade_processed, pcm_cb, stats, t_start);
        }

        stats.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        if (stats_out) *stats_out = stats;
        return ok && stats.total_samples > 0;
    }

    // Convenience non-streaming wrapper returning contiguous float PCM
    bool synthesize(
            const PromptSpeechData& prompt,
            const SynthesizeOptions& opts,
            std::vector<float>& pcm_out,
            SynthesizeStats* stats_out = nullptr) {
        pcm_out.clear();
        return synthesize_stream(prompt, opts, [&](const float* data, size_t n) {
            pcm_out.insert(pcm_out.end(), data, data + n);
            return true;
        }, stats_out);
    }

    void destroy() {
        if (stream) (void)hipStreamSynchronize(stream);
        llm.destroy();
        dit.destroy();
        hift.destroy();
        bwe.destroy();
        if (d_shared_scratch) { (void)hipFree(d_shared_scratch); d_shared_scratch = nullptr; }
        // Destroy rocBLAS handle BEFORE destroying the stream it references!
        if (rb) { (void)rocblas_destroy_handle(rb); rb = nullptr; }
        if (stream) { (void)hipStreamDestroy(stream); stream = nullptr; }
        model.free_gpu();
    }
    ~RdnaCosyVoiceEngine() { destroy(); }
};
