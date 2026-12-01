#pragma once

#include "rdna_cv3_isa.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ============================================================================
// Strict UTF-8 & Whitespace Validators + Privacy-Safe Typed Engine Errors
// ============================================================================
inline bool cv3_is_valid_utf8(std::string_view s) {
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char b0 = static_cast<unsigned char>(s[i]);
        if (b0 <= 0x7Fu) {
            ++i;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n) return false;
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            if ((b1 & 0xC0u) != 0x80u) return false;
            i += 2;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2 >= n) return false;
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xE0u && b1 < 0xA0u) return false; // overlong
            if (b0 == 0xEDu && b1 >= 0xA0u) return false; // UTF-16 surrogate U+D800..U+DFFF
            i += 3;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3 >= n) return false;
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xF0u && b1 < 0x90u) return false; // overlong
            if (b0 == 0xF4u && b1 > 0x8Fu) return false; // > U+10FFFF
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

inline bool cv3_is_all_whitespace_utf8(std::string_view s) {
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char b0 = static_cast<unsigned char>(s[i]);
        if (b0 < 0x80u) {
            if (b0 != ' ' && b0 != '\t' && b0 != '\n' && b0 != '\r' && b0 != '\v' && b0 != '\f')
                return false;
            ++i;
            continue;
        }
        // Check common Unicode whitespace (U+00A0 NBSP, U+2000..U+200B, U+2028/2029, U+202F, U+205F, U+3000, U+FEFF)
        if ((b0 & 0xE0u) == 0xC0u && i + 1 < n) {
            uint32_t cp = ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
            if (cp == 0x00A0u || cp == 0x0085u) { i += 2; continue; }
            return false;
        }
        if ((b0 & 0xF0u) == 0xE0u && i + 2 < n) {
            uint32_t cp = ((b0 & 0x0Fu) << 12)
                        | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6)
                        | (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
            if (cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Du) || cp == 0x2028u || cp == 0x2029u ||
                cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u || cp == 0xFEFFu) {
                i += 3;
                continue;
            }
            return false;
        }
        return false;
    }
    return true;
}

enum class Cv3ErrorKind {
    EmptyInput,
    InputTooLong,
    ContextLengthExceeded,
    KvCacheLimitReached,
    TokenLimitReached,
    GenerationFailed
};

// Privacy-safe typed synthesis error: public_msg & log_detail NEVER contain user text or OS paths!
struct Cv3EngineError : public std::runtime_error {
    Cv3ErrorKind kind;
    int http_status;
    const char* error_type;
    const char* param;
    const char* error_code;
    std::string log_detail;

    Cv3EngineError(Cv3ErrorKind k, int status, const char* etype, const char* prm,
                   const char* code, const std::string& public_msg, std::string detail = {})
        : std::runtime_error(public_msg),
          kind(k), http_status(status), error_type(etype), param(prm), error_code(code),
          log_detail(std::move(detail)) {}
};

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#endif

// ============================================================================
// UTF-8 Path Helpers (Windows Unicode-safe file access for CJK/non-ASCII paths)
// ============================================================================
#ifdef _WIN32
inline std::wstring cv3_utf8_to_wide(const std::string& utf8) {
    if (utf8.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), (int)utf8.size(), nullptr, 0);
    if (n <= 0) {
        // Fallback for non-UTF-8 ACP paths
        n = MultiByteToWideChar(CP_ACP, 0, utf8.data(), (int)utf8.size(), nullptr, 0);
        if (n <= 0) return {};
        std::wstring ws((size_t)n, L'\0');
        MultiByteToWideChar(CP_ACP, 0, utf8.data(), (int)utf8.size(), ws.data(), n);
        return ws;
    }
    std::wstring ws((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), (int)utf8.size(), ws.data(), n);
    return ws;
}

inline std::filesystem::path cv3_path_from_utf8(const std::string& utf8) {
    return std::filesystem::path(cv3_utf8_to_wide(utf8));
}
#else
inline std::filesystem::path cv3_path_from_utf8(const std::string& utf8) {
    return std::filesystem::path(utf8);
}
#endif

inline std::ifstream cv3_open_ifstream(const std::string& utf8_path, std::ios::openmode mode = std::ios::binary) {
    return std::ifstream(cv3_path_from_utf8(utf8_path), mode);
}

inline std::ofstream cv3_open_ofstream(const std::string& utf8_path, std::ios::openmode mode = std::ios::binary) {
    return std::ofstream(cv3_path_from_utf8(utf8_path), mode);
}

// ============================================================================
// RDNA-CV3 (.rcv3) Binary Container & Prompt-Speech / Voice-Overlay (.gguf) Loader
// ============================================================================
static constexpr uint32_t RCV3_DTYPE_F32     = 0;
static constexpr uint32_t RCV3_DTYPE_F16     = 1;
static constexpr uint32_t RCV3_DTYPE_Q8I_G64 = 2;

struct Rcv3Header {
    char     magic[4];
    uint32_t version;
    uint32_t quant_mode; // 0 = F16_F32 Lossless, 1 = Q8I_F32
    uint32_t n_tensors;
    uint64_t meta_len;
    uint64_t tok_offset;
    uint64_t tok_len;
};
static_assert(sizeof(Rcv3Header) == 40, "Rcv3Header layout mismatch");

struct Rcv3DirEntry {
    char     name[96];
    uint32_t dtype;
    uint32_t ndims;
    uint32_t flags; // bit 0: vram_resident
    uint32_t pad;
    uint64_t ne[4];
    uint64_t offset;
    uint64_t nbytes;
};
static_assert(sizeof(Rcv3DirEntry) == 160, "Rcv3DirEntry layout mismatch");

struct Rcv3Tensor {
    std::string name;
    uint32_t dtype = 0;
    uint32_t ndims = 0;
    bool     vram_resident = true;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint64_t nbytes = 0;
    const void* host_ptr = nullptr; // pointer into mmap
    void*       dev_ptr  = nullptr; // pointer into unified GPU weight slab
};

// Lightweight JSON value helpers for metadata parsing (zero external deps)
namespace rcv3_json {
inline size_t find_key_pos(const std::string& s, const std::string& key, size_t start = 0) {
    if (start >= s.size()) return std::string::npos;
    std::string pat = "\"" + key + "\":";
    size_t p = s.find(pat, start);
    if (p == std::string::npos) return std::string::npos;
    return p + pat.size();
}
inline int get_int(const std::string& s, const std::string& key, int def = 0, size_t start = 0) {
    size_t p = find_key_pos(s, key, start);
    if (p == std::string::npos) return def;
    return std::atoi(s.c_str() + p);
}
inline float get_float(const std::string& s, const std::string& key, float def = 0.0f, size_t start = 0) {
    size_t p = find_key_pos(s, key, start);
    if (p == std::string::npos) return def;
    return static_cast<float>(std::atof(s.c_str() + p));
}
inline std::string get_str(const std::string& s, const std::string& key, size_t start = 0) {
    size_t p = find_key_pos(s, key, start);
    if (p == std::string::npos) return "";
    size_t q0 = s.find('"', p);
    if (q0 == std::string::npos) return "";
    std::string out;
    for (size_t i = q0 + 1; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) { out.push_back(s[++i]); continue; }
        if (s[i] == '"') break;
        out.push_back(s[i]);
    }
    return out;
}
inline std::vector<int> get_int_array(const std::string& s, const std::string& key, size_t start = 0) {
    std::vector<int> out;
    size_t p = find_key_pos(s, key, start);
    if (p == std::string::npos) return out;
    size_t b0 = s.find('[', p);
    size_t b1 = (b0 != std::string::npos) ? s.find(']', b0) : std::string::npos;
    if (b0 == std::string::npos || b1 == std::string::npos) return out;
    const char* cur = s.c_str() + b0 + 1;
    const char* end = s.c_str() + b1;
    while (cur < end) {
        while (cur < end && (*cur == ' ' || *cur == ',' || *cur == '\n' || *cur == '\r')) ++cur;
        if (cur >= end) break;
        char* next = nullptr;
        long v = std::strtol(cur, &next, 10);
        if (next == cur) break;
        out.push_back(static_cast<int>(v));
        cur = next;
    }
    return out;
}
inline std::vector<float> get_float_array(const std::string& s, const std::string& key, size_t start = 0) {
    std::vector<float> out;
    size_t p = find_key_pos(s, key, start);
    if (p == std::string::npos) return out;
    size_t b0 = s.find('[', p);
    size_t b1 = (b0 != std::string::npos) ? s.find(']', b0) : std::string::npos;
    if (b0 == std::string::npos || b1 == std::string::npos) return out;
    const char* cur = s.c_str() + b0 + 1;
    const char* end = s.c_str() + b1;
    while (cur < end) {
        while (cur < end && (*cur == ' ' || *cur == ',' || *cur == '\n' || *cur == '\r')) ++cur;
        if (cur >= end) break;
        char* next = nullptr;
        float v = std::strtof(cur, &next);
        if (next == cur) break;
        out.push_back(v);
        cur = next;
    }
    return out;
}
} // namespace rcv3_json

struct Rcv3ModelConfig {
    uint32_t quant_mode = 0; // 0=f16, 1=q8i
    int sample_rate = 24000;
    std::string architecture;
    std::string instruction_prefix;

    // LLM
    int llm_layers = 24;
    int llm_heads = 14;
    int llm_kv_heads = 2;
    int llm_dim = 896;
    int llm_head_dim = 64;
    int llm_ffn = 4864;
    int llm_vocab = 151936;
    int llm_speech_vocab = 6761;
    float llm_rms_eps = 1e-6f;
    float llm_rope_theta = 1000000.0f;
    int sos_token_id = 6561;
    int task_token_id = 6563;
    std::unordered_set<int> stop_tokens;
    std::unordered_set<int> silent_tokens;
    float temperature = 1.0f;
    int   top_k = 25;
    float top_p = 0.8f;
    int   win_size = 10;
    float tau_r = 0.1f;
    float min_token_text_ratio = 2.0f;
    float max_token_text_ratio = 20.0f;

    // Flow DiT
    int token_mel_ratio = 2;
    int pre_lookahead_len = 3;
    int diffusion_steps = 10;
    std::vector<float> t_span;
    float inference_cfg_rate = 0.7f;
    int dit_depth = 22;
    int dit_heads = 16;
    int dit_dim = 1024;
    int dit_head_dim = 64;
    int dit_ffn = 2048;
    int mel_dim = 80;

    // HiFT
    int nb_harmonics = 8;
    float nsf_alpha = 0.1f;
    float nsf_sigma = 0.003f;
    int nsf_voiced_threshold = 10;
    float lrelu_slope = 0.1f;
    float audio_limit = 0.99f;
    int nfft = 16;
    int hop_len = 4;
    int num_kernels = 3;
    int upsample_rates[3] = {8, 5, 3};
    int scale_factor = 480; // 4 * 8 * 5 * 3
    int res_dilations[3] = {1, 3, 5};
};

// Read-only mmap wrapper (Unicode-safe on Windows)
struct MmapFile {
#ifdef _WIN32
    HANDLE hFile = INVALID_HANDLE_VALUE;
    HANDLE hMap  = nullptr;
#endif
    const uint8_t* ptr = nullptr;
    size_t size = 0;

    bool open(const std::string& path) {
        close();
#ifdef _WIN32
        std::wstring wpath = cv3_utf8_to_wide(path);
        if (wpath.empty()) return false;
        hFile = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(hFile, &li) || li.QuadPart <= 0) { close(); return false; }
        size = static_cast<size_t>(li.QuadPart);
        hMap = CreateFileMappingW(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) { close(); return false; }
        ptr = static_cast<const uint8_t*>(MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0));
        if (!ptr) { close(); return false; }
        return true;
#else
        return false;
#endif
    }
    void close() {
#ifdef _WIN32
        if (ptr) { UnmapViewOfFile(ptr); ptr = nullptr; }
        if (hMap) { CloseHandle(hMap); hMap = nullptr; }
        if (hFile != INVALID_HANDLE_VALUE) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; }
#endif
        size = 0;
    }
    ~MmapFile() { close(); }
};

struct Rcv3Model {
    MmapFile mmap;
    Rcv3Header hdr{};
    Rcv3ModelConfig cfg;
    std::string meta_json;
    const uint8_t* tok_blob = nullptr;
    size_t tok_blob_len = 0;

    std::unordered_map<std::string, Rcv3Tensor> tensors;
    std::unordered_map<std::string, std::vector<uint8_t>> patched_host_copies;
    void* d_weight_slab = nullptr;
    size_t vram_weight_bytes = 0;
    size_t cpu_mmap_bytes = 0;
    bool voice_adapter_loaded = false;

    static bool range_in_bounds(uint64_t off, uint64_t len, size_t total) {
        return off <= total && len <= (static_cast<uint64_t>(total) - off);
    }

    static uint64_t expected_tensor_bytes(uint32_t dtype, uint32_t ndims, const uint64_t ne[4]) {
        if (ndims < 1 || ndims > 4) return 0;
        if (dtype == RCV3_DTYPE_Q8I_G64) {
            if (ndims != 2 || ne[0] == 0 || ne[1] == 0 || (ne[0] % 64) != 0 || (ne[1] % 64) != 0) return 0;
            return (ne[0] / 32ull) * (ne[1] / 64ull) * 17ull * 32ull * 4ull;
        }
        uint64_t elems = 1;
        for (uint32_t d = 0; d < ndims; ++d) {
            if (ne[d] == 0) return 0;
            if (elems > (std::numeric_limits<uint64_t>::max() / ne[d])) return 0;
            elems *= ne[d];
        }
        uint64_t esz = (dtype == RCV3_DTYPE_F32) ? 4ull : (dtype == RCV3_DTYPE_F16 ? 2ull : 0ull);
        if (esz == 0 || elems > (std::numeric_limits<uint64_t>::max() / esz)) return 0;
        return elems * esz;
    }

    void load(const std::string& path) {
        free_gpu();
        tensors.clear();
        patched_host_copies.clear();
        voice_adapter_loaded = false;
        cfg = Rcv3ModelConfig{};

        if (!mmap.open(path))
            throw std::runtime_error("Cannot open RCV3 model");
        if (mmap.size < sizeof(Rcv3Header))
            throw std::runtime_error("RCV3 file truncated (header)");
        std::memcpy(&hdr, mmap.ptr, sizeof(Rcv3Header));
        if (std::memcmp(hdr.magic, "RCV3", 4) != 0 || hdr.version != 1)
            throw std::runtime_error("Invalid RCV3 header magic/version");
        if (hdr.quant_mode > 1)
            throw std::runtime_error("Unsupported RCV3 quant_mode");
        if (hdr.n_tensors == 0 || hdr.n_tensors > 65536u)
            throw std::runtime_error("Invalid RCV3 tensor count");
        if (hdr.meta_len == 0 || hdr.meta_len > (16ull * 1024 * 1024) || !range_in_bounds(sizeof(Rcv3Header), hdr.meta_len, mmap.size))
            throw std::runtime_error("Invalid or truncated RCV3 metadata");
        if (hdr.tok_len == 0 || !range_in_bounds(hdr.tok_offset, hdr.tok_len, mmap.size))
            throw std::runtime_error("Invalid or truncated RCV3 tokenizer blob");

        meta_json.assign(reinterpret_cast<const char*>(mmap.ptr + sizeof(Rcv3Header)), static_cast<size_t>(hdr.meta_len));
        tok_blob = mmap.ptr + hdr.tok_offset;
        tok_blob_len = static_cast<size_t>(hdr.tok_len);

        // Parse metadata & require all three core sections
        size_t p_llm  = meta_json.find("\"llm\":");
        size_t p_flow = meta_json.find("\"flow\":");
        size_t p_hift = meta_json.find("\"hift\":");
        if (p_llm == std::string::npos || p_flow == std::string::npos || p_hift == std::string::npos)
            throw std::runtime_error("RCV3 metadata missing required llm/flow/hift section");

        cfg.quant_mode = hdr.quant_mode;
        cfg.sample_rate = rcv3_json::get_int(meta_json, "sample_rate", 24000);
        cfg.architecture = rcv3_json::get_str(meta_json, "architecture");
        cfg.instruction_prefix = rcv3_json::get_str(meta_json, "instruction_prefix");

        cfg.llm_layers       = rcv3_json::get_int(meta_json, "n_layers", 24, p_llm);
        cfg.llm_heads        = rcv3_json::get_int(meta_json, "n_heads", 14, p_llm);
        cfg.llm_kv_heads     = rcv3_json::get_int(meta_json, "n_kv_heads", 2, p_llm);
        cfg.llm_dim          = rcv3_json::get_int(meta_json, "dim", 896, p_llm);
        cfg.llm_head_dim     = rcv3_json::get_int(meta_json, "head_dim", 64, p_llm);
        cfg.llm_ffn          = rcv3_json::get_int(meta_json, "ffn_dim", 4864, p_llm);
        cfg.llm_vocab        = rcv3_json::get_int(meta_json, "vocab_size", 151936, p_llm);
        cfg.llm_speech_vocab = rcv3_json::get_int(meta_json, "speech_vocab_size", 6761, p_llm);
        cfg.llm_rms_eps      = rcv3_json::get_float(meta_json, "rms_norm_eps", 1e-6f, p_llm);
        cfg.llm_rope_theta   = rcv3_json::get_float(meta_json, "rope_theta", 1000000.0f, p_llm);
        cfg.sos_token_id     = rcv3_json::get_int(meta_json, "sos_token_id", 6561, p_llm);
        cfg.task_token_id    = rcv3_json::get_int(meta_json, "task_token_id", 6563, p_llm);
        for (int t : rcv3_json::get_int_array(meta_json, "stop_token_ids", p_llm)) cfg.stop_tokens.insert(t);
        for (int t : rcv3_json::get_int_array(meta_json, "silent_token_ids", p_llm)) cfg.silent_tokens.insert(t);
        cfg.temperature = rcv3_json::get_float(meta_json, "temperature", 1.0f, p_llm);
        cfg.top_k       = rcv3_json::get_int(meta_json, "top_k", 25, p_llm);
        cfg.top_p       = rcv3_json::get_float(meta_json, "top_p", 0.8f, p_llm);
        cfg.win_size    = rcv3_json::get_int(meta_json, "win_size", 10, p_llm);
        cfg.tau_r       = rcv3_json::get_float(meta_json, "tau_r", 0.1f, p_llm);
        cfg.min_token_text_ratio = rcv3_json::get_float(meta_json, "min_token_text_ratio", 2.0f, p_llm);
        cfg.max_token_text_ratio = rcv3_json::get_float(meta_json, "max_token_text_ratio", 20.0f, p_llm);

        cfg.token_mel_ratio    = rcv3_json::get_int(meta_json, "token_mel_ratio", 2, p_flow);
        cfg.pre_lookahead_len  = rcv3_json::get_int(meta_json, "pre_lookahead_len", 3, p_flow);
        cfg.diffusion_steps    = rcv3_json::get_int(meta_json, "diffusion_steps", 10, p_flow);
        cfg.t_span             = rcv3_json::get_float_array(meta_json, "t_span", p_flow);
        cfg.inference_cfg_rate = rcv3_json::get_float(meta_json, "inference_cfg_rate", 0.7f, p_flow);
        cfg.dit_depth          = rcv3_json::get_int(meta_json, "dit_depth", 22, p_flow);
        cfg.dit_heads          = rcv3_json::get_int(meta_json, "dit_heads", 16, p_flow);
        cfg.dit_dim            = rcv3_json::get_int(meta_json, "dit_dim", 1024, p_flow);
        cfg.dit_head_dim       = rcv3_json::get_int(meta_json, "dit_head_dim", 64, p_flow);
        cfg.dit_ffn            = rcv3_json::get_int(meta_json, "dit_ffn_dim", 2048, p_flow);
        cfg.mel_dim            = rcv3_json::get_int(meta_json, "mel_dim", 80, p_flow);

        cfg.nb_harmonics         = rcv3_json::get_int(meta_json, "nb_harmonics", 8, p_hift);
        cfg.nsf_alpha            = rcv3_json::get_float(meta_json, "nsf_alpha", 0.1f, p_hift);
        cfg.nsf_sigma            = rcv3_json::get_float(meta_json, "nsf_sigma", 0.003f, p_hift);
        cfg.nsf_voiced_threshold = rcv3_json::get_int(meta_json, "nsf_voiced_threshold", 10, p_hift);
        cfg.lrelu_slope          = rcv3_json::get_float(meta_json, "lrelu_slope", 0.1f, p_hift);
        cfg.audio_limit          = rcv3_json::get_float(meta_json, "audio_limit", 0.99f, p_hift);
        cfg.nfft                 = rcv3_json::get_int(meta_json, "nfft", 16, p_hift);
        cfg.hop_len              = rcv3_json::get_int(meta_json, "hop_len", 4, p_hift);
        cfg.num_kernels          = rcv3_json::get_int(meta_json, "num_kernels", 3, p_hift);
        auto ups = rcv3_json::get_int_array(meta_json, "upsample_rates", p_hift);
        if (ups.size() == 3) {
            cfg.upsample_rates[0] = ups[0];
            cfg.upsample_rates[1] = ups[1];
            cfg.upsample_rates[2] = ups[2];
        }
        cfg.scale_factor = cfg.hop_len * cfg.upsample_rates[0] * cfg.upsample_rates[1] * cfg.upsample_rates[2];

        if (cfg.sample_rate <= 0 || cfg.llm_layers <= 0 || cfg.llm_layers > 256 ||
            cfg.dit_depth <= 0 || cfg.dit_depth > 256 ||
            cfg.diffusion_steps <= 0 || cfg.diffusion_steps > 1024 ||
            cfg.t_span.size() < static_cast<size_t>(cfg.diffusion_steps) + 1ull ||
            cfg.scale_factor <= 0 || cfg.llm_vocab <= 0 || cfg.llm_speech_vocab <= 0 || cfg.stop_tokens.empty()) {
            throw std::runtime_error("Invalid RCV3 model configuration metadata");
        }

        // Parse and strictly bounds-check directory
        auto align64 = [](uint64_t x) -> uint64_t { return (x + 63ull) & ~63ull; };
        uint64_t dir_off = align64(sizeof(Rcv3Header) + hdr.meta_len);
        uint64_t dir_bytes = static_cast<uint64_t>(hdr.n_tensors) * sizeof(Rcv3DirEntry);
        if (!range_in_bounds(dir_off, dir_bytes, mmap.size))
            throw std::runtime_error("RCV3 tensor directory truncated");
        const Rcv3DirEntry* dir = reinterpret_cast<const Rcv3DirEntry*>(mmap.ptr + dir_off);

        vram_weight_bytes = 0;
        cpu_mmap_bytes = 0;
        std::vector<std::string> vram_names;
        vram_names.reserve(hdr.n_tensors);

        for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
            const auto& e = dir[i];
            Rcv3Tensor t;
            t.name = std::string(e.name, strnlen(e.name, 96));
            if (t.name.empty() || tensors.count(t.name))
                throw std::runtime_error("Invalid or duplicate tensor name in RCV3 directory");
            if (e.dtype > RCV3_DTYPE_Q8I_G64 || e.ndims < 1 || e.ndims > 4)
                throw std::runtime_error("Unsupported tensor dtype/ndims in RCV3: " + t.name);
            uint64_t exp_nb = expected_tensor_bytes(e.dtype, e.ndims, e.ne);
            if (exp_nb == 0 || exp_nb != e.nbytes)
                throw std::runtime_error("RCV3 tensor byte size/alignment mismatch: " + t.name);
            if (!range_in_bounds(e.offset, e.nbytes, mmap.size))
                throw std::runtime_error("RCV3 tensor payload out of bounds: " + t.name);
            if (t.name.rfind("hift.", 0) == 0 && e.dtype != RCV3_DTYPE_F32)
                throw std::runtime_error("Sacred Invariant violation: HiFT tensor is not FP32: " + t.name);

            t.dtype = e.dtype;
            t.ndims = e.ndims;
            t.vram_resident = (e.flags & 1u) != 0;
            for (int d = 0; d < 4; ++d) t.ne[d] = e.ne[d];
            t.nbytes = e.nbytes;
            t.host_ptr = mmap.ptr + e.offset;
            if (t.vram_resident) {
                vram_weight_bytes += static_cast<size_t>(align64(t.nbytes));
                vram_names.push_back(t.name);
            } else {
                cpu_mmap_bytes += static_cast<size_t>(t.nbytes);
            }
            tensors.emplace(t.name, std::move(t));
        }

        // Single contiguous VRAM slab for all GPU weights -> zero fragmentation!
        if (vram_weight_bytes == 0)
            throw std::runtime_error("RCV3 contains no VRAM-resident tensors");
        HIP_CHECK(hipMalloc(&d_weight_slab, vram_weight_bytes));

        uint8_t* cur = static_cast<uint8_t*>(d_weight_slab);
        for (const auto& nm : vram_names) {
            auto& t = tensors.at(nm);
            t.dev_ptr = cur;
            hipError_t cerr = hipMemcpy(cur, t.host_ptr, static_cast<size_t>(t.nbytes), hipMemcpyHostToDevice);
            if (cerr != hipSuccess) {
                free_gpu();
                throw HipRuntimeError(cerr, std::string("[HIP ERROR] hipMemcpy failed for tensor ") + nm);
            }
            cur += static_cast<size_t>(align64(t.nbytes));
        }
    }

    const Rcv3Tensor& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    Rcv3Tensor& get_mut(const std::string& name) {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    template <typename T>
    const T* dev(const std::string& name) const {
        return reinterpret_cast<const T*>(get(name).dev_ptr);
    }

    void free_gpu() {
        if (d_weight_slab) {
            (void)hipFree(d_weight_slab);
            d_weight_slab = nullptr;
        }
        patched_host_copies.clear();
    }
    ~Rcv3Model() { free_gpu(); }
};

// ============================================================================
// Unified Bounds-Checked GGUF Reader (Prompt Speech & Voice Overlay)
// ============================================================================
struct GgufTensorInfo {
    std::string name;
    uint32_t ndims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint32_t type  = 0;
    uint64_t off   = 0;
};

struct GgufFileView {
    MmapFile f;
    uint64_t alignment = 32;
    size_t   data_off  = 0;
    std::unordered_map<std::string, uint32_t>    kv_types;
    std::unordered_map<std::string, std::string> kv_str;
    std::unordered_map<std::string, uint32_t>    kv_u32;
    std::unordered_map<std::string, float>       kv_f32;
    std::vector<GgufTensorInfo> tensors;

    void open(const std::string& path) {
        if (!f.open(path)) throw std::runtime_error("Cannot open GGUF file");
        const uint8_t* p = f.ptr;
        const uint8_t* end = f.ptr + f.size;

        auto need = [&](size_t n) {
            if (n > static_cast<size_t>(end - p))
                throw std::runtime_error("Truncated GGUF file");
        };
        auto rd_u32 = [&]() -> uint32_t { need(4); uint32_t v; std::memcpy(&v, p, 4); p += 4; return v; };
        auto rd_u64 = [&]() -> uint64_t { need(8); uint64_t v; std::memcpy(&v, p, 8); p += 8; return v; };
        auto rd_f32 = [&]() -> float    { need(4); float v;    std::memcpy(&v, p, 4); p += 4; return v; };
        auto rd_f64 = [&]() -> double   { need(8); double v;   std::memcpy(&v, p, 8); p += 8; return v; };
        auto rd_str = [&]() -> std::string {
            uint64_t n = rd_u64();
            if (n > static_cast<uint64_t>(end - p))
                throw std::runtime_error("Truncated GGUF string");
            std::string s(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
            p += static_cast<size_t>(n);
            return s;
        };
        auto skip_val = [&](uint32_t vt) {
            static const size_t sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
            if (vt >= 13) throw std::runtime_error("Unsupported GGUF metadata type");
            if (vt == 8) { (void)rd_str(); return; }
            if (vt == 9) {
                uint32_t et = rd_u32();
                uint64_t n  = rd_u64();
                if (et >= 13 || et == 9) throw std::runtime_error("Unsupported GGUF array element type");
                if (et == 8) {
                    for (uint64_t i = 0; i < n; ++i) (void)rd_str();
                    return;
                }
                size_t es = sz[et];
                if (es == 0 || n > (static_cast<uint64_t>(end - p) / es))
                    throw std::runtime_error("Truncated GGUF array");
                p += static_cast<size_t>(n * es);
                return;
            }
            need(sz[vt]);
            p += sz[vt];
        };

        need(24);
        if (std::memcmp(p, "GGUF", 4) != 0) throw std::runtime_error("Invalid GGUF magic");
        p += 4;
        uint32_t ver = rd_u32();
        if (ver < 2 || ver > 3) throw std::runtime_error("Unsupported GGUF version");
        uint64_t n_tensors = rd_u64();
        uint64_t n_kv      = rd_u64();
        if (n_tensors > 1000000ull || n_kv > 1000000ull)
            throw std::runtime_error("Unreasonable GGUF header counts");

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = rd_str();
            uint32_t vt = rd_u32();
            kv_types[k] = vt;
            if (vt == 8) {
                kv_str[k] = rd_str();
            } else if (vt == 4) {
                uint32_t v = rd_u32();
                kv_u32[k] = v;
                if (k == "general.alignment") alignment = v;
            } else if (vt == 6) {
                kv_f32[k] = rd_f32();
            } else if (vt == 12) {
                kv_f32[k] = static_cast<float>(rd_f64());
            } else {
                skip_val(vt);
            }
        }
        if (alignment == 0 || (alignment & (alignment - 1)) != 0 || alignment > 4096)
            throw std::runtime_error("Invalid GGUF alignment");

        tensors.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensorInfo ti;
            ti.name = rd_str();
            ti.ndims = rd_u32();
            if (ti.ndims < 1 || ti.ndims > 4)
                throw std::runtime_error("Invalid GGUF tensor ndims: " + ti.name);
            for (uint32_t d = 0; d < ti.ndims; ++d) ti.ne[d] = rd_u64();
            ti.type = rd_u32();
            ti.off  = rd_u64();
            tensors.push_back(std::move(ti));
        }

        size_t pos = static_cast<size_t>(p - f.ptr);
        data_off = (pos + static_cast<size_t>(alignment) - 1) & ~(static_cast<size_t>(alignment) - 1);
        if (data_off > f.size) throw std::runtime_error("Truncated GGUF tensor data section");
    }

    const uint8_t* tensor_bytes(const GgufTensorInfo& ti, size_t nbytes) const {
        if (ti.off > f.size - data_off || nbytes > (f.size - data_off - ti.off))
            throw std::runtime_error("GGUF tensor payload out of bounds: " + ti.name);
        return f.ptr + data_off + ti.off;
    }

    static size_t checked_nelements(const GgufTensorInfo& ti) {
        uint64_t n = 1;
        for (uint32_t d = 0; d < ti.ndims; ++d) {
            if (ti.ne[d] == 0) return 0;
            if (n > (std::numeric_limits<size_t>::max() / ti.ne[d]))
                throw std::runtime_error("GGUF tensor element count overflow: " + ti.name);
            n *= ti.ne[d];
        }
        return static_cast<size_t>(n);
    }
};

// Exact CRC32 matching official cosyvoice-prompt.cpp
inline uint32_t cv3_crc32_update(const void* data, size_t len, uint32_t value = 0) {
    static const auto table = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int j = 0; j < 8; ++j) c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i)
        value = ((value >> 8) & 0xFFFFFFu) ^ table[(value ^ bytes[i]) & 0xFFu];
    return ~value;
}

// ============================================================================
// Standalone Prompt-Speech (.gguf) Loader (validated + optional CRC32 check)
// ============================================================================
struct PromptSpeechData {
    std::string text;
    std::vector<int32_t> tokens;     // prompt speech tokens
    std::vector<float>   feat;       // [mel_len1, 80] C-contiguous
    uint32_t             mel_len1 = 0;
    uint32_t             mel_dim  = 80;
    std::vector<float>   embedding;  // [192]
};

// Validate a 2D linear weight tensor's device residency, shape [M, K], dtype, and exact byte extent.
inline void cv3_validate_linear_tensor(const Rcv3Tensor& t, uint64_t M, uint64_t K, bool allow_f32 = false) {
    if (!t.vram_resident || !t.dev_ptr)
        throw std::runtime_error("Linear weight not GPU-resident: " + t.name);
    if (t.ndims != 2 || t.ne[0] != M || t.ne[1] != K)
        throw std::runtime_error("Linear weight shape mismatch: " + t.name);
    if (t.dtype == RCV3_DTYPE_F16) {
        if (t.nbytes != M * K * sizeof(__half))
            throw std::runtime_error("Linear F16 weight byte-size mismatch: " + t.name);
    } else if (t.dtype == RCV3_DTYPE_Q8I_G64) {
        if ((M % 64) != 0 || (K % 64) != 0 || t.nbytes != (M / 32) * (K / 64) * 17ull * 32ull * sizeof(uint32_t))
            throw std::runtime_error("Linear Q8I-G64 weight byte-size mismatch: " + t.name);
    } else if (allow_f32 && t.dtype == RCV3_DTYPE_F32) {
        if (t.nbytes != M * K * sizeof(float))
            throw std::runtime_error("Linear F32 weight byte-size mismatch: " + t.name);
    } else {
        throw std::runtime_error("Linear weight unsupported dtype: " + t.name);
    }
}

inline void cv3_validate_f32_1d_tensor(const Rcv3Tensor& t, uint64_t N) {
    if (!t.vram_resident || !t.dev_ptr || t.dtype != RCV3_DTYPE_F32 || t.nbytes != N * sizeof(float))
        throw std::runtime_error("1D F32 tensor residency/size mismatch: " + t.name);
}

// Strict UTF-8 scalar decoder shared by prompt validation & script detection.
// Advances `i` and returns true with decoded Unicode scalar `cp` on valid UTF-8, or false on malformed bytes.
inline bool cv3_decode_utf8_scalar(const uint8_t* p, size_t n, size_t& i, uint32_t& cp) {
    if (i >= n) return false;
    uint8_t c = p[i];
    if (c < 0x80) {
        cp = c;
        i += 1;
        return true;
    }
    if ((c & 0xE0) == 0xC0) {
        if (i + 1 >= n || (p[i + 1] & 0xC0) != 0x80) return false;
        cp = ((uint32_t)(c & 0x1F) << 6) | (uint32_t)(p[i + 1] & 0x3F);
        if (cp < 0x80) return false;
        i += 2;
        return true;
    }
    if ((c & 0xF0) == 0xE0) {
        if (i + 2 >= n || (p[i + 1] & 0xC0) != 0x80 || (p[i + 2] & 0xC0) != 0x80) return false;
        cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(p[i + 1] & 0x3F) << 6) | (uint32_t)(p[i + 2] & 0x3F);
        if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        i += 3;
        return true;
    }
    if ((c & 0xF8) == 0xF0) {
        if (i + 3 >= n || (p[i + 1] & 0xC0) != 0x80 || (p[i + 2] & 0xC0) != 0x80 || (p[i + 3] & 0xC0) != 0x80) return false;
        cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(p[i + 1] & 0x3F) << 12) |
             ((uint32_t)(p[i + 2] & 0x3F) << 6) | (uint32_t)(p[i + 3] & 0x3F);
        if (cp < 0x10000 || cp > 0x10FFFF) return false;
        i += 4;
        return true;
    }
    return false;
}

// Heuristic detector for corrupted / mojibake UTF-8 prompt transcripts (malformed UTF-8, C0/C1 control chars,
// U+FFFD replacement chars, or Private Use Area codepoints commonly produced by Big5/CP950 damage).
// Explicit --mode zero_shot overrides this heuristic.
inline bool cv3_is_corrupted_prompt_text(const std::string& s) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        uint32_t cp = 0;
        if (!cv3_decode_utf8_scalar(p, n, i, cp)) return true;
        if ((cp < 0x20 && cp != 0x09 && cp != 0x0A && cp != 0x0D) ||
            (cp >= 0x7F && cp <= 0x9F) ||
            cp == 0xFFFD ||
            (cp >= 0xE000 && cp <= 0xF8FF) ||
            (cp >= 0xF0000 && cp <= 0x10FFFF)) {
            return true;
        }
    }
    return false;
}

inline PromptSpeechData load_prompt_speech_gguf(const std::string& path) {
    GgufFileView gg;
    gg.open(path);

    PromptSpeechData out;
    bool has_feat = false, has_emb = false, has_toks = false, has_text = false;
    uint32_t emb_rows = 0, emb_cols = 0;

    for (const auto& ti : gg.tensors) {
        if (ti.name == "feat") {
            if (ti.ndims != 2 || ti.type != 0 /* F32 */ || ti.ne[0] != 80 || ti.ne[1] == 0)
                throw std::runtime_error("Prompt GGUF invalid 'feat' tensor shape/dtype");
            out.mel_dim  = static_cast<uint32_t>(ti.ne[0]);
            out.mel_len1 = static_cast<uint32_t>(ti.ne[1]);
            size_t n = static_cast<size_t>(out.mel_dim) * out.mel_len1;
            const uint8_t* dp = gg.tensor_bytes(ti, n * sizeof(float));
            out.feat.resize(n);
            std::memcpy(out.feat.data(), dp, n * sizeof(float));
            for (float v : out.feat) if (!std::isfinite(v)) throw std::runtime_error("Prompt GGUF non-finite 'feat'");
            has_feat = true;
        } else if (ti.name == "embedding") {
            if (ti.type != 0 /* F32 */)
                throw std::runtime_error("Prompt GGUF invalid 'embedding' dtype");
            size_t n = GgufFileView::checked_nelements(ti);
            if (n != 192)
                throw std::runtime_error("Prompt GGUF 'embedding' must have 192 floats");
            emb_cols = static_cast<uint32_t>(ti.ne[0]);
            emb_rows = static_cast<uint32_t>(ti.ndims >= 2 ? ti.ne[1] : 1);
            const uint8_t* dp = gg.tensor_bytes(ti, n * sizeof(float));
            out.embedding.resize(n);
            std::memcpy(out.embedding.data(), dp, n * sizeof(float));
            for (float v : out.embedding) if (!std::isfinite(v)) throw std::runtime_error("Prompt GGUF non-finite 'embedding'");
            has_emb = true;
        } else if (ti.name == "tokens") {
            if (ti.ndims != 1 || ti.type != 26 /* GGML_TYPE_I32 */)
                throw std::runtime_error("Prompt GGUF invalid 'tokens' shape/dtype");
            size_t n = static_cast<size_t>(ti.ne[0]);
            const uint8_t* dp = gg.tensor_bytes(ti, n * sizeof(int32_t));
            out.tokens.resize(n);
            std::memcpy(out.tokens.data(), dp, n * sizeof(int32_t));
            for (int32_t tok : out.tokens) {
                if (tok < 0 || tok >= 6561)
                    throw std::runtime_error("Prompt GGUF speech token out of range [0, 6560]");
            }
            has_toks = true;
        } else if (ti.name == "text") {
            if (ti.ndims != 1 || ti.type != 24 /* GGML_TYPE_I8 */)
                throw std::runtime_error("Prompt GGUF invalid 'text' shape/dtype");
            size_t n = static_cast<size_t>(ti.ne[0]);
            const uint8_t* dp = gg.tensor_bytes(ti, n);
            out.text.assign(reinterpret_cast<const char*>(dp), n);
            has_text = true;
        }
    }

    if (!has_feat || !has_emb || !has_toks || !has_text)
        throw std::runtime_error("Prompt GGUF missing required tensor(s): feat/embedding/tokens/text");

    // Verify optional official CRC32 metadata if present (matches cosyvoice-prompt.cpp:36-100)
    auto cit = gg.kv_u32.find("crc32");
    if (cit != gg.kv_u32.end()) {
        uint32_t text_len = static_cast<uint32_t>(out.text.size());
        uint32_t feat_shape[2] = { out.mel_len1, out.mel_dim };
        uint32_t emb_shape[2]  = { emb_rows, emb_cols };
        uint32_t tok_len = static_cast<uint32_t>(out.tokens.size());
        uint32_t crc = cv3_crc32_update(out.text.data(), out.text.size(), 0);
        crc = cv3_crc32_update(&text_len, sizeof(text_len), crc);
        crc = cv3_crc32_update(out.feat.data(), out.feat.size() * sizeof(float), crc);
        crc = cv3_crc32_update(feat_shape, sizeof(feat_shape), crc);
        crc = cv3_crc32_update(out.embedding.data(), out.embedding.size() * sizeof(float), crc);
        crc = cv3_crc32_update(emb_shape, sizeof(emb_shape), crc);
        crc = cv3_crc32_update(out.tokens.data(), out.tokens.size() * sizeof(int32_t), crc);
        crc = cv3_crc32_update(&tok_len, sizeof(tok_len), crc);
        if (crc != cit->second)
            throw std::runtime_error("Prompt GGUF CRC32 checksum mismatch");
    }

    if (!out.text.empty() && cv3_is_corrupted_prompt_text(out.text)) {
        std::fprintf(stderr, "[WARN] Prompt GGUF embedded transcript triggered mojibake/PUA heuristic; auto mode will fall back to cross_lingual (pass --mode zero_shot to override).\n");
    }

    return out;
}

// ============================================================================
// Runtime Voice Overlay (.gguf, cosyvoice3-voice-overlay-v1) Loader
// Strict parity with official cosyvoice-voice-overlay.cpp (no silent skips!)
// ============================================================================
struct VoiceOverlayEdit {
    std::string target_name;
    bool is_replacement = false;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    float scale = 1.0f;
    uint32_t rep_ndims = 0;
    uint64_t rep_ne[4] = {1, 1, 1, 1};
    uint32_t rep_ggml_type = 0; // 0=F32, 1=F16
    std::vector<float> a;   // [rank, in_dim]
    std::vector<float> b;   // [out_dim, rank]
    std::vector<float> rep; // full-tensor override values in FP32
};

struct VoiceOverlayData {
    std::string voice_name;
    float default_scale = 1.0f;
    std::vector<VoiceOverlayEdit> edits;
};

inline VoiceOverlayData load_voice_overlay_gguf(const std::string& path, float user_scale = 1.0f) {
    if (!std::isfinite(user_scale) || user_scale <= 0.0f)
        throw std::runtime_error("voice overlay: scale must be finite and positive");

    GgufFileView gg;
    gg.open(path);

    auto get_s = [&](const char* k) -> std::string {
        auto tit = gg.kv_types.find(k);
        if (tit == gg.kv_types.end()) return {};
        if (tit->second != 8u /* GGUF_TYPE_STRING */)
            throw std::runtime_error(std::string("voice overlay: metadata must be a string: ") + k);
        return gg.kv_str.at(k);
    };
    auto get_scale = [&](const std::string& k) -> float {
        auto tit = gg.kv_types.find(k);
        if (tit == gg.kv_types.end()) return 1.0f;
        if (tit->second != 6u /* GGUF_TYPE_FLOAT32 */)
            throw std::runtime_error("voice overlay: scale metadata must be float32: " + k);
        float v = gg.kv_f32.at(k);
        if (!std::isfinite(v))
            throw std::runtime_error("voice overlay: scale metadata is not finite: " + k);
        return v;
    };
    if (get_s("general.architecture") != "cosyvoice3-voice-overlay" ||
        get_s("cosyvoice.overlay.format") != "cosyvoice3-voice-overlay-v1") {
        throw std::runtime_error("voice overlay: unsupported architecture or format");
    }
    std::string base_arch = get_s("cosyvoice.overlay.base_architecture");
    if (!base_arch.empty() && base_arch != "cosyvoice3-2512")
        throw std::runtime_error("voice overlay: base architecture mismatch: " + base_arch);

    float default_scale = get_scale("cosyvoice.overlay.default_scale");
    float global_scale = user_scale * default_scale;
    if (!std::isfinite(global_scale) || gg.tensors.empty())
        throw std::runtime_error("voice overlay: invalid effective scale or empty tensor inventory");

    auto read_f32_finite = [&](const GgufTensorInfo& ti) -> std::vector<float> {
        if (ti.type != 0 && ti.type != 1)
            throw std::runtime_error("voice overlay: unsupported tensor dtype: " + ti.name);
        size_t n = GgufFileView::checked_nelements(ti);
        if (n == 0) throw std::runtime_error("voice overlay: empty tensor: " + ti.name);
        size_t elem_sz = (ti.type == 0) ? sizeof(float) : sizeof(__half);
        const uint8_t* dp = gg.tensor_bytes(ti, n * elem_sz);
        std::vector<float> v(n);
        if (ti.type == 0) {
            std::memcpy(v.data(), dp, n * sizeof(float));
        } else {
            const __half* hp = reinterpret_cast<const __half*>(dp);
            for (size_t i = 0; i < n; ++i) v[i] = __half2float(hp[i]);
        }
        for (float fv : v) {
            if (!std::isfinite(fv))
                throw std::runtime_error("voice overlay: non-finite data in " + ti.name);
        }
        return v;
    };

    struct PendingEdit {
        bool has_a = false, has_b = false, has_rep = false;
        int rank_a = 0, rank_b = 0;
        VoiceOverlayEdit ed;
    };
    std::unordered_map<std::string, PendingEdit> map;

    for (const auto& ti : gg.tensors) {
        const bool is_a = (ti.name.size() > 7 && ti.name.compare(ti.name.size() - 7, 7, ".lora_a") == 0);
        const bool is_b = (ti.name.size() > 7 && ti.name.compare(ti.name.size() - 7, 7, ".lora_b") == 0);
        const std::string tgt = (is_a || is_b) ? ti.name.substr(0, ti.name.size() - 7) : ti.name;
        auto& pe = map[tgt];
        pe.ed.target_name = tgt;

        if (is_a) {
            if (pe.has_a) throw std::runtime_error("voice overlay: duplicate tensor: " + ti.name);
            if (ti.ndims != 2) throw std::runtime_error("voice overlay: lora_a must be 2D: " + ti.name);
            pe.has_a = true;
            pe.ed.in_dim = static_cast<int>(ti.ne[0]);
            pe.rank_a    = static_cast<int>(ti.ne[1]);
            pe.ed.a      = read_f32_finite(ti);
        } else if (is_b) {
            if (pe.has_b) throw std::runtime_error("voice overlay: duplicate tensor: " + ti.name);
            if (ti.ndims != 2) throw std::runtime_error("voice overlay: lora_b must be 2D: " + ti.name);
            pe.has_b = true;
            pe.rank_b     = static_cast<int>(ti.ne[0]);
            pe.ed.out_dim = static_cast<int>(ti.ne[1]);
            pe.ed.b       = read_f32_finite(ti);
        } else {
            if (pe.has_rep) throw std::runtime_error("voice overlay: duplicate tensor: " + ti.name);
            pe.has_rep = true;
            pe.ed.is_replacement = true;
            pe.ed.rep_ndims = ti.ndims;
            for (int d = 0; d < 4; ++d) pe.ed.rep_ne[d] = ti.ne[d];
            pe.ed.rep_ggml_type = ti.type;
            pe.ed.rep = read_f32_finite(ti);
        }
    }

    VoiceOverlayData out;
    out.voice_name = get_s("cosyvoice.overlay.voice_name");
    out.default_scale = default_scale;

    for (auto& [tgt, pe] : map) {
        if (pe.has_rep) {
            if (pe.has_a || pe.has_b)
                throw std::runtime_error("voice overlay: mixes full override and LoRA for " + tgt);
            out.edits.push_back(std::move(pe.ed));
        } else {
            if (!pe.has_a || !pe.has_b || pe.rank_a <= 0 || pe.rank_a != pe.rank_b ||
                pe.ed.in_dim <= 0 || pe.ed.out_dim <= 0) {
                throw std::runtime_error("voice overlay: missing factor or incompatible LoRA shape for " + tgt);
            }
            pe.ed.rank = pe.rank_a;
            float t_scale = get_scale("cosyvoice.overlay.tensor_scale." + tgt);
            if (!std::isfinite(global_scale * t_scale))
                throw std::runtime_error("voice overlay: non-finite effective scale for " + tgt);
            pe.ed.scale = global_scale * t_scale;
            out.edits.push_back(std::move(pe.ed));
        }
    }
    return out;
}
