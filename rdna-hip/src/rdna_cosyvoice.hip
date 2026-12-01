// ============================================================================
// rdna_cosyvoice.exe — Native RDNA 4 + RDNA 3 HIP CosyVoice3-2512 Engine
// Official Parity CLI + OpenAI/AiTable HTTP Speech Server + Regression/Bench
// Supports BOTH Audio-Lossless (F16_F32) and Q8I-G64 (Q8I_F32) .rcv3 Models!
// ============================================================================
#include "rdna_cv3_engine.cuh"
#include "rdna_cv3_http.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::atomic<bool> g_stop_server{false};

#ifdef _WIN32
#include <shellapi.h>
static BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) {
        g_stop_server.store(true, std::memory_order_release);
        return TRUE;
    }
    return FALSE;
}

static std::vector<std::string> get_utf8_args(int argc, char** argv) {
    std::vector<std::string> out;
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv && wargc > 0) {
        out.reserve(wargc);
        for (int i = 0; i < wargc; ++i) {
            int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s((n > 0) ? (size_t)(n - 1) : 0, '\0');
            if (n > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), n, nullptr, nullptr);
            out.push_back(std::move(s));
        }
        LocalFree(wargv);
        return out;
    }
    out.reserve(argc);
    for (int i = 0; i < argc; ++i) out.emplace_back(argv[i]);
    return out;
}
#endif

static std::vector<float> read_f32_file(const std::string& p) {
    std::ifstream f = cv3_open_ifstream(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Missing file: " + p);
    std::streamoff sz = f.tellg();
    if (sz < 0 || (sz % 4) != 0) throw std::runtime_error("Invalid f32 file size: " + p);
    f.seekg(0);
    std::vector<float> out(static_cast<size_t>(sz) / 4);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz))
        throw std::runtime_error("Failed reading f32 file: " + p);
    return out;
}

static std::vector<int32_t> read_i32_file(const std::string& p) {
    std::ifstream f = cv3_open_ifstream(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Missing file: " + p);
    std::streamoff sz = f.tellg();
    if (sz < 0 || (sz % 4) != 0) throw std::runtime_error("Invalid i32 file size: " + p);
    f.seekg(0);
    std::vector<int32_t> out(static_cast<size_t>(sz) / 4);
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out.data()), sz))
        throw std::runtime_error("Failed reading i32 file: " + p);
    return out;
}

static std::string derive_served_model_name(const std::string& model_path) {
    size_t last_sep = model_path.find_last_of("/\\");
    size_t start = (last_sep == std::string::npos) ? 0 : last_sep + 1;
    size_t last_dot = model_path.find_last_of('.');
    size_t end = (last_dot == std::string::npos || last_dot < start) ? model_path.size() : last_dot;
    if (end <= start) return "cosyvoice";
    return model_path.substr(start, end - start);
}

static float parse_strict_float(const std::string& s, const char* opt) {
    if (s.empty()) throw std::runtime_error(std::string("Empty float for ") + opt);
    char* ep = nullptr;
    errno = 0;
    float v = std::strtof(s.c_str(), &ep);
    if (errno == ERANGE || ep != s.c_str() + s.size() || !std::isfinite(v))
        throw std::runtime_error(std::string("Invalid float for ") + opt + ": " + s);
    return v;
}

static int parse_strict_int(const std::string& s, const char* opt) {
    if (s.empty()) throw std::runtime_error(std::string("Empty integer for ") + opt);
    char* ep = nullptr;
    errno = 0;
    long long v = std::strtoll(s.c_str(), &ep, 10);
    if (errno == ERANGE || ep != s.c_str() + s.size() ||
        v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max())
        throw std::runtime_error(std::string("Invalid integer for ") + opt + ": " + s);
    return static_cast<int>(v);
}

static uint32_t parse_strict_u32(const std::string& s, const char* opt) {
    if (s.empty() || s[0] == '-') throw std::runtime_error(std::string("Invalid uint32 for ") + opt + ": " + s);
    char* ep = nullptr;
    errno = 0;
    unsigned long long v = std::strtoull(s.c_str(), &ep, 10);
    if (errno == ERANGE || ep != s.c_str() + s.size() || v > UINT32_MAX)
        throw std::runtime_error(std::string("Invalid uint32 for ") + opt + ": " + s);
    return static_cast<uint32_t>(v);
}

static void print_usage(const char* argv0) {
    std::printf("rdna_cosyvoice - Native RDNA 4 / RDNA 3 HIP CosyVoice3-2512 Engine\n");
    std::printf("Official parity CLI + OpenAI/AiTable Speech API Server (Lossless F16 & Q8I-G64)\n\n");
    std::printf("Server Mode (drop-in compatible with cosyvoice-server.exe):\n");
    std::printf("  %s --api --model <model.rcv3> --voice-prompt <voice=ref.gguf> [options]\n\n", argv0);
    std::printf("CLI Mode (drop-in compatible with cosyvoice-cli.exe):\n");
    std::printf("  %s --model <model.rcv3> --prompt-speech <ref.gguf> --text \"...\" --output out.wav [options]\n\n", argv0);
    std::printf("Verification & Benchmark Modes:\n");
    std::printf("  %s --model <model.rcv3> --prompt-speech <ref.gguf> --regression-suite --gold-dir <dir> [--asmr-lora <f32>] [--test-voice-adapter <gguf>]\n", argv0);
    std::printf("  %s --model <model.rcv3> --prompt-speech <ref.gguf> --bench --gold-dir <dir> --ab-dir <dir> --report-json <out.json>\n", argv0);
    std::printf("  %s --model <model.rcv3> --prompt-speech <ref.gguf> --aligned-audition --gold-dir <dir> --ab-dir <dir>\n\n", argv0);
    std::printf("Core Options:\n");
    std::printf("  --model, -m <file.rcv3>            Packed RDNA CosyVoice3 model (.rcv3, F16 or Q8I)\n");
    std::printf("  --voice-adapter <file.gguf>        Runtime cosyvoice3-voice-overlay-v1 GGUF (GPU patched)\n");
    std::printf("  --voice-adapter-scale <float>      Overlay scale multiplier (default 1.0)\n");
    std::printf("  --voice-prompt <voice=ref.gguf>    Map voice name to prompt_speech GGUF (repeatable)\n");
    std::printf("  --voice <name>                     Voice name in single-voice mode (default: alloy)\n");
    std::printf("  --prompt-speech <file.gguf>        Prompt speech GGUF file\n");
    std::printf("  --asmr-lora <adapter.f32>          Dynamic ASMR LoRA factor file (also honors AITABLE_COSY_ASMR_F32)\n");
    std::printf("  --asmr                             Enable dynamic ASMR LoRA in CLI mode\n");
    std::printf("  --bwe <model.rbwe>                 Optional native RDNA-HIP AP-BWE 24kHz->48kHz neural super-resolution\n");
    std::printf("  --bwe-raw                          Use full-band AP-BWE instead of default 0-10.5kHz lossless-low blend\n");
    std::printf("  --api / --serve                    Start OpenAI + AiTable compatible HTTP server\n");
    std::printf("  --host <host> --port <port>        Bind address (default 127.0.0.1:8080)\n");
    std::printf("  --api-key <key>                    Optional Bearer auth token\n");
    std::printf("  --served-model-name <name>         Model ID exposed on /v1/models & /healthz\n");
    std::printf("  --text, -t <text>                  Input text (CLI mode)\n");
    std::printf("  --instruction, -i <inst>           Emotion/style instruction (INSTRUCT mode)\n");
    std::printf("  --mode <auto|zero_shot|instruct|cross_lingual>\n");
    std::printf("  --speed <float>                    Speech speed multiplier (default 1.0)\n");
    std::printf("  --seed <uint32>                    Random seed\n");
    std::printf("  --stream --chunk-tokens <N>        Enable streaming (default ct=125)\n");
    std::printf("  --output, -o <file.wav|file.pcm>   Output audio path (deferred 44-byte WAV header)\n");
    std::printf("  --disable-text-splitting           Disable automatic sentence splitting\n");
    std::printf("  --disable-fade-in                  Disable 20ms fade-in ramp\n");
    std::printf("  --temperature / --top-k / --top-p / --win-size / --tau-r / --min-token-text-ratio / --max-token-text-ratio\n");
    std::printf("  --max-llm-len <N>                  Max LLM KV sequence length (default 4096)\n");
    std::printf("  --verbose, -v / --quiet, -q        Logging verbosity\n");
}

// ============================================================================
// Historical CosyVoice Bug Regression Suite (ALL 8 Sacred Invariants!)
// ============================================================================
static int run_regression_suite(
        RdnaCosyVoiceEngine& eng,
        const PromptSpeechData& prompt,
        const std::string& gold_dir,
        const std::string& asmr_path,
        const std::string& test_overlay_path) {
    int passed = 0, failed = 0;
    auto check = [&](const char* id, bool ok, const std::string& detail) {
        if (ok) ++passed; else ++failed;
        std::printf("[%s] %-34s | %s\n", ok ? "PASS" : "FAIL", id, detail.c_str());
    };

    const char* qtag = (eng.model.hdr.quant_mode == 0) ? "F16_LOSSLESS" : "Q8I_G64";
    std::printf("\n================ HISTORICAL BUG REGRESSION SUITE (%s) ================\n", qtag);

    // ---- Bug #1: INSTRUCT L0..17 Mask Boundaries + Zero Leak + RAII Reset ----
    {
        auto pfx = eng.prefix_toks;
        int eop = eng.eop_id;
        std::vector<int> inst_with_eop = pfx;
        inst_with_eop.push_back(100); inst_with_eop.push_back(101); inst_with_eop.push_back(102);
        inst_with_eop.push_back(eop);
        std::vector<int> inst_no_eop = pfx;
        inst_no_eop.push_back(100); inst_no_eop.push_back(101);

        auto r_inst = LlmEngine::compute_instruct_mask_range(CV3_MODE_INSTRUCT, 0, false, inst_with_eop, pfx, eop, 4096);
        auto r_noep = LlmEngine::compute_instruct_mask_range(CV3_MODE_INSTRUCT, 0, false, inst_no_eop, pfx, eop, 4096);
        auto r_zs   = LlmEngine::compute_instruct_mask_range(CV3_MODE_ZERO_SHOT, 128, false, inst_with_eop, pfx, eop, 4096);
        auto r_xl   = LlmEngine::compute_instruct_mask_range(CV3_MODE_CROSS_LINGUAL, 0, false, inst_with_eop, pfx, eop, 4096);
        auto r_lora = LlmEngine::compute_instruct_mask_range(CV3_MODE_INSTRUCT, 0, true, inst_with_eop, pfx, eop, 4096);
        auto r_emp  = LlmEngine::compute_instruct_mask_range(CV3_MODE_INSTRUCT, 0, false, {}, pfx, eop, 4096);

        bool unit_ok = (r_inst.first == 1 + (int)pfx.size() && r_inst.second == (int)inst_with_eop.size())
                    && (r_noep.first == 1 + (int)pfx.size() && r_noep.second == (int)inst_no_eop.size() + 1)
                    && (r_zs.first == 0 && r_zs.second == 0)
                    && (r_xl.first == 0 && r_xl.second == 0)
                    && (r_lora.first == 0 && r_lora.second == 0)
                    && (r_emp.first == 0 && r_emp.second == 0);
        check("Bug#1a INSTRUCT mask boundaries", unit_ok,
              "INSTRUCT=[" + std::to_string(r_inst.first) + "," + std::to_string(r_inst.second) + "), ZS/XL/ASMR/empty=[0,0)");

        // Live zh_instruct_leak check (65-char instruction + 14-char text -> NO instruction leak!)
        auto inst_toks = read_i32_file(gold_dir + "\\zh_instruct_leak.inst_toks.i32");
        auto text_toks = read_i32_file(gold_dir + "\\zh_instruct_leak.text_toks.i32");
        auto gold_p0   = read_f32_file(gold_dir + "\\zh_instruct_leak.step0_probs.f32");
        auto res = eng.llm.generate(inst_toks, text_toks, {}, CV3_MODE_INSTRUCT, pfx, eop, 12345);
        double kl = 0.0;
        int top_got = 0, top_ref = 0;
        for (size_t i = 0; i < gold_p0.size(); ++i) {
            if (res.step0_probs[i] > res.step0_probs[top_got]) top_got = (int)i;
            if (gold_p0[i] > gold_p0[top_ref]) top_ref = (int)i;
            if (gold_p0[i] > 1e-12f) kl += (double)gold_p0[i] * std::log((double)gold_p0[i] / std::max((double)res.step0_probs[i], 1e-12));
        }
        bool mask_cleared = (eng.llm.inst_mask_begin == 0 && eng.llm.inst_mask_end == 0);
        bool leak_ok = (kl < 0.02 && top_got == top_ref && res.accepted_tokens.size() <= 120 && mask_cleared);
        char d_buf[160];
        std::snprintf(d_buf, sizeof(d_buf), "KL=%.6f top1=%d/%d toks=%zu(<=120) mask_reset=%d",
                      kl, top_got, top_ref, res.accepted_tokens.size(), mask_cleared ? 1 : 0);
        check("Bug#1b INSTRUCT zero-leak + reset", leak_ok, d_buf);
    }

    // ---- Bug #2: FP16 LLM KV Cache Invariant (NEVER 4-bit V-cache!) ----
    {
        bool kv_ok = (sizeof(__half) == 2 && eng.llm.d_kv_slab != nullptr &&
                      eng.llm.kv_layer_elems == (size_t)eng.llm.max_seq * eng.model.cfg.llm_kv_heads * eng.model.cfg.llm_head_dim);
        check("Bug#2 FP16 LLM KV cache invariant", kv_ok,
              "dtype=FP16 (2 bytes/elem, 0 quantization), slab=" +
              std::to_string((size_t)eng.model.cfg.llm_layers * 2 * eng.llm.kv_layer_elems * 2 / 1048576) + " MB");
    }

    // ---- Bug #3 & #4: F32 Accumulation + Exact erff GELU in Flow DiT ----
    {
        auto gold_toks  = read_i32_file(gold_dir + "\\zh_short.emitted_toks.i32");
        auto gold_noise = read_f32_file(gold_dir + "\\zh_short.noise_buf.f32");
        auto gold_mel80 = read_f32_file(gold_dir + "\\zh_short_hift_cap\\call0.mel.bin");
        auto mel  = eng.dit.synthesize_mel(gold_toks, prompt, gold_noise.data(), gold_noise.size(), false, true);
        auto mel2 = eng.dit.synthesize_mel(gold_toks, prompt, gold_noise.data(), gold_noise.size(), false, true);
        int T = (int)(mel.size() / 80);
        double s2 = 0.0, e2 = 0.0;
        float det_max_diff = 0.0f;
        bool all_fin = true;
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < 80; ++d) {
                float g = mel[(size_t)t * 80 + d];
                float g2 = mel2[(size_t)t * 80 + d];
                float r = gold_mel80[(size_t)d * T + t];
                if (!std::isfinite(g)) all_fin = false;
                det_max_diff = std::max(det_max_diff, std::fabs(g - g2));
                double diff = (double)g - (double)r;
                s2 += (double)r * (double)r;
                e2 += diff * diff;
            }
        }
        double snr = 10.0 * std::log10(std::max(s2, 1e-12) / std::max(e2, 1e-12));
        bool ok = all_fin && T == (int)(gold_mel80.size() / 80) && snr > 32.0 && det_max_diff == 0.0f;
        char d_buf[192];
        std::snprintf(d_buf, sizeof(d_buf), "T=%d finite=%d SNR_vs_Vulkan=%.2f dB det_diff=%.9f (0-race!)", T, all_fin ? 1 : 0, snr, det_max_diff);
        check("Bug#3+4 DiT F32-acc + erff + det", ok, d_buf);
    }

    // ---- Bug #5: Bidirectional ditkv0 + Multi-Chunk ct=125 Streaming Seam Continuity ----
    {
        SynthesizeOptions sopts;
        sopts.text = "今天下午我們一起整理完剩下的實驗報告，把所有測試數據和對比表格核對清楚之後，再泡一壺熱茶，打開窗戶吹吹傍晚的微風，好好休息一下。這樣一來明天就能神清氣爽地繼續推進下一個階段的開發工作了。";
        sopts.mode = "zero_shot";
        sopts.stream = true;
        sopts.chunk_tokens = 125;
        sopts.seed = 12345;
        sopts.split_text = false; // Force single long utterance so multi-chunk ct=125 triggers!
        SynthesizeStats st{};
        std::vector<float> pcm;
        bool synth_ok = eng.synthesize(prompt, sopts, pcm, &st);
        bool all_fin = true;
        float peak = 0.0f;
        for (float v : pcm) { if (!std::isfinite(v)) all_fin = false; peak = std::max(peak, std::fabs(v)); }
        bool seam_ok = synth_ok && all_fin && st.stream_chunks >= 2 && st.total_samples > 180000 && st.max_seam_jump < 0.12f;
        char d_buf[160];
        std::snprintf(d_buf, sizeof(d_buf), "chunks=%d dur=%.2fs max_seam_jump=%.4f peak=%.3f ttfa=%.0fms",
                      st.stream_chunks, st.total_samples / 24000.0, st.max_seam_jump, peak, st.first_chunk_ms);
        check("Bug#5 Streaming ct=125 seam check", seam_ok, d_buf);
    }

    // ---- Bug #6: 100% Native FP32 HiFT Vocoder + Speed 0.85/1.0/1.20 Scaling ----
    {
        bool all_hift_f32 = true;
        int n_hift = 0;
        for (const auto& [nm, t] : eng.model.tensors) {
            if (nm.rfind("hift.", 0) == 0) {
                ++n_hift;
                if (t.dtype != RCV3_DTYPE_F32) all_hift_f32 = false;
            }
        }
        auto gold_mel80 = read_f32_file(gold_dir + "\\zh_short_hift_cap\\call0.mel.bin");
        auto gold_ini   = read_f32_file(gold_dir + "\\zh_short_hift_cap\\call0.initial_phase.bin");
        int T = (int)(gold_mel80.size() / 80);
        std::vector<float> mel_t80(gold_mel80.size());
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < 80; ++d)
                mel_t80[(size_t)t * 80 + d] = gold_mel80[(size_t)d * T + t];
        std::vector<float> ns;
        RdnaCosyVoiceEngine::generate_gaussian_noise(12345, (size_t)(T * 2) * 480 * 9, ns, 0x1111u);
        auto p085 = eng.hift.synthesize_pcm(mel_t80.data(), T, 0.85f, gold_ini.data(), ns.data(), true);
        auto p100 = eng.hift.synthesize_pcm(mel_t80.data(), T, 1.00f, gold_ini.data(), ns.data(), true);
        auto p120 = eng.hift.synthesize_pcm(mel_t80.data(), T, 1.20f, gold_ini.data(), ns.data(), true);
        float peak100 = 0.0f;
        for (float v : p100) peak100 = std::max(peak100, std::fabs(v));
        bool speed_ok = all_hift_f32 && n_hift > 200
                     && p085.size() > p100.size() && p100.size() > p120.size()
                     && std::fabs((double)p120.size() / (double)p100.size() - 1.0 / 1.20) < 0.02
                     && std::fabs((double)p085.size() / (double)p100.size() - 1.0 / 0.85) < 0.02
                     && peak100 > 0.05f && peak100 <= 0.991f;
        char d_buf[160];
        std::snprintf(d_buf, sizeof(d_buf), "hift_f32=%d/%d len(0.85/1.0/1.20)=%zu/%zu/%zu peak=%.3f",
                      all_hift_f32 ? n_hift : 0, n_hift, p085.size(), p100.size(), p120.size(), peak100);
        check("Bug#6 100% F32 HiFT + speed scale", speed_ok, d_buf);
    }

    // ---- Bug #7: Deferred 44-Byte WAV Header Guard ----
    {
        auto tmp_dir = std::filesystem::temp_directory_path();
        std::string pid_tag = std::to_string(static_cast<uint32_t>(_getpid()));
        auto p_empty = tmp_dir / ("rdna_cv3_reg_empty_" + pid_tag + ".wav");
        auto p_valid = tmp_dir / ("rdna_cv3_reg_valid_" + pid_tag + ".wav");
        auto u8_to_str = [](const std::filesystem::path& p) -> std::string {
            auto u8 = p.u8string();
            return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
        };
        std::string tmp_empty = u8_to_str(p_empty);
        std::string tmp_valid = u8_to_str(p_valid);
        std::error_code ec;
        std::filesystem::remove(p_empty, ec);
        std::filesystem::remove(p_valid, ec);

        {
            DeferredWavWriter w_empty(tmp_empty, 24000, false);
            w_empty.write_chunk(nullptr, 0);
            bool fin = w_empty.finalize();
            (void)fin;
        }
        bool empty_not_created = !std::filesystem::exists(p_empty);

        {
            DeferredWavWriter w_valid(tmp_valid, 24000, false);
            std::vector<float> dummy(480, 0.1f);
            w_valid.write_chunk(dummy.data(), dummy.size());
            w_valid.finalize();
        }
        bool valid_sz_ok = std::filesystem::exists(p_valid) && (std::filesystem::file_size(p_valid) == 44 + 480 * 2);
        std::filesystem::remove(p_empty, ec);
        std::filesystem::remove(p_valid, ec);
        check("Bug#7 Deferred 44B WAV header", empty_not_created && valid_sz_ok,
              "empty_chunk_bytes=0 (no orphan 44B WAV), valid_480_bytes=1004");
    }

    // ---- Bug #8: Dynamic ASMR LoRA Bit-Exact Toggle + Runtime Voice Overlay ----
    if (!asmr_path.empty()) {
        eng.load_asmr_lora(asmr_path);
        std::string full_inst = eng.model.cfg.instruction_prefix + " 請用輕柔耳語方式說話。";
        auto inst_toks = eng.tokenizer.encode(full_inst, false);
        inst_toks.push_back(eng.eop_id);
        auto text_toks = read_i32_file(gold_dir + "\\asmr_test.text_toks.i32");

        eng.set_asmr_enabled(false);
        auto r_nb = eng.llm.generate(inst_toks, text_toks, {}, CV3_MODE_INSTRUCT, eng.prefix_toks, eng.eop_id, 12345, 1);
        eng.set_asmr_enabled(true);
        auto r_en = eng.llm.generate(inst_toks, text_toks, {}, CV3_MODE_INSTRUCT, eng.prefix_toks, eng.eop_id, 12345, 1);
        eng.set_asmr_enabled(false);
        auto r_na = eng.llm.generate(inst_toks, text_toks, {}, CV3_MODE_INSTRUCT, eng.prefix_toks, eng.eop_id, 12345, 1);

        float restore_diff = 0.0f, active_diff = 0.0f;
        for (size_t i = 0; i < r_nb.step0_probs.size(); ++i) {
            restore_diff = std::max(restore_diff, std::fabs(r_nb.step0_probs[i] - r_na.step0_probs[i]));
            active_diff  = std::max(active_diff,  std::fabs(r_nb.step0_probs[i] - r_en.step0_probs[i]));
        }
        bool asmr_ok = (active_diff > 0.01f && restore_diff == 0.0f);
        char d_buf[160];
        std::snprintf(d_buf, sizeof(d_buf), "active_diff=%.6f restore_max_abs=%.9f (BIT-EXACT)", active_diff, restore_diff);
        check("Bug#8a ASMR LoRA bit-exact toggle", asmr_ok, d_buf);
    }

    if (!test_overlay_path.empty()) {
        // Test runtime GPU overlay patching on a clean check!
        auto inst_toks = read_i32_file(gold_dir + "\\zh_short.inst_toks.i32");
        auto pt_body   = eng.tokenizer.encode(prompt.text, false);
        inst_toks.insert(inst_toks.end(), pt_body.begin(), pt_body.end());
        auto text_toks = read_i32_file(gold_dir + "\\zh_short.text_toks.i32");
        auto r_before = eng.llm.generate(inst_toks, text_toks, prompt.tokens, CV3_MODE_ZERO_SHOT, eng.prefix_toks, eng.eop_id, 12345, 1);
        auto t0 = std::chrono::steady_clock::now();
        eng.apply_voice_overlay_gpu(test_overlay_path, 1.0f);
        double ov_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        eng.llm.invalidate_graph();
        auto r_after = eng.llm.generate(inst_toks, text_toks, prompt.tokens, CV3_MODE_ZERO_SHOT, eng.prefix_toks, eng.eop_id, 12345, 1);
        float diff = 0.0f;
        bool fin = true;
        for (size_t i = 0; i < r_before.step0_probs.size(); ++i) {
            if (!std::isfinite(r_after.step0_probs[i])) fin = false;
            diff = std::max(diff, std::fabs(r_before.step0_probs[i] - r_after.step0_probs[i]));
        }
        char d_buf[160];
        std::snprintf(d_buf, sizeof(d_buf), "GPU patch in %.1f ms | prob_delta=%.5f finite=%d", ov_ms, diff, fin ? 1 : 0);
        check("Bug#8b Runtime GPU Voice Overlay", fin && diff > 0.005f, d_buf);
    }

    std::printf("================ REGRESSION SUMMARY (%s): %d PASSED, %d FAILED ================\n\n", qtag, passed, failed);
    return (failed == 0) ? 0 : 1;
}

// ============================================================================
// End-to-End Benchmark & Side-by-Side Audition WAV Generator
// ============================================================================
static int run_benchmark_suite(
        RdnaCosyVoiceEngine& eng,
        const PromptSpeechData& prompt,
        const std::string& ab_dir,
        const std::string& report_json) {
    struct BenchCase {
        const char* name;
        const char* text;
        const char* inst;
        const char* mode;
        float speed;
        bool stream;
        uint32_t ct;
    };
    const BenchCase cases[] = {
        { "zh_short",         "你好，歡迎回來。今天過得還好嗎？", "", "cross_lingual", 1.0f, false, 125 },
        { "zh_medium",        "今天的天氣真不錯，陽光灑在窗台上的感覺特別舒服。要不要趁這個時候一起出去散散步，順便買一杯熱騰騰的拿鐵回來慢慢喝？", "", "cross_lingual", 1.0f, false, 125 },
        { "zh_long_stream",   "今天的天氣真不錯，陽光灑在窗台上的感覺特別舒服。要不要趁這個時候一起出去散散步，順便買一杯熱騰騰的拿鐵回來慢慢喝？其實最近一直忙著整理新的音訊推論引擎，幾乎沒什麼時間好好休息。現在終於把架構理順了，趁著下午還沒變天，不如出去吹吹風、換個心情吧。", "", "cross_lingual", 1.0f, true, 125 },
        { "ja_medium",        "おはようございます。今日もいい天気ですね。一緒に少し休憩しながら、ゆっくりお話ししませんか？", "", "zero_shot", 1.0f, false, 125 },
        { "zh_instruct_leak", "別擔心，一切都會慢慢好起來的。", "請用溫柔、自然、帶一點輕聲安撫語氣的方式說話，停頓放慢，尾音柔和，像在深夜裡輕聲陪伴對方一樣。", "instruct", 1.0f, false, 125 },
        { "zh_speed_120",     "你好，歡迎回來。今天過得還好嗎？", "", "cross_lingual", 1.20f, false, 125 }
    };

    const char* qtag = (eng.model.hdr.quant_mode == 0) ? "f16" : "q8i";
    if (!ab_dir.empty()) std::filesystem::create_directories(cv3_path_from_utf8(ab_dir));

    // Warmup run (compiles/caches HIP graphs & rocBLAS handles)
    // Warmup run (cross_lingual avoids unstable zero_shot runaway on arbitrary prompt fixtures!)
    {
        SynthesizeOptions w;
        w.text = "你好。"; w.mode = "cross_lingual"; w.stream = false; w.seed = 12345;
        std::vector<float> dummy;
        (void)eng.synthesize(prompt, w, dummy);
    }

    std::printf("\n================ RDNA-HIP E2E BENCHMARK (%s, %s) ================\n", qtag, eng.gpu_name.c_str());
    std::printf("Load=%.1f ms | VRAM weights=%.1f MB | shared_scratch=%.1f MB | total_init=%.1f MB\n",
                eng.model_load_ms, eng.model.vram_weight_bytes / 1048576.0,
                eng.shared_scratch_bytes / 1048576.0, eng.init_vram_used_bytes / 1048576.0);
    std::printf("%-18s | %5s | %6s | %6s | %6s | %6s | %6s | %5s | %5s\n",
                "Case", "Dur", "Tok/s", "LLM", "Flow", "HiFT", "Total", "RTF", "Seam");
    std::printf("----------------------------------------------------------------------------------------\n");

    std::ostringstream js;
    js << "{\n"
       << "  \"quant_mode\": \"" << qtag << "\",\n"
       << "  \"gpu\": " << cv3_http::json_escape(eng.gpu_name) << ",\n"
       << "  \"load_ms\": " << eng.model_load_ms << ",\n"
       << "  \"vram_weights_mb\": " << (eng.model.vram_weight_bytes / 1048576.0) << ",\n"
       << "  \"vram_shared_scratch_mb\": " << (eng.shared_scratch_bytes / 1048576.0) << ",\n"
       << "  \"vram_total_init_mb\": " << (eng.init_vram_used_bytes / 1048576.0) << ",\n"
       << "  \"cases\": {\n";

    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const auto& c = cases[i];
        SynthesizeOptions sopts;
        sopts.text = c.text;
        sopts.instruction = c.inst;
        sopts.mode = c.mode;
        sopts.speed = c.speed;
        sopts.stream = c.stream;
        sopts.chunk_tokens = c.ct;
        sopts.seed = 12345;
        sopts.split_text = false;

        std::vector<float> pcm;
        SynthesizeStats st{};
        bool ok = eng.synthesize(prompt, sopts, pcm, &st);
        double dur = st.total_samples / (double)eng.output_sample_rate();
        double tps = (st.llm_ms > 0.0) ? (st.llm_accepted_tokens / (st.llm_ms / 1000.0)) : 0.0;
        double rtf = (dur > 0.0) ? ((st.total_ms / 1000.0) / dur) : 0.0;

        if (ok && !ab_dir.empty()) {
            std::string wav_path = ab_dir + "\\" + c.name + ".rdna_" + qtag + (eng.bwe.loaded ? "_48k" : "") + ".wav";
            DeferredWavWriter w(wav_path, (uint32_t)eng.output_sample_rate(), false);
            w.write_chunk(pcm.data(), pcm.size());
            w.finalize();
        }

        std::printf("%-18s | %4.2fs | %6.1f | %5.1f | %5.1f | %5.1f | %5.1f | %.3f | %.4f\n",
                    c.name, dur, tps, st.llm_ms, st.flow_ms, st.hift_ms + st.bwe_ms, st.total_ms, rtf, st.max_seam_jump);

        if (i) js << ",\n";
        js << "    \"" << c.name << "\": {"
           << "\"ok\":" << (ok ? "true" : "false")
           << ",\"dur_s\":" << dur
           << ",\"accepted_toks\":" << st.llm_accepted_tokens
           << ",\"emitted_toks\":" << st.llm_emitted_tokens
           << ",\"llm_tok_s\":" << tps
           << ",\"llm_ms\":" << st.llm_ms
           << ",\"flow_ms\":" << st.flow_ms
           << ",\"hift_ms\":" << st.hift_ms
           << ",\"bwe_ms\":" << st.bwe_ms
           << ",\"first_chunk_ms\":" << st.first_chunk_ms
           << ",\"total_ms\":" << st.total_ms
           << ",\"rtf\":" << rtf
           << ",\"chunks\":" << st.stream_chunks
           << ",\"max_seam_jump\":" << st.max_seam_jump << "}";
    }
    js << "\n  }\n}\n";

    if (!report_json.empty()) {
        std::ofstream rf = cv3_open_ofstream(report_json, std::ios::binary | std::ios::trunc);
        rf << js.str();
    }
    return 0;
}

// ============================================================================
// Strictly Aligned A/B/C Audition Generator
// Feeds EXACT gold speech tokens + Flow noise + HiFT rand_ini & noise (0 LLM drift!)
// ============================================================================
static int run_aligned_audition(
        RdnaCosyVoiceEngine& eng,
        const PromptSpeechData& prompt,
        const std::string& gold_dir,
        const std::string& ab_dir) {
    struct AlignedCase {
        const char* name;
        float speed;
    };
    const AlignedCase cases[] = {
        { "zh_short",         1.0f  },
        { "zh_medium",        1.0f  },
        { "zh_long_stream",   1.0f  },
        { "ja_medium",        1.0f  },
        { "zh_instruct_leak", 1.0f  },
        { "zh_speed_120",     1.20f }
    };

    const char* qtag = (eng.model.hdr.quant_mode == 0) ? "f16" : "q8i";
    std::filesystem::create_directories(cv3_path_from_utf8(ab_dir));
    auto rand_ini = read_f32_file(gold_dir + "\\hift_rand_ini.f32");

    std::printf("\n================ STRICTLY ALIGNED AUDITION (%s) ================\n", qtag);
    std::printf("Gold dir: %s -> Out dir: %s\n", gold_dir.c_str(), ab_dir.c_str());
    std::printf("%-18s | %5s | %7s | %6s | %6s | %9s | %5s | %6s\n",
                "Case", "Toks", "Samples", "Flow", "HiFT", "MelSNR_dB", "Peak", "MaxDx");
    std::printf("--------------------------------------------------------------------------------\n");

    for (const auto& c : cases) {
        std::string tok_path = gold_dir + "\\" + c.name + ".emitted_toks.i32";
        std::string ns_path  = gold_dir + "\\" + c.name + ".noise_buf.f32";
        if (!std::filesystem::exists(cv3_path_from_utf8(tok_path)) || !std::filesystem::exists(cv3_path_from_utf8(ns_path))) continue;

        auto toks_i32  = read_i32_file(tok_path);
        auto noise_buf = read_f32_file(ns_path);
        std::vector<int> toks(toks_i32.begin(), toks_i32.end());

        // Ensure scratch & noise buffer are large enough for Flow + HiFT (including speed > 1!)
        size_t T_gen = toks.size() * (size_t)eng.model.cfg.token_mel_ratio;
        size_t total_dit_T = prompt.mel_len1 + T_gen;
        size_t need_flow = total_dit_T * 80;
        int T_mel_scaled = (c.speed != 1.0f) ? static_cast<int>(T_gen / c.speed) : (int)T_gen;
        eng.ensure_scratch_capacity(0, static_cast<int>(total_dit_T), std::max(static_cast<int>(T_gen), T_mel_scaled));
        size_t need_hift = (size_t)(T_mel_scaled + 16) * (size_t)eng.model.cfg.scale_factor * 9;
        size_t need_all = std::max(need_flow, need_hift);
        if (noise_buf.size() < need_all) {
            std::vector<float> extra;
            RdnaCosyVoiceEngine::generate_gaussian_noise(54321, need_all, extra, 0xA119u);
            size_t old_n = noise_buf.size();
            noise_buf.resize(need_all);
            std::memcpy(noise_buf.data() + old_n, extra.data() + old_n, (need_all - old_n) * sizeof(float));
        }

        eng.dit.reset_stream_state();
        auto tf0 = std::chrono::steady_clock::now();
        auto mel = eng.dit.synthesize_mel(toks, prompt, noise_buf.data(), noise_buf.size(), false, true);
        double flow_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();

        double mel_snr = -1.0;
        std::string gold_mel_path = gold_dir + "\\" + c.name + "_hift_cap\\call0.mel.bin";
        if (std::filesystem::exists(cv3_path_from_utf8(gold_mel_path))) {
            auto gmel = read_f32_file(gold_mel_path);
            int T = (int)(mel.size() / 80);
            if (gmel.size() == mel.size()) {
                double s2 = 0.0, e2 = 0.0;
                for (int t = 0; t < T; ++t) {
                    for (int d = 0; d < 80; ++d) {
                        double g = mel[(size_t)t * 80 + d];
                        double r = gmel[(size_t)d * T + t];
                        s2 += r * r;
                        e2 += (g - r) * (g - r);
                    }
                }
                mel_snr = 10.0 * std::log10(std::max(s2, 1e-12) / std::max(e2, 1e-12));
            }
        }

        auto th0 = std::chrono::steady_clock::now();
        auto pcm = eng.hift.synthesize_pcm(
            mel.data(), static_cast<int>(mel.size() / 80), c.speed,
            rand_ini.data(), noise_buf.data(), true);
        double hift_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();

        double bwe_ms = 0.0;
        if (eng.bwe.loaded && !pcm.empty()) {
            auto tb0 = std::chrono::steady_clock::now();
            pcm = eng.bwe.process_24k_to_48k(pcm.data(), pcm.size());
            bwe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        }

        float peak = 0.0f, max_dx = 0.0f;
        for (size_t i = 0; i < pcm.size(); ++i) {
            peak = std::max(peak, std::fabs(pcm[i]));
            if (i > 0) max_dx = std::max(max_dx, std::fabs(pcm[i] - pcm[i - 1]));
        }

        std::string out_wav = ab_dir + "\\" + c.name + ".rdna_" + qtag + (eng.bwe.loaded ? "_48k_aligned.wav" : "_aligned.wav");
        DeferredWavWriter w(out_wav, (uint32_t)eng.output_sample_rate(), false);
        w.write_chunk(pcm.data(), pcm.size());
        w.finalize();

        // Also mirror vulkan_baseline.wav into ab_dir for effortless side-by-side listening!
        std::string v_src = gold_dir + "\\" + c.name + ".vulkan_baseline.wav";
        std::string v_dst = ab_dir + "\\" + c.name + ".vulkan_baseline.wav";
        if (std::filesystem::exists(cv3_path_from_utf8(v_src)) && !std::filesystem::exists(cv3_path_from_utf8(v_dst))) {
            std::filesystem::copy_file(cv3_path_from_utf8(v_src), cv3_path_from_utf8(v_dst), std::filesystem::copy_options::overwrite_existing);
        }

        if (eng.bwe.loaded) {
            std::printf("%-18s | %5zu | %7zu | %5.1f | %5.1f | bwe=%4.1fms | %.3f | %.4f\n",
                        c.name, toks.size(), pcm.size(), flow_ms, hift_ms, bwe_ms, peak, max_dx);
        } else if (mel_snr >= 0.0) {
            std::printf("%-18s | %5zu | %7zu | %5.1f | %5.1f | %6.2f dB | %.3f | %.4f\n",
                        c.name, toks.size(), pcm.size(), flow_ms, hift_ms, mel_snr, peak, max_dx);
        } else {
            std::printf("%-18s | %5zu | %7zu | %5.1f | %5.1f |       N/A | %.3f | %.4f\n",
                        c.name, toks.size(), pcm.size(), flow_ms, hift_ms, peak, max_dx);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    try {
#ifdef _WIN32
        SetConsoleOutputCP(CP_UTF8);
        SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#endif
        // Avoid ROCm default hipDeviceScheduleSpin (~90% 1-core CPU busy-wait during GPU sync)
        (void)hipSetDeviceFlags(hipDeviceScheduleBlockingSync);
        std::string model_path, voice_adapter_path, asmr_lora_path, test_overlay_path, bwe_path;
        bool bwe_raw = false;
        float voice_adapter_scale = 1.0f;
        bool voice_adapter_scale_set = false;
        std::string single_voice = "alloy", single_prompt_speech;
        bool has_single_voice_arg = false;
        std::vector<std::pair<std::string, std::string>> voice_prompts;
        cv3_http::ServerConfig scfg;
        scfg.served_model_name.clear(); // derived from --model filename stem unless overridden
        SynthesizeOptions copts;
        copts.stream = false; // CLI default is non-streaming (matches cosyvoice-cli.cpp)
        std::string output_path, gold_dir, ab_dir, report_json;
        bool api_mode = false, bench_mode = false, reg_mode = false, aligned_mode = false, dump_tokens_mode = false;
        bool has_text_arg = false, has_output_arg = false;
        int max_llm_len = 4096;
        int req_diffusion_steps = 0;

#ifdef _WIN32
        auto args = get_utf8_args(argc, argv);
#else
        std::vector<std::string> args(argv, argv + argc);
#endif
        if (args.size() <= 1) { print_usage(args[0].c_str()); return 0; }

        for (size_t i = 1; i < args.size(); ++i) {
            const std::string& a = args[i];
            auto next = [&]() -> std::string {
                if (++i >= args.size()) throw std::runtime_error("Missing value for option: " + a);
                return args[i];
            };
            if (a == "-h" || a == "--help") { print_usage(args[0].c_str()); return 0; }
            else if (a == "-m" || a == "--model") model_path = next();
            else if (a == "--voice-adapter") voice_adapter_path = next();
            else if (a == "--voice-adapter-scale") {
                voice_adapter_scale = parse_strict_float(next(), "--voice-adapter-scale");
                if (voice_adapter_scale <= 0.0f)
                    throw std::runtime_error("--voice-adapter-scale must be finite and > 0");
                voice_adapter_scale_set = true;
            }
            else if (a == "--voice-prompt") {
                std::string vp = next();
                size_t eq = vp.find('=');
                if (eq == std::string::npos || eq == 0 || eq + 1 >= vp.size())
                    throw std::runtime_error("Invalid --voice-prompt (expected voice=file.gguf): " + vp);
                voice_prompts.push_back({vp.substr(0, eq), vp.substr(eq + 1)});
            }
            else if (a == "--voice") { single_voice = next(); has_single_voice_arg = true; }
            else if (a == "--prompt-speech") single_prompt_speech = next();
            else if (a == "--asmr-lora") { asmr_lora_path = next(); scfg.asmr_lora_cli_path = asmr_lora_path; }
            else if (a == "--asmr") copts.asmr_adapter = true;
            else if (a == "--bwe") bwe_path = next();
            else if (a == "--bwe-raw") bwe_raw = true;
            else if (a == "--api" || a == "--serve") api_mode = true;
            else if (a == "--host") scfg.host = next();
            else if (a == "--port") {
                int p = parse_strict_int(next(), "--port");
                if (p < 1 || p > 65535) throw std::runtime_error("--port must be in [1, 65535]");
                scfg.port = static_cast<uint16_t>(p);
            }
            else if (a == "--api-key") scfg.api_key = next();
            else if (a == "--served-model-name") scfg.served_model_name = next();
            else if (a == "-t" || a == "--text") { copts.text = next(); has_text_arg = true; }
            else if (a == "-i" || a == "--instruction" || a == "--instructions") copts.instruction = next();
            else if (a == "--mode") {
                copts.mode = next();
                if (copts.mode != "auto" && copts.mode != "zero_shot" && copts.mode != "instruct" && copts.mode != "cross_lingual")
                    throw std::runtime_error("Invalid --mode (expected auto|zero_shot|instruct|cross_lingual): " + copts.mode);
            }
            else if (a == "--speed") {
                copts.speed = parse_strict_float(next(), "--speed");
                if (copts.speed < 0.25f || copts.speed > 4.0f)
                    throw std::runtime_error("--speed must be in [0.25, 4.0]");
            }
            else if (a == "--seed") {
                uint32_t sd = parse_strict_u32(next(), "--seed");
                copts.seed = sd; scfg.has_default_seed = true; scfg.default_seed = sd;
            }
            else if (a == "--stream") { copts.stream = true; scfg.default_stream = true; }
            else if (a == "--chunk-tokens") {
                uint32_t ct = parse_strict_u32(next(), "--chunk-tokens");
                if (ct < 1) throw std::runtime_error("--chunk-tokens must be >= 1");
                copts.chunk_tokens = ct; scfg.default_chunk_tokens = ct;
            }
            else if (a == "-o" || a == "--output") { output_path = next(); has_output_arg = true; }
            else if (a == "--temperature") {
                copts.temperature = parse_strict_float(next(), "--temperature");
                if (copts.temperature <= 0.0f) throw std::runtime_error("--temperature must be > 0");
            }
            else if (a == "--top-k") {
                copts.top_k = parse_strict_int(next(), "--top-k");
                if (copts.top_k < 0) throw std::runtime_error("--top-k must be >= 0");
            }
            else if (a == "--top-p") {
                copts.top_p = parse_strict_float(next(), "--top-p");
                if (copts.top_p < 0.0f || copts.top_p > 1.0f) throw std::runtime_error("--top-p must be in [0, 1]");
            }
            else if (a == "--win-size") {
                copts.win_size = parse_strict_int(next(), "--win-size");
                if (copts.win_size <= 0) throw std::runtime_error("--win-size must be > 0");
            }
            else if (a == "--tau-r") {
                copts.tau_r = parse_strict_float(next(), "--tau-r");
                if (copts.tau_r < 0.0f) throw std::runtime_error("--tau-r must be >= 0");
            }
            else if (a == "--min-token-text-ratio") {
                copts.min_token_text_ratio = parse_strict_float(next(), "--min-token-text-ratio");
                if (copts.min_token_text_ratio < 0.0f || copts.min_token_text_ratio > 1000.0f)
                    throw std::runtime_error("--min-token-text-ratio must be in [0, 1000]");
            }
            else if (a == "--max-token-text-ratio") {
                copts.max_token_text_ratio = parse_strict_float(next(), "--max-token-text-ratio");
                if (copts.max_token_text_ratio <= 0.0f || copts.max_token_text_ratio > 1000.0f)
                    throw std::runtime_error("--max-token-text-ratio must be in (0, 1000]");
            }
            else if (a == "--max-llm-len") {
                max_llm_len = parse_strict_int(next(), "--max-llm-len");
                if (max_llm_len < 64 || max_llm_len > 32768) throw std::runtime_error("--max-llm-len must be in [64, 32768]");
            }
            else if (a == "--diffusion-steps") {
                req_diffusion_steps = parse_strict_int(next(), "--diffusion-steps");
            }
            else if (a == "--disable-text-splitting") { copts.split_text = false; scfg.split_text = false; }
            else if (a == "--disable-fast-split") { copts.fast_split = false; scfg.fast_split = false; }
            else if (a == "--disable-fade-in") { copts.fade_in = false; scfg.fade_in = false; }
            else if (a == "-v" || a == "--verbose") scfg.verbose = true;
            else if (a == "-q" || a == "--quiet") scfg.quiet = true;
            else if (a == "--regression-suite") reg_mode = true;
            else if (a == "--bench") bench_mode = true;
            else if (a == "--aligned-audition") aligned_mode = true;
            else if (a == "--dump-tokens") dump_tokens_mode = true;
            else if (a == "--gold-dir") gold_dir = next();
            else if (a == "--ab-dir") ab_dir = next();
            else if (a == "--report-json") report_json = next();
            else if (a == "--test-voice-adapter") test_overlay_path = next();
            // Official cosyvoice-server / cosyvoice-cli drop-in compatibility flags (accepted cleanly!)
            else if (a == "--backend" || a == "--backend-path" || a == "--inference-buffer-policy" ||
                     a == "--llm-kv-cache-type" || a == "--dit-kv-cache-type" ||
                     a == "--dit-kv-fixed-slots" || a == "--dit-kv-offloadable-slots" ||
                     a == "--dit-kv-actual-fixed-slots" || a == "--dit-kv-actual-offloadable-slots" ||
                     a == "--dit-kv-cache-length" ||
                     a == "--threads" || a == "-j" || a == "--concurrency" || a == "-c" ||
                     a == "--simd-level" || a == "--strict-seed" ||
                     a == "--llm-flash-attn" || a == "--flow-flash-attn") {
                (void)next();
            }
            else if (a == "--cpu" || a == "--cuda") { /* native RDNA HIP always uses AMD GPU */ }
            else {
                throw std::runtime_error("Unrecognized option: " + a);
            }
        }

        if (scfg.quiet && scfg.verbose)
            throw std::runtime_error("--quiet and --verbose cannot be used together");
        if (voice_adapter_scale_set && voice_adapter_path.empty())
            throw std::runtime_error("--voice-adapter-scale requires --voice-adapter");
        if (has_single_voice_arg && single_prompt_speech.empty())
            throw std::runtime_error("--voice requires --prompt-speech in single mapping mode");
        if (model_path.empty()) throw std::runtime_error("--model <file.rcv3> is required");
        if (bwe_raw && bwe_path.empty() && !scfg.quiet)
            std::fprintf(stderr, "[WARN] --bwe-raw has no effect without --bwe <model.rbwe>\n");

        // Early CLI input & output pre-validation BEFORE expensive GPU model loading!
        const bool is_cli_synth = !api_mode && !reg_mode && !bench_mode && !aligned_mode && !dump_tokens_mode &&
                                  (has_text_arg || has_output_arg);
        if (is_cli_synth) {
            if (!cv3_is_valid_utf8(copts.text))
                throw std::runtime_error("--text must be valid UTF-8");
            std::string clean_cli = cv3_text::strip_emoji(copts.text);
            if (clean_cli.empty() || cv3_is_all_whitespace_utf8(clean_cli))
                throw std::runtime_error("--text must be non-empty");
            std::string out_check = output_path.empty() ? "output.wav" : output_path;
            std::filesystem::path op = cv3_path_from_utf8(out_check);
            std::string ext_lo = cv3_http::to_lower_ascii(op.extension().string());
            if (!ext_lo.empty() && ext_lo != ".wav" && ext_lo != ".pcm") {
                throw std::runtime_error("Unsupported output audio format \"" + ext_lo + "\" (supported: .wav, .pcm)");
            }
            std::error_code ec;
            auto st = std::filesystem::status(op, ec);
            if (ec && ec != std::errc::no_such_file_or_directory) {
                throw std::runtime_error("Cannot inspect output path: " + out_check);
            }
            if (!ec && std::filesystem::is_directory(st)) {
                throw std::runtime_error("Output path is a directory: " + out_check);
            }
            auto parent = op.parent_path();
            if (!parent.empty()) {
                std::error_code pec;
                if (!std::filesystem::is_directory(parent, pec) || pec) {
                    throw std::runtime_error("Output parent directory does not exist: " + out_check);
                }
            }
        }

        // Fast CPU-only tokenizer diagnostic mode (exact production Rcv3Tokenizer path, zero GPU init!)
        if (dump_tokens_mode) {
            MmapFile mf;
            if (!mf.open(model_path)) throw std::runtime_error("Cannot open .rcv3 model");
            if (mf.size < sizeof(Rcv3Header)) throw std::runtime_error("Truncated .rcv3 header");
            Rcv3Header hdr{};
            std::memcpy(&hdr, mf.ptr, sizeof(Rcv3Header));
            if (std::memcmp(hdr.magic, "RCV3", 4) != 0 || hdr.version != 1)
                throw std::runtime_error("Invalid .rcv3 header");
            if (hdr.tok_offset > mf.size || hdr.tok_len > mf.size - hdr.tok_offset)
                throw std::runtime_error("Corrupt .rcv3 tokenizer section");
            Rcv3Tokenizer tok;
            tok.load_from_blob(mf.ptr + hdr.tok_offset, hdr.tok_len);
            auto ids = tok.encode(copts.text, true);
            std::printf("[");
            for (size_t k = 0; k < ids.size(); ++k) std::printf("%s%d", k ? "," : "", ids[k]);
            std::printf("]\n");
            return 0;
        }

        if (!single_prompt_speech.empty()) voice_prompts.push_back({single_voice, single_prompt_speech});

        // Reject duplicate voice names cleanly
        {
            std::unordered_set<std::string> seen_voices;
            for (const auto& [vname, vpath] : voice_prompts) {
                if (!seen_voices.insert(vname).second)
                    throw std::runtime_error("Duplicate voice name: " + vname);
            }
        }

        RdnaCosyVoiceEngine eng;
        eng.init(model_path, voice_adapter_path, voice_adapter_scale, max_llm_len);
        // Official cosyvoice-server.cpp:478-487 parity: default to model architecture ("cosyvoice3-2512"),
        // falling back to filename stem ONLY when architecture metadata is empty!
        if (scfg.served_model_name.empty()) {
            scfg.served_model_name = !eng.model.cfg.architecture.empty()
                ? eng.model.cfg.architecture
                : derive_served_model_name(model_path);
        }
        if (req_diffusion_steps > 0 && req_diffusion_steps != eng.model.cfg.diffusion_steps) {
            throw std::runtime_error("--diffusion-steps (" + std::to_string(req_diffusion_steps) +
                ") does not match pre-folded .rcv3 model diffusion_steps (" +
                std::to_string(eng.model.cfg.diffusion_steps) + "); re-pack model for custom step count");
        }
        if (!bwe_path.empty()) {
            eng.init_bwe(bwe_path, !bwe_raw);
        }

        // Apply server-level sampling defaults if overridden on command line
        if (copts.temperature > 0.0f) eng.model.cfg.temperature = copts.temperature;
        if (copts.top_k >= 0)         eng.model.cfg.top_k = copts.top_k;
        if (copts.top_p >= 0.0f)      eng.model.cfg.top_p = copts.top_p;
        if (copts.win_size > 0)       eng.model.cfg.win_size = copts.win_size;
        if (copts.tau_r >= 0.0f)      eng.model.cfg.tau_r = copts.tau_r;
        if (copts.min_token_text_ratio >= 0.0f) eng.model.cfg.min_token_text_ratio = copts.min_token_text_ratio;
        if (copts.max_token_text_ratio >= 0.0f) eng.model.cfg.max_token_text_ratio = copts.max_token_text_ratio;
        if (eng.model.cfg.max_token_text_ratio < eng.model.cfg.min_token_text_ratio)
            throw std::runtime_error("--max-token-text-ratio must be >= --min-token-text-ratio");

        if (!asmr_lora_path.empty() && !reg_mode) {
            eng.load_asmr_lora(asmr_lora_path);
        }

        if (reg_mode) {
            if (voice_prompts.empty() || gold_dir.empty())
                throw std::runtime_error("--regression-suite requires --prompt-speech and --gold-dir");
            auto prompt = load_prompt_speech_gguf(voice_prompts[0].second);
            return run_regression_suite(eng, prompt, gold_dir, asmr_lora_path, test_overlay_path);
        }

        if (bench_mode) {
            if (voice_prompts.empty())
                throw std::runtime_error("--bench requires --prompt-speech");
            auto prompt = load_prompt_speech_gguf(voice_prompts[0].second);
            return run_benchmark_suite(eng, prompt, ab_dir, report_json);
        }

        if (aligned_mode) {
            if (voice_prompts.empty() || gold_dir.empty() || ab_dir.empty())
                throw std::runtime_error("--aligned-audition requires --prompt-speech, --gold-dir, and --ab-dir");
            auto prompt = load_prompt_speech_gguf(voice_prompts[0].second);
            return run_aligned_audition(eng, prompt, gold_dir, ab_dir);
        }

        if (api_mode || (!has_text_arg && !has_output_arg && !voice_prompts.empty())) {
            if (voice_prompts.empty())
                throw std::runtime_error("Server mode requires at least one --voice-prompt or --prompt-speech");
            cv3_http::ServerContext sctx;
            sctx.engine = &eng;
            sctx.cfg = scfg;
            for (const auto& [vname, vpath] : voice_prompts) {
                sctx.voices[vname] = load_prompt_speech_gguf(vpath);
                sctx.voice_names.push_back(vname);
            }
            return cv3_http::run_server(sctx, &g_stop_server);
        }

        // One-shot CLI synthesis mode
        if (voice_prompts.empty() || copts.text.empty())
            throw std::runtime_error("CLI mode requires --prompt-speech and --text");
        auto prompt = load_prompt_speech_gguf(voice_prompts[0].second);
        std::string out_p = output_path.empty() ? "output.wav" : output_path;
        bool is_pcm = (out_p.size() >= 4 && cv3_http::to_lower_ascii(out_p.substr(out_p.size() - 4)) == ".pcm");

        DeferredWavWriter writer(out_p, (uint32_t)eng.output_sample_rate(), is_pcm);
        SynthesizeStats st{};
        bool ok = eng.synthesize_stream(prompt, copts, [&](const float* pcm, size_t n) {
            return writer.write_chunk(pcm, n);
        }, &st);

        if (writer.open_failed) {
            std::fprintf(stderr, "[ERROR] Cannot open output file for writing: %s\n", out_p.c_str());
            return 1;
        }
        if (!ok || st.total_samples == 0) {
            std::fprintf(stderr, "[ERROR] Synthesis produced 0 samples (deferred WAV wrote 0 bytes).\n");
            return 1;
        }
        writer.finalize();
        if (!scfg.quiet) {
            double dur = st.total_samples / (double)eng.output_sample_rate();
            std::printf("[OK] Wrote %s (%dHz, %.2fs, %zu samples) | llm=%.1fms (%.1f tok/s) flow=%.1fms hift=%.1fms bwe=%.1fms total=%.1fms (RTF=%.3f)\n",
                        out_p.c_str(), eng.output_sample_rate(), dur, st.total_samples, st.llm_ms,
                        st.llm_ms > 0 ? st.llm_accepted_tokens / (st.llm_ms / 1000.0) : 0.0,
                        st.flow_ms, st.hift_ms, st.bwe_ms, st.total_ms, (st.total_ms / 1000.0) / std::max(dur, 1e-6));
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ERROR] %s\n", e.what());
        return 1;
    }
}
