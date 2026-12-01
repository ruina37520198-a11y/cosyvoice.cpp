# CosyVoice3 Native AMD RDNA 4 / RDNA 3 HIP Engine (`rdna-hip v1.2`)

Standalone, zero-GGML native AMD ROCm HIP inference engine for **CosyVoice3-2512** (Speech LLM + Flow-Matching DiT + native FP32 HiFT vocoder) with an optional native HIP **AP-BWE** 24 kHz → 48 kHz neural bandwidth extension stage.

## Version & Release Summary

| Field | Value |
|---|---|
| **Engine Version** | `rdna-hip v1.2` (`2026-12-01`) |
| **Base TTS Model** | [FunAudioLLM/CosyVoice3-2512](https://github.com/FunAudioLLM/CosyVoice) (24 kHz native, Apache-2.0) |
| **Optional 48 kHz BWE** | [AP-BWE 24k→48k](https://github.com/yxlu-0102/AP-BWE) (separate optional `.rbwe`, MIT) |
| **Prebuilt Portable Bundle & Weights** | [Hugging Face: `Roland2531/CosyVoice3-2512-RDNA-HIP`](https://huggingface.co/Roland2531/CosyVoice3-2512-RDNA-HIP) (`bin/rdna_cosyvoice-v1.2-win64-rocm10.2-gfx1201.zip` all-in-one RX 9070 bundle, standalone `bin/rdna_cosyvoice.exe`, plus `.rcv3` & `.rbwe`) |
| **Repository Branch** | [GitHub: `ruina37520198-a11y/cosyvoice.cpp` (`main`)](https://github.com/ruina37520198-a11y/cosyvoice.cpp/tree/main) |
| **Verified Hardware** | **AMD Radeon RX 9070 (`gfx1201`) hardware-verified** (Windows x64); RDNA 3 (`gfx1100–1103`) & `gfx1200` compiled + ISA zero-spill audited only |

> **Unofficial community implementation:** This engine is an independent native HIP re-implementation of CosyVoice3-2512 inference and is not affiliated with or endorsed by FunAudioLLM / Alibaba.

---

## Hardware Support & Verification Status

| Architecture | Targets | Build / ISA Audit | Real-Silicon Hardware Test |
|---|---|---|---|
| **RDNA 4** | `gfx1201` (RX 9070 series) | Compiled + **87/87 kernels, `VGPR_Spill=0, SGPR_Spill=0`** | **Verified on AMD Radeon RX 9070** (Windows 11 x64, ROCm 10.2 HIP + rocBLAS) |
| **RDNA 4** | `gfx1200` | Compiled + **87/87 kernels, `VGPR_Spill=0, SGPR_Spill=0`** | **Not hardware-tested** (compile & ISA audit only) |
| **RDNA 3** | `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103` | Compiled + **87/87 kernels, `VGPR_Spill=0, SGPR_Spill=0`** | **Not hardware-tested** (compile & ISA audit only) |

Please report RDNA 3 (`gfx110x`) or `gfx1200` real-hardware test results via GitHub Issues.

---

## Key Features

- **Native Wave32 RDNA HIP Kernels + Dual HIP Graphs (LLM Decode & Flow DiT):** Custom Wave32 kernels using `v_dot2_f32_f16` / `v_dot4_i32_i8` / `v_permlane16_swap`, 56-CU Split-KV LLM FlashDecoding, 9-launch fused Flow DiT blocks with 1-step GPU-indexed HIP Graph caching, FP32 accumulation, single shared dynamic VRAM scratch slab (with atomic post-OOM self-healing), and only 5 Windows DLL imports (`amdhip64_7.dll`, `rocblas.dll`, `WS2_32.dll`, `SHELL32.dll`, `KERNEL32.dll`).
- **Dual-Precision `.rcv3` Weight Formats** (downloadable from [Hugging Face](https://huggingface.co/Roland2531/CosyVoice3-2512-RDNA-HIP)):
  - **Audio-Lossless (`F16_F32`, `CosyVoice3_RDNA_F16.rcv3`):** FP16 LLM & DiT weights + native FP32 HiFT/F0/embeddings/norms/LM-head.
  - **Quantized (`Q8I_F32`, `CosyVoice3_RDNA_Q8I.rcv3`):** Wave32-SoA symmetric `Q8I-G64` (`group_size=64`) on LLM (96 matrices) and DiT (88 matrices) linear layers; HiFT vocoder, F0 predictor, embeddings, norms, and LM-head remain native FP32/FP16.
- **Optional Native 24 kHz → 48 kHz AP-BWE (`--bwe <model.rbwe>`):** Separate optional `.rbwe` weights (`AP_BWE_24k48k_F16.rbwe` or `AP_BWE_24k48k_Q8I.rbwe`) using in-LDS 1024-pt FFT/iFFT (zero `rocfft.dll` dependency). Default `lossless_low` mode preserves the original 0–10.5 kHz band and applies a `-100 dB` silence floor gate; pass `--bwe-raw` for full-band AP-BWE output.
- **CosyVoice3 Synthesis Modes & Streaming:**
  - `ZERO_SHOT`, `INSTRUCT` (with L0–L17 instruction-body attention mask isolating instructions from speech tokens while keeping L18–L23 prosody access), and `CROSS_LINGUAL` (with automatic `auto`-mode fallback when the prompt transcript is corrupted/mojibake or cross-language relative to input text).
  - Streaming synthesis (`--stream --chunk-tokens 125`) with bidirectional DiT (`ditkv0`), locked `emitted_mel_frames`, cosine crossfade handoff, and deferred 44-byte RIFF/WAV header emission.
- **LoRA / Voice Overlay Compatibility:**
  - Startup GPU merge for `cosyvoice3-voice-overlay-v1` GGUF adapters (`--voice-adapter`, `--voice-adapter-scale`), supporting both F16 and Q8I base `.rcv3` models.
  - Dynamic per-request rank-4 Q/V ASMR LoRA hot-toggle (`--asmr-lora` or env override) with exact restoration (`max_abs_diff = 0.0`).
- **OpenAI-Compatible HTTP Server + CLI:**
  - `GET /healthz`, `GET /v1/models`, `POST /v1/audio/speech` (`wav` and `pcm`, streaming & non-streaming), plus standalone one-shot CLI mode.

---

## What's New in `v1.2` (`2026-12-01`)

- **56-CU Split-KV LLM FlashDecoding & LDS Softmax/RAS (`+41%` F16 Decode):** Splits KV-cache attention across 4 tiles/head (56 CTAs across all 56 CUs on RX 9070), caches vocab logits in LDS during softmax/Top-K, parallelizes RAS full-vocab fallback across 256 threads with an independent fresh RNG draw, subtracts the unscaled finite max logit before temperature scaling, and restores exact FP32 `powf` RoPE (`F16` `--bench` LLM throughput jumps from `326–439 tok/s` to **`503–581 tok/s`**).
- **9-Launch Fused Flow DiT + 1-Step GPU-Indexed HIP Graph Cache (`1.36×–1.70×` Faster DiT):** Fuses AdaLN/LayerNorm/residual/bias/RoPE/FP16-pack/GELU/Euler kernels (`19 -> 9` launches/block), adds an 8-warp contiguous FP16 WMMA FlashAttention-2 kernel (`128 Q-rows/CTA`) and division-free LDS-transposed ConvPos im2col while keeping 100% FP32 ConvPos SGEMM and exact `erf` GELU, and caches 1-step GPU-indexed DiT HIP Graphs (`4`-entry LRU) to eliminate rocBLAS launch overhead.
- **Zero-Stall HTTP Server Transport (`TCP_NODELAY` + 2 ms DisconnectMonitor + Coalesced Framing):** Eliminates ~30–40 ms per-request Windows loopback Delayed-ACK and disconnect-monitor join stalls, improving warm streaming server RTF by **15–21%** across all sentence lengths (short 1.8 s utterances down to `221 ms / RTF 0.114` with `TTFA 212 ms`).
- **Automatic Corrupted-Prompt & Cross-Language Fallback:** Detects malformed UTF-8 / C1 control / Private-Use-Area mojibake transcripts in prompt `.gguf` files and cross-language prompt-vs-input mismatches in `auto` mode, falling back to `cross_lingual` while preserving same-language `zero_shot` (explicit `--mode zero_shot` overrides). Eliminates corrupted/cross-lingual ZH generation failures and trailing hallucinations (`60/60` clean in FireRedASR2-AED automated screening; `--bench` now succeeds cleanly even on corrupted prompts).
- **Strict Tensor Geometry/Residency Validation & Boundary Hardening:** Validates every LLM/DiT weight tensor's dtype, shape, uniform quantization, and VRAM/host residency at init, enforces mandatory Flow noise buffer sizing, guards `load_asmr_lora` against layer-count mismatch, destroys `rocblas_handle` before `hipStreamDestroy`, and reports numerical distribution failures with structured `GenerationFailed` status.

<details>
<summary>Previous Release: <code>v1.1</code> (<code>2026-12-01</code>)</summary>

- 4-row-per-warp F16/F32 GEMV, `O(K)` streaming HiFT (`skip_mel`) + AP-BWE (`start24` + 53 ms right-context holdback).
- Overlap-discard chunked HiFT (`PAD_L=48, PAD_R=16`) + post-request scratch shrinking for flat VRAM on `speed=0.25–0.75`.
- `hipDeviceScheduleBlockingSync` (active CPU ~89% → ~16–20%).
- `O(L log L)` min-heap BPE tokenizer (`< 70 ms` on 4,096 CJK chars).
- Strict UTF-8 / RFC 8259 JSON / `413` / `431` HTTP framing, deferred streaming 200 headers, structured error codes, and LIFO async stream-sync guards.

</details>

---

## Measured Benchmarks (AMD Radeon RX 9070 `gfx1201`, Windows x64)

All numbers below are measured on an AMD Radeon RX 9070 (`gfx1201`, Windows 11 x64, ROCm 10.2). **Cold first-request** latency (which includes one-time ROCm/rocBLAS lazy kernel initialization after process launch) and **warm steady-state** latency are reported separately for transparent comparison.

### Model Footprint, VRAM & Cold Load (24 kHz Base)

| Runtime / Model | File Size | Cold Load | VRAM Weights | Shared Scratch | Total Init VRAM |
|---|---:|---:|---:|---:|---:|
| `cosyvoice.cpp` Vulkan F16 (`HiFT-F32`) | 1.67 GiB | 2,841.6 ms | 1,164.2 MB | — | ~1,212 MB (+KV/work) |
| **RDNA-HIP `CosyVoice3_RDNA_F16.rcv3`** | **1.41 GiB** | **660.6 ms** | 1,178.9 MB | 281.1 MB | 1,614.1 MB |
| **RDNA-HIP `CosyVoice3_RDNA_Q8I.rcv3`** | **957.9 MiB** | **890.1 ms** | **694.0 MB** | 281.1 MB | **1,129.1 MB** |

### Built-in Warm `--bench` Suite (`v1.2` F16 on RX 9070, 24 kHz & 48 kHz + AP-BWE)

| Test Case | Audio Dur | `F16` 24 kHz LLM tok/s | `F16` 24 kHz Flow+HiFT | `F16` 24 kHz Total / **RTF** | `F16` 48 kHz (+BWE) Total / **RTF** |
|---|---:|---:|---:|---:|---:|
| `zh_short` | 7.08 s | **503.0 tok/s** | 137.7 ms | 504.5 ms (**0.071**) | 525.0 ms (**0.074**) |
| `zh_medium` | 18.04 s | **548.8 tok/s** | 288.7 ms | 1,144.7 ms (**0.063**) | 1,183.4 ms (**0.066**) |
| `zh_long_stream` (`ct=125`, streaming) | 23.24 s | **537.6 tok/s** | 1,044.9 ms | 2,273.3 ms (**0.098**) | 2,330.8 ms (**0.100**) |
| `ja_medium` | 7.48 s | **556.3 tok/s** | 139.9 ms | 499.0 ms (**0.067**) | 515.9 ms (**0.069**) |
| `zh_instruct_leak` | 3.12 s | **581.3 tok/s** | 111.9 ms | 253.2 ms (**0.081**) | 263.8 ms (**0.085**) |
| `zh_speed_120` (`speed=1.2`) | 5.90 s | **554.6 tok/s** | 122.8 ms | 454.8 ms (**0.077**) | 467.6 ms (**0.079**) |

*`Q8I-G64` note:* `CosyVoice3_RDNA_Q8I.rcv3` weight files are unchanged from `v1.1` (where `--bench` measured `406–559 tok/s`, RTF `0.076–0.093` whole-file / `0.148` streaming); `v1.2` kernel optimizations apply identically to both `F16` and `Q8I`. Note that `0.063–0.081` (24 kHz) / `0.066–0.085` (48 kHz+BWE) covers the 5 whole-file non-streaming cases; streaming `zh_long_stream` (`ct=125`) runs Flow DiT per 125-token chunk and measures `0.098–0.108` depending on prompt length and process priority.

### Independent Warm HTTP Server Comparison: RDNA-HIP `v1.2` vs Vulkan F16 (`cosyvoice-server.exe`)

Measured on the same AMD Radeon RX 9070 (`gfx1201`, Windows 11 x64, F16 weights, `stream=true`, `chunk_tokens=125`, `BelowNormal` priority, idle GPU, every sentence pre-warmed once before timing, 5 multilingual sentences × 20 seeds × 2 reversed-order rounds):

#### A. Strict Same-Mode Comparison (Japanese `zero_shot` on Both Engines, Kana-Preprocessed)

Because RDNA-HIP `v1.2` `auto` mode switches cross-language ZH/EN requests (with a Japanese voice prompt) to `cross_lingual` while Vulkan stays in `zero_shot`, **Japanese (`zero_shot` on both)** is the exact same-mode apples-to-apples speed comparison:

| Metric (Same-Mode JA `zero_shot`) | Vulkan F16 (`cosyvoice-server`) | **RDNA-HIP `v1.2` (24 kHz)** | **RDNA-HIP `v1.2` (48 kHz + BWE)** |
|---|---:|---:|---:|
| Mean Request Wall Time | 0.94 s | **0.66 s (~30% faster)** | **0.69 s** |
| Seconds per Voiced Audio Second | 0.292 | **0.203** | **0.211** |
| Median TTFA | 0.55 s | **0.42 s** | **0.44 s** |

#### B. Full 5-Sentence Multilingual Warm Suite & Resource Footprint (Mode Difference Noted)

*Mode disclosure:* On ZH/EN sentences with a Japanese voice prompt, RDNA-HIP `v1.2` (`auto`) runs `cross_lingual` while Vulkan runs `zero_shot` (different prompt length and generated duration; Vulkan also produces trailing hallucinations/pauses on cross-language `zero_shot`).

| Metric (Warm HTTP Suite, 2 Reversed Rounds) | Vulkan F16 (`cosyvoice-server`) | **RDNA-HIP `v1.2` (24 kHz)** | **RDNA-HIP `v1.2` (48 kHz + BWE)** |
|---|---:|---:|---:|
| Overall RTF (`s` / audio `s`, mode differs on ZH/EN) | 0.147–0.150 | **0.099–0.101** | **0.103–0.104** |
| Median / p90 TTFA | 0.54–0.55 s / 0.58 s | **0.38–0.39 s / 0.42 s** | **0.40 s / 0.44 s** |
| Server Startup to `/healthz` OK | 2.1–3.2 s | **1.0–1.5 s** | **1.0 s** |
| Peak Dedicated VRAM / WDDM Shared RAM | 1,924 / 44 MiB | **1,917 / 116 MiB** | **1,983 / 116 MiB** |
| Active Single-Core CPU Usage | 31–33% | **19%** | **19–20%** |
| Peak Host System RAM | 2,397 MiB | **474–479 MiB (~5× lower)** | **480–491 MiB** |
| ZH/EN ASR Error Screening (80 HTTP runs, FireRedASR2-AED) | 9 wrong + 25 partial (`34/80`) | **0 wrong + 1 partial (`79/80` clean)** | **0 wrong + 1 partial (`79/80` clean)** |
| Slow-Speed Stress (`speed=0.25`, 100 s+ audio) | — | VRAM flat `2,099 MiB`; `3.91 s` (down from `4.89 s` in `v1.1`); post-stress probe `0.68–0.82 s` | Same VRAM profile |

### Persistent HTTP Streaming Server: Cold 1st Request vs Warm Steady-State (`v1.1` vs `v1.2`, F16, `chunk_tokens=125`)

Measured back-to-back on the same RX 9070 over live HTTP `/v1/audio/speech` (`stream=true`, identical `instruct` mode on both versions, median of 3 fixed seeds per length tier):

| Config (Prompt Length) | Cold 1st Req (`1.5–1.8 s`) | Warm Short (`~1.8 s`) | Warm Med (`~8.2–8.4 s`) | Warm XLong (`~17.2 s`) | Warm TTFA (Short / Med) |
|---|---:|---:|---:|---:|---:|
| `v1.1` 24 kHz (8.04 s prompt) | 806 ms (RTF 0.531) | 297 ms (RTF 0.172) | 1,028 ms (RTF 0.125) | 2,532 ms (RTF 0.147) | 274 ms / 522 ms |
| **`v1.2` 24 kHz (8.04 s prompt)** | **634 ms (RTF 0.428)** | **250 ms (RTF 0.139)** | **867 ms (RTF 0.104)** | **2,116 ms (RTF 0.123)** | **240 ms / 442 ms** |
| **`v1.2` 48 kHz + BWE (8.04 s prompt)** | **656 ms (RTF 0.443)** | **293 ms (RTF 0.154)** | **900 ms (RTF 0.107)** | **2,176 ms (RTF 0.127)** | **285 ms / 457 ms** |
| **`v1.2` 24 kHz (5.6 s prompt)** | **540 ms (RTF 0.365)** | **221 ms (RTF 0.114)** | **825 ms (RTF 0.098)** | **1,989 ms (RTF 0.116)** | **212 ms / 413 ms** |

*Note on cold vs warm comparison:* Always compare warm-to-warm on the same synthesis mode, prompt length, streaming setting, and sample rate (`24 kHz` vs `48 kHz + BWE`). First-request cold overhead (`~300–400 ms` above warm) comes from one-time ROCm/rocBLAS lazy kernel initialization.

### Precision & Quantization Audit

| Metric | Reference | RDNA-HIP `F16` | RDNA-HIP `Q8I-G64` | Notes |
|---|---|---:|---:|---|
| **DiT Mel SNR** | Pure FP32 reference | **50.87 dB** | **42.93 dB** | Vulkan F16 baseline: `33.71 dB` |
| **HiFT Vocoder SNR** | PyTorch FP32 reference | **105.07 dB** (dec+iSTFT) / **59.88 dB** (E2E) | **105.07 dB** / **59.88 dB** | 100% native FP32 in both models |
| **LLM KL Divergence** | FP32 / F16 reference | `2e-6` – `1.8e-5` (`90/90` exact prefix on `zh_short`) | `4.19e-4` – `9.34e-3` | `v1.2` vs `v1.1` step-0 probs SNR `99.15 dB` |
| **Weight Quant SNR** | Original F16/F32 tensors | Lossless | LLM (96 mat): avg **44.19 dB** (min `43.48 dB`)<br>DiT (88 mat): avg **42.95 dB** (min `38.71 dB`) | Symmetric per-64-element group |
| **AP-BWE 48 kHz** | PyTorch FP32 AP-BWE | `40.25 dB` (`zh_short`) / `37.20 dB` (`zh_instruct_leak`) | `40.28 dB` / `37.43 dB` (32 pwconv avg **42.94 dB**, min `40.02 dB`) | RX 9070 latency: `4.7–21.0 ms` (4–6 s audio ~13–19 ms, 15 s ~53 ms) |
| **ASMR LoRA Restore** | Before vs after toggle | `0.0` max abs diff | `0.0` max abs diff | Bit-exact weight restoration |

---

## Known Limitations

1. **Windows x64 Only (currently):** Uses `build.ps1` and Winsock2 (`WS2_32.dll`). A Linux POSIX build is not yet implemented.
2. **Pre-Encoded Voice Prompts Required:** `rdna_cosyvoice.exe` consumes pre-encoded `*_ref.gguf` voice prompts. To convert raw `.wav` recordings into `*_ref.gguf`, run `cosyvoice-cli --frontend-only` (from the parent `cosyvoice.cpp` build) with `campplus.onnx` and `speech_tokenizer_v3.onnx`.
3. **Output Formats:** HTTP `/v1/audio/speech` outputs `wav` and `pcm` only (`mp3`, `opus`, `aac`, `flac`, `m4a`, `ogg` return HTTP `400 unsupported_format` to keep zero FFmpeg runtime dependencies).
4. **GPU Fast-Sampler PRNG:** Default fast decode uses a deterministic GPU `SplitMix64` PRNG (reproducible per seed, distinct trajectory from CPU `std::mt19937`). Pass `--exact-cpu-rng` when strict `std::mt19937` parity is needed.
5. **Japanese Kanji Frontend:** Upstream CosyVoice3-2512 weights frequently misread raw Japanese kanji if sent directly without kana conversion; convert Japanese kanji to hiragana/katakana in the caller frontend before synthesis for accurate pronunciation.

---

## Building from Source (Windows x64 + ROCm HIP)

Requirements:
- AMD ROCm HIP SDK for Windows (providing `lib\llvm\bin\clang++.exe`, `include\`, `lib\amdhip64.lib`, `lib\rocblas.lib`)
- Runtime DLLs on `PATH`: `amdhip64_7.dll`, `amd_comgr.dll`, `rocblas.dll`, `rocm_kpack.dll`, `libhipblaslt.dll`, `libtensilelite-host.dll`, `origami.dll`, plus `rocblas/library/`, `hipblaslt/library/<gfx>/`, and `.kpack/blas_lib_<gfx>.kpack` (all pre-bundled for `gfx1201` in the Hugging Face portable ZIP)

```powershell
# Compile 6-architecture RDNA 4+3 fat binary (gfx1200/1201/1100/1101/1102/1103) + run zero-spill ISA audit
$env:ROCM_SDK_DEVEL = "C:\Program Files\AMD\ROCm\7.x"  # or pass -RocmRoot
.\src\build.ps1 -AuditArchs

# Single-architecture fast build (e.g., RX 9070 only)
.\src\build.ps1 -Arch gfx1201
```

---

## Downloading or Packing Weights

### Option A: Download Prebuilt Portable Bundle & Standard Weights (Recommended)
Download directly from Hugging Face: **[Roland2531/CosyVoice3-2512-RDNA-HIP](https://huggingface.co/Roland2531/CosyVoice3-2512-RDNA-HIP)**

- **RX 9070 (`gfx1201`) Plug-and-Play (No ROCm SDK needed):** `bin/rdna_cosyvoice-v1.2-win64-rocm10.2-gfx1201.zip` (`214.65 MiB`) — bundles `rdna_cosyvoice.exe`, all 7 required ROCm 10.2 runtime DLLs (`amdhip64_7.dll`, `amd_comgr.dll`, `rocblas.dll`, `rocm_kpack.dll`, `libhipblaslt.dll`, `libtensilelite-host.dll`, `origami.dll`), `rocblas/library/`, `hipblaslt/library/gfx1201/`, `.kpack/blas_lib_gfx1201.kpack`, and AMD component licenses (verified under a stripped system-only `PATH`). Requires AMD Adrenalin driver + Microsoft VC++ 2015–2022 Redistributable (x64).
- **Other RDNA 4 (`gfx1200`) / RDNA 3 (`gfx1100–1103`) or Existing ROCm Users:** `bin/rdna_cosyvoice.exe` (`3.27 MiB` standalone 6-arch fat binary) paired with a system ROCm runtime providing the 7 DLLs and GPU kernel libraries matching your `gfx` target.

Verify checksums against [`SHA256SUMS.txt`](SHA256SUMS.txt).

### Option B: Pack Weights Locally from Source
```powershell
# Convert CosyVoice3-2512 F16 (HiFT-F32) GGUF -> .rcv3
python src/pack_cosyvoice_rdna.py --input CosyVoice3-2512_F16_HiFT-F32.gguf --output CosyVoice3_RDNA_Q8I.rcv3 --mode q8i
python src/pack_cosyvoice_rdna.py --input CosyVoice3-2512_F16_HiFT-F32.gguf --output CosyVoice3_RDNA_F16.rcv3 --mode f16

# Convert AP-BWE 24kto48k safetensors -> .rbwe
python src/pack_bwe_rdna.py --input-dir path/to/ap_bwe_24kto48k --output AP_BWE_24k48k_Q8I.rbwe --mode q8i
python src/pack_bwe_rdna.py --input-dir path/to/ap_bwe_24kto48k --output AP_BWE_24k48k_F16.rbwe --mode f16
```

---

## Quick Usage

### Standalone CLI (24 kHz or 48 kHz with AP-BWE)
```powershell
# 24 kHz synthesis
.\out\rdna_cosyvoice.exe `
  --model CosyVoice3_RDNA_Q8I.rcv3 `
  --prompt-speech voice_ref.gguf `
  --text "Hello, this is a native RDNA HIP synthesis test." `
  --seed 42 --output out_24k.wav

# 48 kHz synthesis with AP-BWE (lossless 0-10.5 kHz low-band preservation)
.\out\rdna_cosyvoice.exe `
  --model CosyVoice3_RDNA_Q8I.rcv3 `
  --bwe AP_BWE_24k48k_Q8I.rbwe `
  --prompt-speech voice_ref.gguf `
  --text "Hello, this is a 48 kHz AP-BWE synthesis test." `
  --seed 42 --stream --chunk-tokens 125 --output out_48k.wav
```

### OpenAI-Compatible HTTP Server (with Optional Voice Overlay & AP-BWE)
```powershell
.\out\rdna_cosyvoice.exe --api `
  --model CosyVoice3_RDNA_Q8I.rcv3 `
  --bwe AP_BWE_24k48k_Q8I.rbwe `
  --voice-prompt "speaker=voice_ref.gguf" `
  --host 127.0.0.1 --port 9880 --stream --chunk-tokens 125
  # Optional startup LoRA overlay:
  # --voice-adapter adapters/voice_overlay.gguf --voice-adapter-scale 0.7
```

```bash
curl -X POST http://127.0.0.1:9880/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"cosyvoice3-2512","voice":"speaker","input":"Hello from RDNA HIP!","response_format":"wav","stream":true}' \
  --output speech.wav
```

---

## Verification Tests

```powershell
$env:RDNA_CV3_EXE    = ".\out\rdna_cosyvoice.exe"
$env:RDNA_CV3_MODEL  = ".\models\CosyVoice3_RDNA_F16.rcv3"
$env:RDNA_CV3_PROMPT = "path\to\voice_ref.gguf"
# Optional: $env:RDNA_CV3_DLL_DIR = "path\to\rocm\bin"
# Optional: $env:RDNA_CV3_SOURCE_GGUF = "path\to\CosyVoice3-2512_F16_HiFT-F32.gguf"

python tests/verify_http_cli_parity.py
python tests/verify_audit_invariants.py
```

---

## Licensing & Attribution

- **Engine source code (`rdna-hip/`):** MIT License (same as parent `cosyvoice.cpp` repository).
- **CosyVoice3-2512 base model weights (`.rcv3`):** Apache-2.0 (FunAudioLLM/CosyVoice).
- **AP-BWE 24k→48k weights (`.rbwe`):** MIT License (`yxlu-0102/AP-BWE`).
- See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for full notices.
