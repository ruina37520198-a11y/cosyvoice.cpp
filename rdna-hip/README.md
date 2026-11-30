# CosyVoice3 Native AMD RDNA 4 / RDNA 3 HIP Engine (`rdna-hip v1.1`)

Standalone, zero-GGML native AMD ROCm HIP inference engine for **CosyVoice3-2512** (Speech LLM + Flow-Matching DiT + native FP32 HiFT vocoder) with an optional native HIP **AP-BWE** 24 kHz → 48 kHz neural bandwidth extension stage.

## Version & Release Summary

| Field | Value |
|---|---|
| **Engine Version** | `rdna-hip v1.1` (`2026-12-01`) |
| **Base TTS Model** | [FunAudioLLM/CosyVoice3-2512](https://github.com/FunAudioLLM/CosyVoice) (24 kHz native, Apache-2.0) |
| **Optional 48 kHz BWE** | [AP-BWE 24k→48k](https://github.com/yxlu-0102/AP-BWE) (separate optional `.rbwe`, MIT) |
| **Prebuilt Portable Bundle & Weights** | [Hugging Face: `Roland2531/CosyVoice3-2512-RDNA-HIP`](https://huggingface.co/Roland2531/CosyVoice3-2512-RDNA-HIP) (`bin/rdna_cosyvoice-v1.1-win64-rocm10.2-gfx1201.zip` all-in-one RX 9070 bundle, standalone `bin/rdna_cosyvoice.exe`, plus `.rcv3` & `.rbwe`) |
| **Repository Branch** | [GitHub: `ruina37520198-a11y/cosyvoice.cpp` (`main`)](https://github.com/ruina37520198-a11y/cosyvoice.cpp/tree/main) |
| **Verified Hardware** | **AMD Radeon RX 9070 (`gfx1201`) hardware-verified** (Windows x64); RDNA 3 (`gfx1100–1103`) & `gfx1200` compiled + ISA zero-spill audited only |

> **Unofficial community implementation:** This engine is an independent native HIP re-implementation of CosyVoice3-2512 inference and is not affiliated with or endorsed by FunAudioLLM / Alibaba.

---

## Hardware Support & Verification Status

| Architecture | Targets | Build / ISA Audit | Real-Silicon Hardware Test |
|---|---|---|---|
| **RDNA 4** | `gfx1201` (RX 9070 series) | Compiled + **80/80 kernels, `VGPR_Spill=0, SGPR_Spill=0`** | **Verified on AMD Radeon RX 9070** (Windows 11 x64, ROCm HIP + rocBLAS) |
| **RDNA 4** | `gfx1200` | Compiled + **80/80 kernels, `VGPR_Spill=0, SGPR_Spill=0`** | **Not hardware-tested** (compile & ISA audit only) |
| **RDNA 3** | `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103` | Compiled + **80/80 kernels, `VGPR_Spill=0, SGPR_Spill=0`** | **Not hardware-tested** (compile & ISA audit only) |

Please report RDNA 3 (`gfx110x`) or `gfx1200` real-hardware test results via GitHub Issues.

---

## Key Features

- **Native Wave32 RDNA HIP Kernels + HIP Graph LLM Decode:** Custom Wave32 kernels using `v_dot2_f32_f16` / `v_dot4_i32_i8` / `v_permlane16_swap`, FP32 accumulation, single shared dynamic VRAM scratch slab (with atomic post-OOM self-healing), and only 5 Windows DLL imports (`amdhip64_7.dll`, `rocblas.dll`, `WS2_32.dll`, `SHELL32.dll`, `KERNEL32.dll`).
- **Dual-Precision `.rcv3` Weight Formats** (downloadable from [Hugging Face](https://huggingface.co/Roland2531/CosyVoice3-2512-RDNA-HIP)):
  - **Audio-Lossless (`F16_F32`, `CosyVoice3_RDNA_F16.rcv3`):** FP16 LLM & DiT weights + native FP32 HiFT/F0/embeddings/norms/LM-head.
  - **Quantized (`Q8I_F32`, `CosyVoice3_RDNA_Q8I.rcv3`):** Wave32-SoA symmetric `Q8I-G64` (`group_size=64`) on LLM (96 matrices) and DiT (88 matrices) linear layers; HiFT vocoder, F0 predictor, embeddings, norms, and LM-head remain native FP32/FP16.
- **Optional Native 24 kHz → 48 kHz AP-BWE (`--bwe <model.rbwe>`):** Separate optional `.rbwe` weights (`AP_BWE_24k48k_F16.rbwe` or `AP_BWE_24k48k_Q8I.rbwe`) using in-LDS 1024-pt FFT/iFFT (zero `rocfft.dll` dependency). Default `lossless_low` mode preserves the original 0–10.5 kHz band and applies a `-100 dB` silence floor gate; pass `--bwe-raw` for full-band AP-BWE output.
- **CosyVoice3 Synthesis Modes & Streaming:**
  - `ZERO_SHOT`, `INSTRUCT` (with L0–L17 instruction-body attention mask isolating instructions from speech tokens while keeping L18–L23 prosody access), and `CROSS_LINGUAL`.
  - Streaming synthesis (`--stream --chunk-tokens 125`) with bidirectional DiT (`ditkv0`), locked `emitted_mel_frames`, cosine crossfade handoff, and deferred 44-byte RIFF/WAV header emission.
- **LoRA / Voice Overlay Compatibility:**
  - Startup GPU merge for `cosyvoice3-voice-overlay-v1` GGUF adapters (`--voice-adapter`, `--voice-adapter-scale`), supporting both F16 and Q8I base `.rcv3` models.
  - Dynamic per-request rank-4 Q/V ASMR LoRA hot-toggle (`--asmr-lora` (or env override)) with exact restoration (`max_abs_diff = 0.0`).
- **OpenAI-Compatible HTTP Server + CLI:**
  - `GET /healthz`, `GET /v1/models`, `POST /v1/audio/speech` (`wav` and `pcm`, streaming & non-streaming), plus standalone one-shot CLI mode.

---

## What's New in `v1.1` (`2026-12-01`)

- **Faster F16 Decode & `O(K)` Streaming Vocoder:** 4-row-per-warp F16/F32 GEMV (`x`-reuse + wide-K K-split for `down_proj`), 8-warp GQA decode attention, and `O(K)` streaming HiFT (`skip_mel`) + AP-BWE (`start24` + 53 ms right-context holdback) improve warm RX 9070 server RTF by ~14% (`0.150 -> 0.129 s/s` with 48 kHz BWE) and cut multi-chunk streaming HiFT/BWE latency by 2.5×–4.1×.
- **Zero-Spill Bounded-VRAM Slow Speeds (`0.25–0.75`):** Overlap-discard chunked HiFT (`PAD_L=48, PAD_R=16` with exact global F0 and cumulative SineGen2 phase) plus post-request scratch shrinking keep RX 9070 VRAM completely flat (`~2,099 MiB` dedicated / `116 MiB` shared RAM) even on 100 s+ `speed=0.25` utterances (`23.6 s -> 4.8 s`, zero post-request degradation).
- **Low-CPU Blocking GPU Sync:** `hipDeviceScheduleBlockingSync` eliminates busy-wait polling during GPU synthesis (active single-core CPU drops from ~89% to ~16–20% with zero latency regression).
- **`O(L log L)` Min-Heap BPE Tokenizer:** Exact leftmost-tie-breaking BPE accelerates 4,096-character CJK runs from `~1.11 s` to `< 70 ms` (18/18 differential exact parity vs Python `regex`).
- **Strict HTTP/CLI Boundary Hardening & Structured Errors:** Strict UTF-8 + RFC 8259 JSON validation (`400 invalid_json`), `413 Payload Too Large` / `431 Request Header Fields Too Large` with graceful TCP drain, pre-synthesis capacity & 2,048-token HTTP budget checks (`400 context_length_exceeded` / `400 input_too_long`), runtime token/KV exhaustion reporting (`500 token_limit_reached`), deferred streaming HTTP 200 headers with accurate mid-stream truncation & `sent_bytes` logging, unified CLI/HTTP parameter validation (`speed in [0.25, 4.0]`, `chunk_tokens >= 1`, strict unrecognized-flag & output-path pre-checks), and LIFO exception-safe async stream synchronization guards.

---

## Measured Benchmarks (AMD Radeon RX 9070 `gfx1201`, Windows x64)

All numbers below are from actual runs on an AMD Radeon RX 9070 (`gfx1201`) recorded in the verification suite (`BENCHMARK_REPORT.json`), comparing against the optimized `cosyvoice.cpp` Vulkan F16 (`HiFT-F32`) baseline on the same GPU.

### Model Footprint, VRAM & Load Time (24 kHz Base)

| Runtime / Model | File Size | Cold Load | VRAM Weights | Shared Scratch | Total Init VRAM |
|---|---:|---:|---:|---:|---:|
| `cosyvoice.cpp` Vulkan F16 (`HiFT-F32`) | 1.67 GiB | 2,841.6 ms | 1,164.2 MB | — | ~1,212 MB (+KV/work) |
| **RDNA-HIP `CosyVoice3_RDNA_F16.rcv3`** | **1.41 GiB** | **664.1 ms** | 1,178.9 MB | 281.1 MB | 1,614.1 MB |
| **RDNA-HIP `CosyVoice3_RDNA_Q8I.rcv3`** | **957.9 MiB** | **890.1 ms** | **694.0 MB** | 281.1 MB | **1,129.1 MB** |

### End-to-End Inference Speed (24 kHz, Lower RTF is Better)

| Test Case | `F16` Audio | `F16` LLM tok/s | `F16` Flow+HiFT | `F16` Total / **RTF** | `Q8I` Audio | `Q8I` LLM tok/s | `Q8I` Flow+HiFT | `Q8I` Total / **RTF** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zh_short` | 5.68 s | 397.9 tok/s | 155.0 ms | 523.0 ms (**0.092**) | 3.96 s | 446.3 tok/s | 138.4 ms | 370.2 ms (**0.093**) |
| `zh_medium` | 16.00 s | 356.2 tok/s | 397.5 ms | 1,552.7 ms (**0.097**) | 12.88 s | 467.3 tok/s | 270.2 ms | 983.5 ms (**0.076**) |
| `zh_long_stream` (`ct=125`, 5 chunks) | 23.88 s | 326.3 tok/s | 1,704.5 ms | 3,695.2 ms (**0.155**, TTFA 487.7 ms) | 21.96 s | 406.3 tok/s | 1,740.5 ms | 3,250.9 ms (**0.148**, TTFA 404.5 ms) |
| `ja_medium` | 7.80 s | 347.0 tok/s | 182.5 ms | 763.3 ms (**0.098**) | 7.72 s | 417.3 tok/s | 176.2 ms | 656.1 ms (**0.085**) |
| `zh_instruct_leak` | 2.68 s | 380.9 tok/s | 131.2 ms | 313.4 ms (**0.117**) | 4.44 s | 548.5 tok/s | 129.3 ms | 341.3 ms (**0.077**) |
| `zh_speed_120` (`speed=1.2`) | 4.72 s | 439.4 tok/s | 142.8 ms | 475.8 ms (**0.101**) | 3.30 s | 558.7 tok/s | 121.5 ms | 305.6 ms (**0.093**) |

*Reference Vulkan F16 (`HiFT-F32`) baseline on the same RX 9070:* warm LLM throughput `228–457 tok/s`; Token2Wav (`Flow+HiFT`) `1,132.5 ms` on 10.96 s (`zh_medium`, ~103 ms per audio second vs ~21–25 ms/s on RDNA-HIP) and `2,429.8 ms` on 17.44 s (`zh_long_stream`). Note that sampling sequences naturally vary slightly in length across quantizations/PRNGs; per-second RTF and tok/s reflect normalized throughput.

### Precision & Quantization Audit

| Metric | Reference | RDNA-HIP `F16` | RDNA-HIP `Q8I-G64` | Notes |
|---|---|---:|---:|---|
| **DiT Mel SNR** | Pure FP32 reference | **50.87 dB** | **42.93 dB** | Vulkan F16 baseline: `33.71 dB` |
| **HiFT Vocoder SNR** | PyTorch FP32 reference | **105.07 dB** (dec+iSTFT) / **59.88 dB** (E2E) | **105.07 dB** / **59.88 dB** | 100% native FP32 in both models |
| **LLM KL Divergence** | FP32 / F16 reference | `2e-6` – `1.8e-5` (`90/90` exact prefix on `zh_short`) | `4.19e-4` – `9.34e-3` | `det_diff == 0.0` (fixed seed) |
| **Weight Quant SNR** | Original F16/F32 tensors | Lossless | LLM (96 mat): avg **44.19 dB** (min `43.48 dB`)<br>DiT (88 mat): avg **42.95 dB** (min `38.71 dB`) | Symmetric per-64-element group |
| **AP-BWE 48 kHz** | PyTorch FP32 AP-BWE | `40.25 dB` (`zh_short`) / `37.20 dB` (`zh_instruct_leak`) | `40.28 dB` / `37.43 dB` (32 pwconv avg **42.94 dB**, min `40.02 dB`) | RX 9070 latency: `4.7–21.0 ms` (4–6 s audio ~13–19 ms, 15 s ~53 ms) |
| **ASMR LoRA Restore** | Before vs after toggle | `0.0` max abs diff | `0.0` max abs diff | Bit-exact weight restoration |

---

## Known Limitations

1. **Windows x64 Only (currently):** Uses `build.ps1` and Winsock2 (`WS2_32.dll`). A Linux POSIX build is not yet implemented.
2. **Pre-Encoded Voice Prompts Required:** `rdna_cosyvoice.exe` consumes pre-encoded `*_ref.gguf` voice prompts. To convert raw `.wav` recordings into `*_ref.gguf`, run `cosyvoice-cli --frontend-only` (from the parent `cosyvoice.cpp` build) with `campplus.onnx` and `speech_tokenizer_v3.onnx`.
3. **Output Formats:** HTTP `/v1/audio/speech` outputs `wav` and `pcm` only (`mp3`, `opus`, `aac`, `flac`, `m4a`, `ogg` return HTTP `400 unsupported_format` to keep zero FFmpeg runtime dependencies).
4. **GPU Fast-Sampler PRNG:** Default fast decode uses a deterministic GPU `SplitMix64` PRNG (reproducible per seed, distinct trajectory from CPU `std::mt19937`). Pass `--exact-cpu-rng` when strict `std::mt19937` parity is needed.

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

- **RX 9070 (`gfx1201`) Plug-and-Play (No ROCm SDK needed):** `bin/rdna_cosyvoice-v1.1-win64-rocm10.2-gfx1201.zip` (`214.60 MiB`) — bundles `rdna_cosyvoice.exe`, all 7 required ROCm 10.2 runtime DLLs (`amdhip64_7.dll`, `amd_comgr.dll`, `rocblas.dll`, `rocm_kpack.dll`, `libhipblaslt.dll`, `libtensilelite-host.dll`, `origami.dll`), `rocblas/library/`, `hipblaslt/library/gfx1201/`, `.kpack/blas_lib_gfx1201.kpack`, and AMD component licenses (verified under a stripped system-only `PATH`). Requires AMD Adrenalin driver + Microsoft VC++ 2015–2022 Redistributable (x64).
- **Other RDNA 4 (`gfx1200`) / RDNA 3 (`gfx1100–1103`) or Existing ROCm Users:** `bin/rdna_cosyvoice.exe` (`2.99 MiB` standalone 6-arch fat binary) paired with a system ROCm runtime providing the 7 DLLs and GPU kernel libraries matching your `gfx` target.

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
$env:RDNA_CV3_MODEL  = ".\models\CosyVoice3_RDNA_Q8I.rcv3"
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
