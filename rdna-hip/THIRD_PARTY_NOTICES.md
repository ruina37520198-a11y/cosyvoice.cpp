# Third-Party Notices (`rdna-hip`)

This directory contains an independent native AMD ROCm HIP inference engine and weight packing tools. It interoperates with the following upstream open-source projects and model weights:

1. **FunAudioLLM / CosyVoice (CosyVoice3-2512)**
   - Upstream: https://github.com/FunAudioLLM/CosyVoice
   - License: Apache License 2.0
   - Scope: Base model architecture and `.rcv3` converted weights (`CosyVoice3_RDNA_F16.rcv3`, `CosyVoice3_RDNA_Q8I.rcv3`) remain subject to Apache-2.0.

2. **AP-BWE (Amplitude and Phase Bandwidth Extension)**
   - Upstream: https://github.com/yxlu-0102/AP-BWE
   - License: MIT License
   - Scope: 24 kHz → 48 kHz neural bandwidth extension model architecture and `.rbwe` converted weights (`AP_BWE_24k48k_F16.rbwe`, `AP_BWE_24k48k_Q8I.rbwe`).

3. **Lourdle / cosyvoice.cpp**
   - Upstream: https://github.com/Lourdle/cosyvoice.cpp
   - License: MIT License
   - Scope: CLI/HTTP API conventions, pre-encoded `prompt_speech` GGUF format, and `cosyvoice3-voice-overlay-v1` adapter compatibility.

4. **AMD ROCm HIP & rocBLAS**
   - Upstream: https://github.com/ROCm/ROCm
   - License: MIT / NCSA / Apache-2.0 with LLVM Exception (depending on component)
   - Scope: Dynamically linked runtime libraries (`amdhip64_7.dll`, `rocblas.dll`) required at build/runtime on Windows x64; not redistributed in this source directory.
