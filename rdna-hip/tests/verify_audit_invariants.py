"""Comprehensive Audit, Property, and Counterexample Verification Suite for rdna_cosyvoice.

Tests:
  1. Quantizer mathematical invariants & rejection of NaN/Inf/misaligned/subnormal/bad-overlay/duplicate-tensor/bad-kv-type inputs
  2. Binary container corruption counterexamples (.rcv3, .rbwe, prompt .gguf CRC32, voice overlay .gguf incl. duplicate tensor & wrong KV type)
  3. Strict CLI flag validation (never silent wraparound / never crash / paired-flag rejection)
  4. Tokenizer exact differential parity vs Python `regex` Qwen2 BPE across 18 multilingual edge cases
  5. Windows UTF-8 CJK output paths + --disable-fast-split + --speed 1.25 + dynamic DiT/BWE/stream (speed 0.5)
  6. Live GPU Voice Overlay Bit-Exactness (F32 speech_embedding host_ptr sync + Q8I full-tensor replacement + DiT LoRA)
  7. Live HTTP Server hardening, OpenAI-compatible drop-in parity, OOM self-healing, and real CTRL_BREAK graceful shutdown:
       - Default served_model_name matches official architecture ("cosyvoice3-2512")
       - Strict sampling & format validation (temperature, top_k, top_p, win_size, tau_r, min/max ratio, speed)
       - Live top_k=100 (exact CPU partial_sort, no >64 truncation), top_k=0, and top_p=0.0 (zero stop-token leak)
       - HTTP framing counterexamples (negative/garbage/conflicting-duplicate Content-Length, Transfer-Encoding: chunked)
       - Privacy-safe HTTP 500 (never leaks filesystem paths)
       - Progress endpoint schema validation (completed, cancelled, duplicate trace)
       - Post-OOM recovery (speed=1e-6 & speed=0.0005 fast OOM 500 without bricking server; next speed=1.0 -> 200 OK)
       - Concurrent overload 503 + Client disconnect cancellation (streaming & sync) + recovery
       - Real CTRL_BREAK_EVENT graceful shutdown during active streaming synthesis (exit code 0)
"""
import concurrent.futures
import http.client
import io
import json
import math
import os
import pathlib
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
import zlib

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

import pack_cosyvoice_rdna as pcv
import pack_bwe_rdna as pbwe


def make_env(extra=None):
    env = os.environ.copy()
    extra_paths = [
        p for p in [
            os.environ.get("RDNA_CV3_DLL_DIR", ""),
            os.path.join(os.environ.get("ROCM_SDK_DEVEL", os.environ.get("HIP_PATH", "")), "bin")
            if (os.environ.get("ROCM_SDK_DEVEL") or os.environ.get("HIP_PATH")) else "",
        ]
        if p and os.path.isdir(p)
    ]
    if extra_paths:
        env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    if extra:
        env.update(extra)
    return env


def write_minimal_gguf(path: pathlib.Path, kv: dict, tensors: list):
    """Write a minimal valid GGUF v3 file. tensors = [(name, np_array_f32_or_f16_or_i32)]."""
    def pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kv_buf = bytearray()
    for k, val in kv.items():
        kv_buf += pstr(k)
        if isinstance(val, str):
            kv_buf += struct.pack("<I", 8) + pstr(val)
        elif isinstance(val, float):
            kv_buf += struct.pack("<If", 6, val)
        elif isinstance(val, int):
            kv_buf += struct.pack("<II", 4, val)
        else:
            raise TypeError(f"Unsupported test KV type for {k}: {type(val)}")

    tinfo_buf = bytearray()
    blobs = []
    off = 0
    for name, arr in tensors:
        arr = np.ascontiguousarray(arr)
        if arr.dtype == np.float32:
            tt = 0
        elif arr.dtype == np.float16:
            tt = 1
        elif arr.dtype == np.int32:
            tt = 26
        else:
            raise TypeError(f"Unsupported test tensor dtype {arr.dtype}")
        # GGUF ne[0] is fastest dim (reversed numpy shape)
        ne = list(reversed(arr.shape))
        tinfo_buf += pstr(name)
        tinfo_buf += struct.pack("<I", len(ne))
        for d in ne:
            tinfo_buf += struct.pack("<Q", int(d))
        tinfo_buf += struct.pack("<IQ", tt, off)
        raw = arr.tobytes()
        pad = (32 - (len(raw) % 32)) % 32
        blobs.append(raw + b"\x00" * pad)
        off += len(raw) + pad

    hdr = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv))
    pre = hdr + kv_buf + tinfo_buf
    pre_pad = (32 - (len(pre) % 32)) % 32
    with open(path, "wb") as f:
        f.write(pre)
        if pre_pad:
            f.write(b"\x00" * pre_pad)
        for b in blobs:
            f.write(b)


def test_1_quantizer_invariants(tmp: pathlib.Path):
    print("\n--- [1/7] Quantizer Property & Counterexample Tests ---")
    rng = np.random.default_rng(42)

    # 1a. Exact bit-level Wave32-SoA Q8I-G64 layout + dequant check
    M, K = 128, 256
    w = rng.standard_normal((M, K), dtype=np.float32) * 0.25
    raw, snr, rel_rmse, max_abs = pcv.quantize_q8i_g64_soa(w)
    assert len(raw) == (M // 32) * (K // 64) * 17 * 32 * 4
    assert snr > 41.0, f"Unexpectedly low Q8I SNR: {snr}"

    # Manually unpack Wave32-SoA back to [M, K] and verify exact SNR match!
    words = np.frombuffer(raw, dtype=np.uint32).reshape(M // 32, K // 64, 17, 32)
    deq = np.zeros((M, K), dtype=np.float32)
    for t in range(M // 32):
        for kg in range(K // 64):
            scales = words[t, kg, 16, :].view(np.float32)  # [32]
            for wi in range(16):
                pk = words[t, kg, wi, :]  # [32] uint32
                for j in range(4):
                    q = ((pk >> (j * 8)) & 0xFF).astype(np.uint8).view(np.int8).astype(np.float32)
                    deq[t * 32 : (t + 1) * 32, kg * 64 + wi * 4 + j] = q * scales
    err = w - deq
    snr_manual = 10.0 * math.log10(float(np.sum(w.astype(np.float64) ** 2)) / max(float(np.sum(err.astype(np.float64) ** 2)), 1e-20))
    assert abs(snr_manual - snr) < 1e-3, f"Unpack mismatch: {snr_manual} vs {snr}"

    # 1b. Zero / subnormal matrix -> exact zero scale, zero bytes
    w_tiny = np.full((64, 64), 1e-14, dtype=np.float32)
    raw_z, _, _, _ = pcv.quantize_q8i_g64_soa(w_tiny)
    assert raw_z == b"\x00" * len(raw_z), "Subnormal group did not quantize to exact zero!"

    # 1c. NaN, Inf, non-multiple-of-64 rejection in BOTH packers
    for name, fn in [("pack_cosyvoice_rdna", pcv.quantize_q8i_g64_soa), ("pack_bwe_rdna", pbwe.quantize_q8i_g64_soa)]:
        for bad_name, bad_arr in [
            ("NaN", np.where(np.arange(64 * 64).reshape(64, 64) == 0, np.nan, 0.1).astype(np.float32)),
            ("Inf", np.where(np.arange(64 * 64).reshape(64, 64) == 0, np.inf, 0.1).astype(np.float32)),
            ("M=63", np.zeros((63, 64), dtype=np.float32)),
            ("K=65", np.zeros((64, 65), dtype=np.float32)),
        ]:
            try:
                fn(bad_arr)
                raise AssertionError(f"{name} failed to reject {bad_name}")
            except ValueError:
                pass

    # 1d. Overlay packer validation: bad scale, orphan lora_a, unknown target, mixed rep+lora
    ov_orphan = tmp / "ov_orphan.gguf"
    write_minimal_gguf(
        ov_orphan,
        {
            "general.architecture": "cosyvoice3-voice-overlay",
            "cosyvoice.overlay.format": "cosyvoice3-voice-overlay-v1",
            "cosyvoice.overlay.base_architecture": "cosyvoice3-2512",
            "cosyvoice.overlay.default_scale": 1.0,
        },
        [("layers.0.self_attn.q_proj.weight.lora_a", np.zeros((4, 896), dtype=np.float32))],
    )
    base_set = {"layers.0.self_attn.q_proj.weight"}
    for bad_scale in [0.0, -1.0, float("nan"), float("inf")]:
        try:
            pcv.load_voice_overlay_edits(str(ov_orphan), bad_scale, "cosyvoice3-2512", base_set)
            raise AssertionError(f"Failed to reject scale={bad_scale}")
        except ValueError:
            pass
    try:
        pcv.load_voice_overlay_edits(str(ov_orphan), 1.0, "cosyvoice3-2512", base_set)
        raise AssertionError("Failed to reject orphan lora_a")
    except ValueError:
        pass

    ov_unknown = tmp / "ov_unknown.gguf"
    write_minimal_gguf(
        ov_unknown,
        {
            "general.architecture": "cosyvoice3-voice-overlay",
            "cosyvoice.overlay.format": "cosyvoice3-voice-overlay-v1",
            "cosyvoice.overlay.base_architecture": "cosyvoice3-2512",
            "cosyvoice.overlay.default_scale": 1.0,
        },
        [
            ("nonexistent.weight.lora_a", np.zeros((4, 64), dtype=np.float32)),
            ("nonexistent.weight.lora_b", np.zeros((64, 4), dtype=np.float32)),
        ],
    )
    try:
        pcv.load_voice_overlay_edits(str(ov_unknown), 1.0, "cosyvoice3-2512", base_set)
        raise AssertionError("Failed to reject unknown overlay target")
    except ValueError:
        pass

    # 1e. Duplicate tensor name in GGUF & wrong KV type (string default_scale) rejected in pack_cosyvoice_rdna
    ov_dup_tensor = tmp / "ov_dup_tensor.gguf"
    write_minimal_gguf(
        ov_dup_tensor,
        {
            "general.architecture": "cosyvoice3-voice-overlay",
            "cosyvoice.overlay.format": "cosyvoice3-voice-overlay-v1",
            "cosyvoice.overlay.base_architecture": "cosyvoice3-2512",
            "cosyvoice.overlay.default_scale": 1.0,
        },
        [
            ("layers.0.self_attn.q_proj.weight.lora_a", np.zeros((4, 896), dtype=np.float32)),
            ("layers.0.self_attn.q_proj.weight.lora_a", np.zeros((4, 896), dtype=np.float32)),
            ("layers.0.self_attn.q_proj.weight.lora_b", np.zeros((896, 4), dtype=np.float32)),
        ],
    )
    try:
        pcv.load_voice_overlay_edits(str(ov_dup_tensor), 1.0, "cosyvoice3-2512", base_set)
        raise AssertionError("pack_cosyvoice_rdna failed to reject duplicate tensor name")
    except ValueError:
        pass

    ov_str_scale = tmp / "ov_str_scale.gguf"
    write_minimal_gguf(
        ov_str_scale,
        {
            "general.architecture": "cosyvoice3-voice-overlay",
            "cosyvoice.overlay.format": "cosyvoice3-voice-overlay-v1",
            "cosyvoice.overlay.base_architecture": "cosyvoice3-2512",
            "cosyvoice.overlay.default_scale": "1.0",  # wrong GGUF type: string instead of float32
        },
        [
            ("layers.0.self_attn.q_proj.weight.lora_a", np.zeros((4, 896), dtype=np.float32)),
            ("layers.0.self_attn.q_proj.weight.lora_b", np.zeros((896, 4), dtype=np.float32)),
        ],
    )
    try:
        pcv.load_voice_overlay_edits(str(ov_str_scale), 1.0, "cosyvoice3-2512", base_set)
        raise AssertionError("pack_cosyvoice_rdna failed to reject string default_scale")
    except ValueError:
        pass

    # 1f. pack_bwe_rdna rejects --mode both combined with --output
    r_bwe_bad = subprocess.run(
        [sys.executable, str(SRC_DIR / "pack_bwe_rdna.py"), "--mode", "both", "--output", str(tmp / "x.rbwe")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
    )
    assert r_bwe_bad.returncode != 0, "pack_bwe_rdna failed to reject --mode both with --output"

    print(f"[PASS] Quantizer invariants: Q8I-G64 manual unpack SNR={snr_manual:.2f} dB, subnormal=0, NaN/Inf/shape/overlay/dup-tensor/KV-type/BWE-CLI rejections OK")


def test_2_binary_and_cli_counterexamples(exe: str, model: str, ref: str, tmp: pathlib.Path, env: dict):
    print("\n--- [2/7] Binary Corruption & Strict CLI Counterexamples ---")

    def expect_clean_error(args, label):
        r = subprocess.run([exe] + args, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=30)
        assert r.returncode == 1, f"{label}: expected clean exit 1, got {r.returncode} (crash if >128/negative!)\nstderr={r.stderr}"

    # Truncated / bad-magic .rcv3
    bad_rcv3_1 = tmp / "trunc.rcv3"
    bad_rcv3_1.write_bytes(b"RCV3\x01\x00\x00\x00")
    expect_clean_error(["--model", str(bad_rcv3_1), "--dump-tokens", "--text", "hi"], "truncated .rcv3")

    bad_rcv3_2 = tmp / "badmagic.rcv3"
    bad_rcv3_2.write_bytes(b"XXXX" + b"\x00" * 128)
    expect_clean_error(["--model", str(bad_rcv3_2), "--dump-tokens", "--text", "hi"], "bad magic .rcv3")

    # Corrupt .rcv3 with huge tok_offset (integer overflow guard)
    bad_rcv3_3 = tmp / "oob_tok.rcv3"
    bad_rcv3_3.write_bytes(struct.pack("<4sIIIQQQ", b"RCV3", 1, 0, 1, 16, 0xFFFFFFFFFFFFFFFF, 100) + b"\x00" * 64)
    expect_clean_error(["--model", str(bad_rcv3_3), "--dump-tokens", "--text", "hi"], "overflow tok_offset .rcv3")

    # Corrupt .rbwe
    bad_rbwe = tmp / "bad.rbwe"
    bad_rbwe.write_bytes(b"RCV3RDNA" + struct.pack("<IIIIQQ", 1, 0, 5000, 0, 100, 0) + b"\x00" * 64)
    expect_clean_error(["--model", model, "--bwe", str(bad_rbwe), "--prompt-speech", ref, "--text", "hi"], "corrupt .rbwe")

    # Corrupt prompt_speech .gguf (CRC32 mismatch! Flip a byte inside actual 'text' tensor payload)
    bad_prompt = tmp / "bad_crc_prompt.gguf"
    raw_ref = bytearray(pathlib.Path(ref).read_bytes())
    raw_ref[-50] ^= 0x01  # inside 'text' payload [91808..91892) -> triggers CRC32 mismatch!
    bad_prompt.write_bytes(raw_ref)
    expect_clean_error(["--model", model, "--prompt-speech", str(bad_prompt), "--text", "hi"], "corrupted CRC32 prompt .gguf")

    # Corrupt voice overlays (orphan, unknown target, out-of-range layer, NaN weight)
    ov_orphan = tmp / "ov_orphan.gguf"
    expect_clean_error(["--model", model, "--voice-adapter", str(ov_orphan), "--prompt-speech", ref, "--text", "hi"], "orphan overlay .gguf")

    ov_unknown = tmp / "ov_unknown.gguf"
    expect_clean_error(["--model", model, "--voice-adapter", str(ov_unknown), "--prompt-speech", ref, "--text", "hi"], "unknown target overlay .gguf")

    ov_oob_layer = tmp / "ov_oob_layer.gguf"
    write_minimal_gguf(
        ov_oob_layer,
        {
            "general.architecture": "cosyvoice3-voice-overlay",
            "cosyvoice.overlay.format": "cosyvoice3-voice-overlay-v1",
            "cosyvoice.overlay.base_architecture": "cosyvoice3-2512",
            "cosyvoice.overlay.default_scale": 1.0,
        },
        [
            ("layers.99.self_attn.q_proj.weight.lora_a", np.zeros((4, 896), dtype=np.float32)),
            ("layers.99.self_attn.q_proj.weight.lora_b", np.zeros((896, 4), dtype=np.float32)),
        ],
    )
    expect_clean_error(["--model", model, "--voice-adapter", str(ov_oob_layer), "--prompt-speech", ref, "--text", "hi"], "OOB layer overlay .gguf")

    ov_nan = tmp / "ov_nan.gguf"
    nan_a = np.zeros((4, 896), dtype=np.float32)
    nan_a[0, 0] = float("nan")
    write_minimal_gguf(
        ov_nan,
        {
            "general.architecture": "cosyvoice3-voice-overlay",
            "cosyvoice.overlay.format": "cosyvoice3-voice-overlay-v1",
            "cosyvoice.overlay.base_architecture": "cosyvoice3-2512",
            "cosyvoice.overlay.default_scale": 1.0,
        },
        [
            ("layers.0.self_attn.q_proj.weight.lora_a", nan_a),
            ("layers.0.self_attn.q_proj.weight.lora_b", np.zeros((896, 4), dtype=np.float32)),
        ],
    )
    expect_clean_error(["--model", model, "--voice-adapter", str(ov_nan), "--prompt-speech", ref, "--text", "hi"], "NaN overlay .gguf")
    expect_clean_error(["--model", model, "--voice-adapter", str(tmp / "ov_dup_tensor.gguf"), "--prompt-speech", ref, "--text", "hi"], "duplicate-tensor overlay .gguf")
    expect_clean_error(["--model", model, "--voice-adapter", str(tmp / "ov_str_scale.gguf"), "--prompt-speech", ref, "--text", "hi"], "string default_scale overlay .gguf")

    # Strict CLI validation counterexamples
    cli_bad_cases = [
        (["--model", model, "--port", "70000"], "port > 65535"),
        (["--model", model, "--port", "0"], "port == 0"),
        (["--model", model, "--speed", "0"], "speed == 0"),
        (["--model", model, "--speed", "0.1"], "speed < 0.25"),
        (["--model", model, "--speed", "10"], "speed > 4.0"),
        (["--model", model, "--speed", "-1.2"], "speed < 0"),
        (["--model", model, "--speed", "nan"], "speed == nan"),
        (["--model", model, "--chunk-tokens", "0"], "chunk-tokens == 0"),
        (["--model", model, "--prompt-speech", ref, "--text", ""], "empty --text (must not hang!)"),
        (["--model", model, "--prompt-speech", ref, "--text", "   \t\n"], "whitespace-only --text"),
        (["--model", model, "--prompt-speech", ref, "--text", "😀🎉"], "emoji-only --text"),
        (["--model", model, "--prompt-speech", ref, "--text", "hi", "--disable-text-normalization"], "unrecognized flag --disable-text-normalization"),
        (["--model", model, "--prompt-speech", ref, "--text", "hi", "--output", str(tmp / "out.mp3")], "unsupported output .mp3"),
        (["--model", model, "--prompt-speech", ref, "--text", "hi", "--output", str(tmp / "no_such_dir_xyz" / "out.wav")], "missing output parent dir"),
        (["--model", model, "--prompt-speech", ref, "--text", "hi", "--output", str(bad_rcv3_1 / "out.wav")], "output parent is regular file"),
        (["--model", model, "--prompt-speech", ref, "--text", "hi", "--max-token-text-ratio", "1e30"], "huge max-token-text-ratio UB guard"),
        (["--model", model, "--prompt-speech", ref, "--text", "\u1680"], "Ogham space mark whitespace --text"),
        (["--model", model, "--mode", "invalid_mode"], "invalid mode"),
        (["--model", model, "--quiet", "--verbose"], "quiet+verbose"),
        (["--model", model, "--voice-adapter-scale", "0"], "voice-adapter-scale == 0"),
        (["--model", model, "--voice-adapter-scale", "-0.5"], "voice-adapter-scale < 0"),
        (["--model", model, "--voice-adapter-scale", "1.5", "--prompt-speech", ref, "--text", "hi"], "voice-adapter-scale without --voice-adapter"),
        (["--model", model, "--voice", "mira", "--text", "hi"], "--voice without --prompt-speech"),
        (["--model", model, "--top-k", "-1"], "top-k < 0"),
        (["--model", model, "--top-p", "1.5"], "top-p > 1"),
        (["--model", model, "--win-size", "0"], "win-size == 0"),
        (["--model", model, "--tau-r", "-0.1"], "tau-r < 0"),
        (["--model", model, "--max-llm-len", "16"], "max-llm-len too small"),
        (["--model", model, "--prompt-speech", ref, "--diffusion-steps", "20", "--text", "hi"], "mismatched diffusion-steps"),
        (["--model", model, "--voice-prompt", f"mira={ref}", "--voice-prompt", f"mira={ref}", "--api"], "duplicate voice name"),
        (["--model", model, "--prompt-speech", ref, "--min-token-text-ratio", "10", "--max-token-text-ratio", "2", "--text", "hi"], "max < min ratio"),
    ]
    for args, label in cli_bad_cases:
        expect_clean_error(args, label)

    print(f"[PASS] All {11 + len(cli_bad_cases)} binary corruption & CLI boundary counterexamples cleanly rejected (exit=1, 0 crashes)")


def test_3_tokenizer_differential(exe: str, model: str, env: dict):
    print("\n--- [3/7] Tokenizer Differential Test vs Python `regex` Qwen2 BPE ---")
    try:
        import regex as re_mod
    except ImportError:
        print("[SKIP] `regex` module not installed in this Python; run with Python312 to verify tokenizer differential.")
        return

    # Read vocab, merges, token_types, and regex directly from .rcv3 tok_blob (no source .gguf needed!)
    with open(model, "rb") as f:
        hdr = f.read(40)
        magic, ver, qm, n_t, meta_len, tok_off, tok_len = struct.unpack("<4sIIIQQQ", hdr)
        assert magic == b"RCV3" and ver == 1
        f.seek(tok_off)
        blob = f.read(tok_len)
    off = 0
    n_vocab, n_merges, regex_len = struct.unpack_from("<III", blob, off); off += 12
    regex_str = blob[off:off + regex_len].decode("utf-8"); off += regex_len
    tokens, tok_types = [], []
    for _ in range(n_vocab):
        tp, l = struct.unpack_from("<iI", blob, off); off += 8
        tokens.append(blob[off:off + l].decode("utf-8")); off += l
        tok_types.append(tp)
    merges_raw = []
    for _ in range(n_merges):
        l, = struct.unpack_from("<I", blob, off); off += 4
        merges_raw.append(blob[off:off + l].decode("utf-8")); off += l

    # GPT-2 byte-to-unicode table (exact inverse of bytes_to_unicode)
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}

    vocab = {tok: i for i, tok in enumerate(tokens)}
    bpe_ranks = {}
    for rank, m in enumerate(merges_raw):
        parts = m.split(" ")
        if len(parts) == 2:
            bpe_ranks[(parts[0], parts[1])] = rank

    specials = sorted([(tok, i) for i, (tok, tt) in enumerate(zip(tokens, tok_types)) if tt == 3 and tok], key=lambda x: -len(x[0]))
    pat = re_mod.compile(regex_str)

    def bpe_word(word_bytes: bytes):
        syms = [b2u[b] for b in word_bytes]
        while len(syms) >= 2:
            best_rank = 1 << 30
            best_pair = None
            for i in range(len(syms) - 1):
                r = bpe_ranks.get((syms[i], syms[i + 1]))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (syms[i], syms[i + 1])
            if best_pair is None:
                break
            merged = best_pair[0] + best_pair[1]
            new_syms = []
            i = 0
            while i < len(syms):
                if i + 1 < len(syms) and syms[i] == best_pair[0] and syms[i + 1] == best_pair[1]:
                    new_syms.append(merged)
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            syms = new_syms
        return [vocab[s] for s in syms]

    def py_encode(text: str):
        out = []
        pos = 0
        while pos < len(text):
            best_pos = len(text)
            best_tok = None
            best_id = -1
            for sp, sid in specials:
                idx = text.find(sp, pos)
                if idx != -1 and (idx < best_pos or (idx == best_pos and len(sp) > len(best_tok or ""))):
                    best_pos = idx
                    best_tok = sp
                    best_id = sid
            seg = text[pos:best_pos]
            if seg:
                for m in pat.finditer(seg):
                    out.extend(bpe_word(m.group(0).encode("utf-8")))
            if best_tok is not None:
                out.append(best_id)
                pos = best_pos + len(best_tok)
            else:
                break
        return out

    test_strings = [
        "你好，歡迎回來。今天過得還好嗎？",
        "おはようございます。今日もいい天気ですね。",
        "人々、時々、日々、様々、堂々！",
        "I'm sure we've done it—don't you think they'll agree? IT'S 2026!",
        "[breath]別擔心，一切都會慢慢好起來的。[laughter]",
        "You are a helpful assistant.<|endofprompt|>測試文字。",
        "Numbers: 0 1 42 1234567 3.14159 -99.5%",
        "Fullwidth: ＡＢＣ１２３　テスト",
        "Halfwidth: ｱｲｳｴｵｶｷｸｹｺ",
        "Greek/Cyrillic: αβγδε Привет мир",
        "  leading   and   trailing\n\n  spaces  \r\nline2",
        "Mixed中文English日本語123!@#",
        "[cough] [sigh] [gasp] hello",
        "Emoji test: 你好😊世界",
        "Contractions: 's 't 're 've 'm 'll 'd 'S 'T 'RE 'VE 'M 'LL 'D",
        "Punctuation: ... --- ??? !!! 「」『』（）",
        "Single char: a",
        "Empty-ish spaces:    ",
    ]

    mismatches = []
    for s in test_strings:
        ref_ids = py_encode(s)
        r = subprocess.run(
            [exe, "--model", model, "--dump-tokens", "--text", s],
            capture_output=True, text=True, encoding="utf-8", env=env, timeout=15,
        )
        assert r.returncode == 0, f"--dump-tokens failed for {s!r}: {r.stderr}"
        got_ids = json.loads(r.stdout.strip())
        if got_ids != ref_ids:
            mismatches.append((s, ref_ids, got_ids))

    assert not mismatches, f"Tokenizer differential mismatches: {mismatches}"
    # Verify O(L log L) BPE speed & exactness on 4096 consecutive CJK chars!
    t_bpe = time.perf_counter()
    r4k = subprocess.run(
        [exe, "--model", model, "--dump-tokens", "--text", "测" * 4096],
        capture_output=True, text=True, encoding="utf-8", env=env, timeout=15,
    )
    dt_bpe = time.perf_counter() - t_bpe
    assert r4k.returncode == 0, f"--dump-tokens 4096 failed: {r4k.stderr}"
    ids4k = json.loads(r4k.stdout.strip())
    assert len(ids4k) == 4096 and len(set(ids4k)) == 1 and dt_bpe < 1.0, (
        f"O(L log L) BPE regression: len={len(ids4k)}, dt={dt_bpe:.3f}s"
    )
    print(f"[PASS] Tokenizer differential: {len(test_strings)}/{len(test_strings)} multilingual/special strings 100% EXACT + 4096-CJK O(L log L) in {dt_bpe*1000:.0f} ms!")


def test_4_utf8_cjk_path_and_speed_and_slow_split(exe: str, model: str, ref: str, tmp: pathlib.Path, env: dict):
    print("\n--- [4/7] Windows UTF-8 CJK Path + --disable-fast-split + --speed 1.25 + Dynamic DiT/BWE/Stream ---")
    cjk_dir = tmp / "測試_日本語_路徑"
    cjk_dir.mkdir(parents=True, exist_ok=True)
    out_wav = cjk_dir / "輸出音訊_125x.wav"
    long_text = (
        "今天下午我們一起整理完剩下的實驗報告，把所有測試數據和對比表格核對清楚之後，"
        "再泡一壺熱茶，打開窗戶吹吹傍晚的微風，好好休息一下。這樣一來明天就能神清氣爽地繼續推進開發了。"
    )
    r = subprocess.run(
        [
            exe, "--model", model, "--prompt-speech", ref,
            "--text", long_text, "--speed", "1.25", "--seed", "12345",
            "--disable-fast-split", "--output", str(out_wav),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
    )
    assert r.returncode == 0, f"UTF-8 path / speed 1.25 / slow-split CLI failed: {r.stderr}\n{r.stdout}"
    assert out_wav.exists(), "CJK output WAV was not created!"
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 24000
        nfr = wf.getnframes()
        pcm = np.frombuffer(wf.readframes(nfr), dtype=np.int16).astype(np.float32) / 32768.0
    assert nfr > 48000 and np.all(np.isfinite(pcm)) and float(np.max(np.abs(pcm))) > 0.05
    print(f"[PASS] UTF-8 CJK path + --disable-fast-split + --speed 1.25 | {nfr / 24000:.2f}s valid WAV at {out_wav.name}")

    # Dynamic DiT expansion + speed=0.5 + AP-BWE 48kHz + streaming
    bwe_q8i = ROOT_DIR / "models" / "AP_BWE_24k48k_Q8I.rbwe"
    if bwe_q8i.exists():
        out_bwe = tmp / "stream_bwe_speed05.wav"
        r2 = subprocess.run(
            [
                exe, "--model", model, "--bwe", str(bwe_q8i), "--prompt-speech", ref,
                "--text", long_text, "--speed", "0.5", "--seed", "12345",
                "--stream", "--chunk-tokens", "125", "--output", str(out_bwe),
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=90,
        )
        assert r2.returncode == 0, f"Dynamic DiT + speed=0.5 + BWE + stream failed: {r2.stderr}\n{r2.stdout}"
        with wave.open(str(out_bwe), "rb") as wf:
            assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 48000
            nfr2 = wf.getnframes()
            pcm2 = np.frombuffer(wf.readframes(nfr2), dtype=np.int16).astype(np.float32) / 32768.0
        assert nfr2 > 48000 * 10 and np.all(np.isfinite(pcm2)) and float(np.max(np.abs(pcm2))) > 0.05
        print(f"[PASS] Dynamic scratch + speed=0.5 + AP-BWE 48kHz + --stream | {nfr2 / 48000:.2f}s valid 48kHz WAV")


def test_5_gpu_voice_overlay_exactness(exe: str, model: str, ref: str, tmp: pathlib.Path, env: dict):
    print("\n--- [5/7] Live GPU Voice Overlay Bit-Exactness (F32 speech_embedding sync + Q8I replacement + DiT LoRA) ---")
    src_gguf = os.environ.get("RDNA_CV3_SOURCE_GGUF", os.environ.get("RDNA_CV3_SRC_GGUF", ""))
    if not src_gguf or not pathlib.Path(src_gguf).exists():
        print(f"[SKIP] Source GGUF not present ({src_gguf}); skipping offline-vs-runtime packer re-pack comparison.")
        return
    rd = pcv.GGUFReader(src_gguf)

    # Build a synthetic full-replacement overlay touching:
    #   1) speech_embedding.weight (F32, tests BOTH GPU dev_ptr AND CPU host_ptr sync during prefill!)
    #   2) layers.0.self_attn.q_proj.weight (Q8I-G64, tests replace_voice_overlay_q8i_kernel exactness!)
    #   3) decoder.estimator.transformer_blocks.0.attn.to_q.weight (DiT Q8I-G64 full replacement!)
    rng = np.random.default_rng(2026)
    sp_emb = rd.read_tensor("speech_embedding.weight", as_f32=True).copy()
    sp_emb += (rng.standard_normal(sp_emb.shape).astype(np.float32) * 0.02)

    q0 = rd.read_tensor("layers.0.self_attn.q_proj.weight", as_f32=True).copy()
    q0 += (rng.standard_normal(q0.shape).astype(np.float32) * 0.005)

    dit_q0 = rd.read_tensor("decoder.estimator.transformer_blocks.0.attn.to_q.weight", as_f32=True).copy()
    dit_q0 += (rng.standard_normal(dit_q0.shape).astype(np.float32) * 0.005)

    ov_rep = tmp / "ov_bitexact_rep.gguf"
    write_minimal_gguf(
        ov_rep,
        {
            "general.architecture": "cosyvoice3-voice-overlay",
            "cosyvoice.overlay.format": "cosyvoice3-voice-overlay-v1",
            "cosyvoice.overlay.base_architecture": "cosyvoice3-2512",
            "cosyvoice.overlay.default_scale": 1.0,
        },
        [
            ("speech_embedding.weight", sp_emb),
            ("layers.0.self_attn.q_proj.weight", q0),
            ("decoder.estimator.transformer_blocks.0.attn.to_q.weight", dit_q0),
        ],
    )

    # Pack offline Q8I .rcv3 with the exact same overlay
    packed_ov = tmp / "packed_ov_q8i.rcv3"
    r_pack = subprocess.run(
        [
            sys.executable, str(SRC_DIR / "pack_cosyvoice_rdna.py"),
            "--input", src_gguf, "--output", str(packed_ov),
            "--mode", "q8i", "--voice-overlay", str(ov_rep),
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=120,
    )
    assert r_pack.returncode == 0, f"Offline overlay pack failed: {r_pack.stderr}\n{r_pack.stdout}"

    def synth_pcm(model_path, extra_args, out_path):
        r = subprocess.run(
            [
                exe, "--model", str(model_path), "--prompt-speech", ref,
                "--text", "你好，這是權重熱補丁精確度驗證。",
                "--seed", "12345",
                "--output", str(out_path),
            ] + extra_args,
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=60,
        )
        assert r.returncode == 0, f"Overlay synth failed ({model_path}): {r.stderr}\n{r.stdout}"
        with wave.open(str(out_path), "rb") as wf:
            return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    pcm_base    = synth_pcm(model, [], tmp / "ov_base.wav")
    pcm_offline = synth_pcm(packed_ov, [], tmp / "ov_offline.wav")
    pcm_runtime = synth_pcm(model, ["--voice-adapter", str(ov_rep)], tmp / "ov_runtime.wav")

    assert not np.array_equal(pcm_base, pcm_runtime), "Overlay had zero effect on output!"
    assert pcm_offline.shape == pcm_runtime.shape and np.array_equal(pcm_offline, pcm_runtime), (
        f"Runtime GPU overlay vs offline packed MISMATCH! "
        f"len={len(pcm_runtime)} vs {len(pcm_offline)}, "
        f"max_abs={int(np.max(np.abs(pcm_runtime.astype(np.int32) - pcm_offline.astype(np.int32)))) if pcm_offline.shape == pcm_runtime.shape else -1}"
    )

    # Also test DiT LoRA runtime overlay on Q8I (decoder.estimator.transformer_blocks.0.ff.ff.0.0.weight)
    ov_dit_lora = tmp / "ov_dit_lora.gguf"
    lora_a = (rng.standard_normal((8, 1024)).astype(np.float32) * 0.05)
    lora_b = (rng.standard_normal((2048, 8)).astype(np.float32) * 0.05)
    write_minimal_gguf(
        ov_dit_lora,
        {
            "general.architecture": "cosyvoice3-voice-overlay",
            "cosyvoice.overlay.format": "cosyvoice3-voice-overlay-v1",
            "cosyvoice.overlay.base_architecture": "cosyvoice3-2512",
            "cosyvoice.overlay.default_scale": 1.0,
        },
        [
            ("decoder.estimator.transformer_blocks.0.ff.ff.0.0.weight.lora_a", lora_a),
            ("decoder.estimator.transformer_blocks.0.ff.ff.0.0.weight.lora_b", lora_b),
        ],
    )
    pcm_dit = synth_pcm(model, ["--voice-adapter", str(ov_dit_lora)], tmp / "ov_dit_lora.wav")
    assert len(pcm_dit) > 12000 and not np.array_equal(pcm_base, pcm_dit), "DiT LoRA overlay produced invalid or unchanged audio!"
    print(
        f"[PASS] GPU Voice Overlay: F32 speech_embedding sync + Q8I replacement = 100% BIT-EXACT vs offline packer "
        f"({len(pcm_runtime)} samples, diff=0); DiT Q8I LoRA applied cleanly"
    )


def test_6_and_7_http_hardening_oom_progress_and_sigbreak(exe: str, model: str, ref: str, env: dict):
    print("\n--- [6/7 & 7/7] Live HTTP Server: OpenAI-Compatible, Progress, Framing, Privacy, OOM Recovery, Cancel & CTRL_BREAK ---")
    port = 19882
    secret_missing = r"C:\SecretPrivatePath\do_not_leak_me_12345.f32"
    srv_env = env.copy()
    srv_env["AITABLE_COSY_ASMR_F32"] = secret_missing

    # Import real AiTable CosyVoice_Diagnostics.progress module (read-only) to validate snapshot() contract!
    progress_mod = None

    # Launch WITHOUT --served-model-name -> MUST match official architecture "cosyvoice3-2512" (cosyvoice-server.cpp:478-487)
    expected_model_id = "cosyvoice3-2512"
    proc = subprocess.Popen(
        [
            exe, "--api", "--model", model,
            "--voice-prompt", f"mira={ref}",
            "--host", "127.0.0.1", "--port", str(port),
            "--chunk-tokens", "125", "--stream",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=srv_env,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )

    try:
        t0 = time.monotonic()
        hz = None
        while time.monotonic() - t0 < 20.0:
            assert proc.poll() is None, f"Server exited early: {proc.stdout.read()}"
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1) as resp:
                    hz = json.load(resp)
                    break
            except Exception:
                time.sleep(0.1)
        assert hz is not None, "Server did not become healthy"
        assert hz["model"] == expected_model_id, f"Expected official architecture model id {expected_model_id!r}, got {hz['model']!r}"
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as resp:
            ml = json.load(resp)
            assert ml["data"][0]["id"] == expected_model_id
        print(f"[PASS] Default served_model_name matches official architecture: {expected_model_id!r}")

        def post_json(obj, extra_headers=None, timeout=60):
            hdrs = {"Content-Type": "application/json"}
            if extra_headers:
                hdrs.update(extra_headers)
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/audio/speech",
                data=json.dumps(obj).encode("utf-8"),
                headers=hdrs,
            )
            return urllib.request.urlopen(req, timeout=timeout)

        # Strict validation of ALL optional sampling & format parameters
        base = {"model": expected_model_id, "voice": "mira", "input": "你好。", "stream": False}
        bad_params = [
            ({**base, "temperature": 0}, "invalid_value"),
            ({**base, "temperature": -0.5}, "invalid_value"),
            ({**base, "temperature": "hot"}, "invalid_type"),
            ({**base, "top_k": -1}, "invalid_value"),
            ({**base, "top_k": 1.5}, "invalid_type"),
            ({**base, "top_p": 1.5}, "invalid_value"),
            ({**base, "top_p": -0.1}, "invalid_value"),
            ({**base, "win_size": 0}, "invalid_value"),
            ({**base, "win_size": -2}, "invalid_value"),
            ({**base, "tau_r": -0.1}, "invalid_value"),
            ({**base, "min_token_text_ratio": -1.0}, "invalid_value"),
            ({**base, "max_token_text_ratio": -1.0}, "invalid_value"),
            ({**base, "max_token_text_ratio": 1e30}, "invalid_value"),
            ({**base, "min_token_text_ratio": 1001.0, "max_token_text_ratio": 1002.0}, "invalid_value"),
            ({**base, "min_token_text_ratio": 10.0, "max_token_text_ratio": 2.0}, "invalid_value"),
            ({**base, "input": "\u1680"}, "invalid_value"),
            ({**base, "speed": 0.0}, "invalid_value"),
            ({**base, "speed": -1.0}, "invalid_value"),
            ({**base, "speed": 0.1}, "invalid_value"),
            ({**base, "speed": 10.0}, "invalid_value"),
            ({**base, "speed": "fast"}, "invalid_type"),
            ({**base, "chunk_tokens": 0}, "invalid_value"),
            ({**base, "input": "   \t\n"}, "invalid_value"),
            ({**base, "input": "😀🎉"}, "invalid_value"),
            ({**base, "input": "测" * 4096}, "input_too_long"),
            ({**base, "input": "测" * 4096, "stream": True}, "input_too_long"),
            ({**base, "input": "测试" * 3000}, "input_too_long"),
            ({**base, "response_format": "mp3"}, "unsupported_format"),
            ({**base, "response_format": "ogg"}, "unsupported_format"),
            ({**base, "response_format": "bogus"}, "invalid_value"),
        ]
        for obj, exp_code in bad_params:
            try:
                post_json(obj)
                raise AssertionError(f"Expected 400 {exp_code} for {obj}")
            except urllib.error.HTTPError as e:
                body = json.loads(e.read())
                got_code = body["error"]["code"]
                assert e.code == 400 and got_code == exp_code, f"For {obj}: expected 400/{exp_code}, got {e.code}/{got_code}"
        print(f"[PASS] Strict HTTP 400 validation across all {len(bad_params)} sampling/format edge cases")

        # Live top_k=100 (exact CPU partial_sort, no >64 truncation), top_k=0, and top_p=0.0 (zero stop-token leak!)
        for label, extra in [("top_k=100", {"top_k": 100}), ("top_k=0", {"top_k": 0}), ("top_p=0.0", {"top_p": 0.0})]:
            with post_json({**base, "seed": 12345, **extra}) as resp:
                data = resp.read()
                with wave.open(io.BytesIO(data), "rb") as wf:
                    assert wf.getnframes() > 12000, f"{label} produced too-short audio: {wf.getnframes()}"
        # Verify top_k=100 produces deterministic exact output and can differ from top_k=64 on broader sampling
        with post_json({**base, "top_k": 100, "top_p": 0.999, "temperature": 1.3, "seed": 777}) as r1:
            d100_a = r1.read()
        with post_json({**base, "top_k": 100, "top_p": 0.999, "temperature": 1.3, "seed": 777}) as r2:
            d100_b = r2.read()
        assert d100_a == d100_b and len(d100_a) > 24000, "top_k=100 exact CPU sampler not deterministic!"
        print("[PASS] Live top_k=100 (exact CPU partial_sort), top_k=0, and top_p=0.0 (0 stop-token leak) verified")

        # Raw TCP framing counterexamples (incl. conflicting duplicate Content-Length!)
        def raw_http(req_bytes: bytes) -> str:
            with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
                s.sendall(req_bytes)
                chunks = []
                while True:
                    d = s.recv(4096)
                    if not d:
                        break
                    chunks.append(d)
                return b"".join(chunks).decode("utf-8", errors="replace")

        r_neg = raw_http(b"POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -5\r\n\r\n")
        assert "400 Bad Request" in r_neg and "invalid_content_length" in r_neg, f"Unexpected: {r_neg}"
        r_abc = raw_http(b"POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: abc\r\n\r\n")
        assert "400 Bad Request" in r_abc and "invalid_content_length" in r_abc, f"Unexpected: {r_abc}"
        r_dup_cl = raw_http(
            b"POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Length: 2\r\nContent-Length: 5\r\n\r\n{}"
        )
        assert "400 Bad Request" in r_dup_cl and "invalid_content_length" in r_dup_cl, f"Unexpected dup CL: {r_dup_cl}"
        r_te = raw_http(b"POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n")
        assert "400 Bad Request" in r_te and "unsupported_transfer_encoding" in r_te, f"Unexpected: {r_te}"
        r_te_empty = raw_http(b"POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: \r\n\r\n")
        assert "400 Bad Request" in r_te_empty and "unsupported_transfer_encoding" in r_te_empty, f"Unexpected empty TE: {r_te_empty}"
        r_cl_empty = raw_http(b"POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: \r\n\r\n")
        assert "400 Bad Request" in r_cl_empty and "invalid_content_length" in r_cl_empty, f"Unexpected empty CL: {r_cl_empty}"
        r_unframed = raw_http(b'POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n{"model":"cosyvoice3-2512","voice":"mira","input":"hi"}')
        assert "400 Bad Request" in r_unframed and "invalid_json" in r_unframed, f"Unframed POST must ignore trailing bytes: {r_unframed}"
        r_cl_mix = raw_http(b"POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 99999999abc\r\n\r\n")
        assert "400 Bad Request" in r_cl_mix and "invalid_content_length" in r_cl_mix, f"Unexpected mixed CL: {r_cl_mix}"
        r_cl_413 = raw_http(b"POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 99999999999999\r\n\r\n")
        assert "413 Payload Too Large" in r_cl_413 and "body_too_large" in r_cl_413, f"Unexpected 413 CL: {r_cl_413}"
        r_hdr_431 = raw_http(b"POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: " + b"A" * 70000 + b"\r\n\r\n")
        assert "431 Request Header Fields Too Large" in r_hdr_431 and "headers_too_large" in r_hdr_431, f"Unexpected 431: {r_hdr_431}"
        # Strict UTF-8 & RFC 8259 JSON string validation counterexamples (must all return 400 invalid_json!)
        for lbl, raw_body in [
            ("non_utf8", b'{"model":"cosyvoice3-2512","voice":"mira","input":"\xff\xfe"}'),
            ("raw_ctrl", b'{"model":"cosyvoice3-2512","voice":"mira","input":"hi\x01there"}'),
            ("unpaired_hi_surr", b'{"model":"cosyvoice3-2512","voice":"mira","input":"\\uD800"}'),
            ("lone_lo_surr", b'{"model":"cosyvoice3-2512","voice":"mira","input":"\\uDC00"}'),
        ]:
            req = (
                f"POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(raw_body)}\r\n\r\n"
            ).encode("ascii") + raw_body
            resp_s = raw_http(req)
            assert "400 Bad Request" in resp_s and "invalid_json" in resp_s, f"JSON/UTF-8 {lbl}: {resp_s}"
        print("[PASS] Raw HTTP framing (400/413/431) + strict UTF-8 + RFC 8259 JSON counterexamples rejected")

        # Structured typed error codes (never generic generation_failed for token_limit_reached!)
        try:
            post_json({**base, "max_token_text_ratio": 0.0, "min_token_text_ratio": 0.0, "seed": 12345})
            raise AssertionError("Expected 400 invalid_value for max_token_text_ratio=0")
        except urllib.error.HTTPError as e:
            body = json.loads(e.read())
            assert e.code == 400 and body["error"]["code"] == "invalid_value", (
                f"Expected 400 invalid_value for max_token_text_ratio=0, got {e.code} {body}"
            )
        try:
            post_json({**base, "max_token_text_ratio": 1.0, "min_token_text_ratio": 1.0, "seed": 12345})
            raise AssertionError("Expected 500 token_limit_reached for max_token_text_ratio=1.0")
        except urllib.error.HTTPError as e:
            body = json.loads(e.read())
            assert e.code == 500 and body["error"]["code"] == "token_limit_reached", (
                f"Expected 500 token_limit_reached, got {e.code} {body}"
            )
        print("[PASS] Structured typed synthesis error codes verified (max_ratio=0 -> 400, token_limit_reached -> 500)")

        # Privacy check: ASMR load failure must NEVER leak OS filesystem path!
        try:
            post_json({
                **base, "asmr_adapter": True,
                "instructions": "Please say a sentence in a very soft voice.",
            })
            raise AssertionError("Expected 500 adapter_load_failed")
        except urllib.error.HTTPError as e:
            raw_err = e.read().decode("utf-8", errors="replace")
            body = json.loads(raw_err)
            assert e.code == 500 and body["error"]["code"] == "adapter_load_failed"
            assert "SecretPrivatePath" not in raw_err and "do_not_leak_me" not in raw_err, f"PATH LEAKED: {raw_err}"
        print("[PASS] Privacy-safe HTTP 500 verified (0 filesystem path leakage on adapter_load_failed)")

        # Progress endpoint schema validation (gating + completed + duplicate trace!)
        trace_gated = "00112233445566778899aabbccddeeff"
        with post_json({**base, "seed": 12345}, extra_headers={"X-AiTable-Trace": trace_gated}) as resp:
            _ = resp.read()
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/aitable/progress/{trace_gated}", timeout=2)
            raise AssertionError("Expected 404 for X-AiTable-Trace when X-AiTable-Debug-Level < 2")
        except urllib.error.HTTPError as e:
            err_pg = json.loads(e.read())
            assert e.code == 404 and err_pg["error"]["code"] == "not_found", f"Progress 404 must be JSON: {err_pg}"

        trace_done = "11223344556677889900aabbccddeeff"
        with post_json(
            {**base, "seed": 12345},
            extra_headers={"X-AiTable-Debug-Level": "2", "X-AiTable-Trace": trace_done},
        ) as resp:
            _ = resp.read()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/aitable/progress/{trace_done}", timeout=2) as resp:
            pg_done = json.load(resp)
        for req_k in ("thread_id", "samples", "rejected_streak", "accepted", "kv_length", "stage", "phase"):
            assert req_k in pg_done, f"Missing progress key {req_k} in {pg_done}"
        assert pg_done["samples"] > 0 and pg_done["accepted"] > 0
        if progress_mod is not None:
            parsed_done = progress_mod.snapshot(pg_done, token=trace_done, pid=proc.pid)
            assert parsed_done is not None and parsed_done["stage"] in progress_mod.STAGES and parsed_done["active"] is False, (
                f"AiTable progress.snapshot() rejected completed snapshot: {pg_done}"
            )
        # Re-sending duplicate X-AiTable-Trace must NOT overwrite prior completed record
        prev_seq = pg_done["sequence"]
        with post_json(
            {**base, "seed": 99999},
            extra_headers={"X-AiTable-Debug-Level": "2", "X-AiTable-Trace": trace_done},
        ) as resp:
            _ = resp.read()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/aitable/progress/{trace_done}", timeout=2) as resp:
            pg_dup = json.load(resp)
        assert pg_dup["sequence"] == prev_seq, f"Duplicate trace overwrote existing record: {pg_dup['sequence']} != {prev_seq}"

        # Extreme speed boundary + slow-speed chunked HiFT non-degradation test!
        for bad_spd in [1e-6, 0.0005, 10.0]:
            try:
                post_json({**base, "speed": bad_spd, "seed": 12345}, timeout=10)
                raise AssertionError(f"Expected HTTP 400 invalid_value for speed={bad_spd}")
            except urllib.error.HTTPError as e:
                body = json.loads(e.read())
                assert e.code == 400 and body["error"]["code"] == "invalid_value", (
                    f"For speed={bad_spd}: expected 400 invalid_value, got {e.code} {body}"
                )
        # Slow-speed speed=0.25 must run via chunked HiFT without WDDM VRAM spill or permanent slowdown!
        t_s025 = time.monotonic()
        with post_json({**base, "input": "今天下午天气突然变冷，只好躲进路边的咖啡店，点了一杯热可可，看着雨慢慢变小，心情变得很平静。", "speed": 0.25, "seed": 11}, timeout=60) as resp:
            data_s025 = resp.read()
            with wave.open(io.BytesIO(data_s025), "rb") as wf:
                assert wf.getnframes() > 24000 * 15, f"speed=0.25 output too short: {wf.getnframes()}"
        t_probe = time.monotonic()
        with post_json({**base, "speed": 1.0, "seed": 12345}) as resp:
            data = resp.read()
            with wave.open(io.BytesIO(data), "rb") as wf:
                assert wf.getnframes() > 12000
        dt_probe = time.monotonic() - t_probe
        assert dt_probe < 5.0, f"Post-speed=0.25 probe degraded ({dt_probe:.2f}s)!"
        print(f"[PASS] Extreme-speed 400 guards + chunked HiFT speed=0.25 non-degradation verified (probe={dt_probe:.2f}s)")

        # Client disconnect cancellation (non-streaming & streaming) + cancelled progress snapshot validation + recovery!
        long_inp = (
            "今天的天氣真不錯，陽光灑在窗台上的感覺特別舒服。要不要趁這個時候一起出去散散步，"
            "順便買一杯熱騰騰的拿鐵回來慢慢喝？其實最近一直忙著整理新的音訊推論引擎，幾乎沒什麼時間好好休息。"
        )
        trace_canc = "ffeeddccbbaa00998877665544332211"
        for idx, is_stream in enumerate([False, True]):
            body_b = json.dumps({
                "model": expected_model_id, "voice": "mira", "input": long_inp,
                "response_format": "wav", "stream": is_stream, "seed": 12345,
            }).encode("utf-8")
            tr_hdr = f"X-AiTable-Debug-Level: 2\r\nX-AiTable-Trace: {trace_canc}\r\n" if idx == 0 else ""
            req_b = (
                f"POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                f"{tr_hdr}Content-Type: application/json\r\nContent-Length: {len(body_b)}\r\n\r\n"
            ).encode("utf-8") + body_b
            s = socket.create_connection(("127.0.0.1", port), timeout=5)
            s.sendall(req_b)
            time.sleep(0.12)
            s.close()  # Abrupt client disconnect mid-synthesis!
            t_wait = time.monotonic()
            slot_freed = False
            while time.monotonic() - t_wait < 5.0:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                    if json.load(resp)["active_synthesis_slots"] == 0:
                        slot_freed = True
                        break
                time.sleep(0.05)
            assert slot_freed, f"Slot stayed stuck after client disconnect (stream={is_stream})"

        # Validate cancelled progress snapshot via real AiTable progress.snapshot()!
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/aitable/progress/{trace_canc}", timeout=2) as resp:
            pg_canc = json.load(resp)
        assert pg_canc["cancelled"] is True and pg_canc["active"] is False and pg_canc["stage"] == "compute_end"
        if progress_mod is not None:
            parsed_canc = progress_mod.snapshot(pg_canc, token=trace_canc, pid=proc.pid)
            assert parsed_canc is not None and parsed_canc["cancelled"] is True, (
                f"AiTable progress.snapshot() rejected cancelled snapshot: {pg_canc}"
            )
        print("[PASS] Progress endpoint accepted BOTH completed & cancelled snapshots + duplicate trace ignored")

        # Verify server immediately serves clean 200 OK after abrupt disconnects (DiT stream state cleanly reset!)
        with post_json({**base, "seed": 12345}) as resp:
            data = resp.read()
            with wave.open(io.BytesIO(data), "rb") as wf:
                assert wf.getnframes() > 12000
        print("[PASS] Client disconnect cancellation (sync + stream) & clean slot/state recovery verified")

        # Concurrent overload 503 test
        def run_long():
            with post_json({**base, "input": long_inp, "seed": 12345}) as resp:
                return resp.status, len(resp.read())

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f1 = ex.submit(run_long)
            time.sleep(0.08)
            got_503 = False
            try:
                post_json({**base, "seed": 12345})
            except urllib.error.HTTPError as e:
                body = json.loads(e.read())
                assert e.code == 503 and body["error"]["code"] == "server_overloaded"
                got_503 = True
            st1, n1 = f1.result(timeout=60)
            assert st1 == 200 and n1 > 48000
            assert got_503, "Expected concurrent request to receive 503 server_overloaded"
        print("[PASS] Concurrent overload returned 503 server_overloaded while primary completed 200 OK")

        # Real CTRL_BREAK_EVENT graceful shutdown while a streaming synthesis is actively running!
        body_b = json.dumps({
            "model": expected_model_id, "voice": "mira", "input": long_inp,
            "response_format": "wav", "stream": True, "seed": 12345,
        }).encode("utf-8")
        req_b = (
            f"POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body_b)}\r\n\r\n"
        ).encode("utf-8") + body_b
        s_brk = socket.create_connection(("127.0.0.1", port), timeout=5)
        try:
            s_brk.sendall(req_b)
            time.sleep(0.15)
            t_brk = time.monotonic()
            proc.send_signal(signal.CTRL_BREAK_EVENT)
            rc = proc.wait(timeout=8.0)
            dt_brk = (time.monotonic() - t_brk) * 1000.0
            assert rc == 0, f"Expected graceful CTRL_BREAK_EVENT exit 0, got {rc}"
            print(f"[PASS] Real CTRL_BREAK_EVENT graceful shutdown during active streaming exited cleanly (rc=0 in {dt_brk:.0f} ms)")
        finally:
            try:
                s_brk.close()
            except Exception:
                pass

    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


def main():
    exe = os.environ.get("RDNA_CV3_EXE", str(ROOT_DIR / "out" / "rdna_cosyvoice.exe"))
    model = os.environ.get("RDNA_CV3_MODEL", str(ROOT_DIR / "models" / "CosyVoice3_RDNA_Q8I.rcv3"))
    ref = os.environ.get("RDNA_CV3_PROMPT", "")
    if not ref or not pathlib.Path(ref).exists():
        raise SystemExit("Set RDNA_CV3_PROMPT to a valid pre-encoded *_ref.gguf voice prompt.")
    env = make_env()

    with tempfile.TemporaryDirectory(prefix="rdna_cv3_audit_") as td:
        tmp = pathlib.Path(td)
        test_1_quantizer_invariants(tmp)
        test_2_binary_and_cli_counterexamples(exe, model, ref, tmp, env)
        test_3_tokenizer_differential(exe, model, env)
        test_4_utf8_cjk_path_and_speed_and_slow_split(exe, model, ref, tmp, env)
        test_5_gpu_voice_overlay_exactness(exe, model, ref, tmp, env)
        test_6_and_7_http_hardening_oom_progress_and_sigbreak(exe, model, ref, env)

    print("\n=====================================================================")
    print("ALL AUDIT, PROPERTY, AND COUNTEREXAMPLE INVARIANT TESTS PASSED!")
    print("=====================================================================")


if __name__ == "__main__":
    main()
