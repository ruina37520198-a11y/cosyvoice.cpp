#!/usr/bin/env python3
"""
Dual-Precision RDNA-CV3 (.rcv3) Packer & Quantizer for CosyVoice3-2512.

Produces two verified precision models from CosyVoice3-2512_F16_HiFT-F32.gguf:
  1. mode=f16 (Audio-Lossless F16+F32):
       - LLM 24L & Flow DiT 22L fused 2D weights in native FP16 (F32 accumulation at runtime)
       - Pre-folded DiT AdaLN table [10, 134, 1024] in native FP32 (~5.5 MB vs 283 MB!)
       - HiFT vocoder (246 tensors, precomputed Snake alpha & 1/alpha), F0 predictor,
         llm_decoder, speech_embedding, pre_lookahead, input_embedding, spk_embed_affine,
         and all 1D norms/biases strictly in FP32
       - embed_tokens (151936 x 896 F16, 272 MB) stored for CPU mmap only (0 MB VRAM)
  2. mode=q8i (RDNA-Q8I-G64 + F32):
       - LLM 24L & Flow DiT 22L fused 2D linear weights quantized to Wave32-SoA Q8I-G64:
         symmetric int8 [-127..+127] (zero clipping), group size 64 along K, native IEEE FP32 scale d
         per 64-weight group (17 u32 words x 32 lanes per [32, 64] tile = 8.50 bpw).
         100% exact alignment for all LLM (K=896,4864) and DiT (K=1024,2048) matrices!
       - HiFT, F0, llm_decoder, speech_embedding, pre_lookahead, input_embedding, spk_embed_affine,
         conv_pos_embed, input_embed.proj, proj_out, adaln_table, and all 1D norms/biases strictly F32/F16!

Also supports optional voice overlay LoRA merge (--voice-overlay <file.gguf> --overlay-scale <f>).
Read-only on source GGUF files; writes strictly to the requested --output path.
"""

import argparse
import json
import math
import os
import struct
import sys
import time
import numpy as np

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q8I_G64 = 2

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

ALIGN = 64


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) & ~(a - 1)


class GGUFReader:
    def __init__(self, path: str):
        self.path = path
        self.kv = {}
        self.tensors = {}
        self.data_offset = 0
        self._parse()

    def _parse(self):
        with open(self.path, "rb") as f:
            magic, ver, n_t, n_kv = struct.unpack("<4sIQQ", f.read(24))
            if magic != b"GGUF":
                raise ValueError(f"Invalid GGUF magic in {self.path}")
            if ver not in (2, 3):
                raise ValueError(f"Unsupported GGUF version {ver} in {self.path}")

            def rstr():
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", "surrogateescape")

            def rval(vt):
                if vt == 0: return struct.unpack("<B", f.read(1))[0]
                if vt == 1: return struct.unpack("<b", f.read(1))[0]
                if vt == 2: return struct.unpack("<H", f.read(2))[0]
                if vt == 3: return struct.unpack("<h", f.read(2))[0]
                if vt == 4: return struct.unpack("<I", f.read(4))[0]
                if vt == 5: return struct.unpack("<i", f.read(4))[0]
                if vt == 6: return struct.unpack("<f", f.read(4))[0]
                if vt == 7: return struct.unpack("<?", f.read(1))[0]
                if vt == 8: return rstr()
                if vt == 9:
                    et, n = struct.unpack("<IQ", f.read(12))
                    if et == 8:
                        return [rstr() for _ in range(n)]
                    fmt_map = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
                    sz_map  = {0: 1,   1: 1,   2: 2,   3: 2,   4: 4,   5: 4,   6: 4,   7: 1,   10: 8,   11: 8,   12: 8}
                    raw = f.read(sz_map[et] * n)
                    return list(struct.unpack(f"<{n}{fmt_map[et]}", raw))
                if vt == 10: return struct.unpack("<Q", f.read(8))[0]
                if vt == 11: return struct.unpack("<q", f.read(8))[0]
                if vt == 12: return struct.unpack("<d", f.read(8))[0]
                raise ValueError(f"Unsupported GGUF value type {vt}")

            self.kv_types = {}
            for _ in range(n_kv):
                k = rstr()
                vt = struct.unpack("<I", f.read(4))[0]
                self.kv_types[k] = vt
                self.kv[k] = rval(vt)

            alignment = int(self.kv.get("general.alignment", 32))
            for _ in range(n_t):
                name = rstr()
                nd = struct.unpack("<I", f.read(4))[0]
                ne = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                tt, off = struct.unpack("<IQ", f.read(12))
                if name in self.tensors:
                    raise ValueError(f"Duplicate tensor in GGUF {self.path}: {name}")
                self.tensors[name] = (ne, tt, off)

            pos = f.tell()
            self.data_offset = align_up(pos, alignment)

    def read_tensor(self, name: str, as_f32: bool = False) -> np.ndarray:
        ne, tt, off = self.tensors[name]
        # GGUF ne[0] is fastest -> numpy row-major shape is reversed ne[::-1]
        shape = tuple(int(x) for x in reversed(ne))
        count = int(np.prod(shape))
        if tt not in (GGML_TYPE_F32, GGML_TYPE_F16):
            raise ValueError(f"Unsupported tensor type {tt} for {name}")
        dt = np.float32 if tt == GGML_TYPE_F32 else np.float16
        with open(self.path, "rb") as f:
            f.seek(self.data_offset + off)
            arr = np.fromfile(f, dtype=dt, count=count).reshape(shape)
        if as_f32 and arr.dtype != np.float32:
            return arr.astype(np.float32)
        return arr


def load_voice_overlay_edits(overlay_path: str, scale: float, base_arch: str, base_tensors: set):
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"voice overlay scale must be finite and > 0, got {scale}")
    ov = GGUFReader(overlay_path)
    def req_str_meta(k: str) -> str:
        if k not in ov.kv:
            return ""
        if ov.kv_types.get(k) != 8:
            raise ValueError(f"Overlay metadata {k} must be a GGUF string")
        return ov.kv[k]

    def req_f32_meta(k: str, default: float = 1.0) -> float:
        if k not in ov.kv:
            return default
        if ov.kv_types.get(k) != 6:
            raise ValueError(f"Overlay metadata {k} must be a GGUF float32")
        val = float(ov.kv[k])
        if not math.isfinite(val):
            raise ValueError(f"Overlay metadata {k} is not finite")
        return val

    if req_str_meta("general.architecture") != "cosyvoice3-voice-overlay":
        raise ValueError(f"Not a voice overlay GGUF: {overlay_path}")
    if req_str_meta("cosyvoice.overlay.format") != "cosyvoice3-voice-overlay-v1":
        raise ValueError(f"Unsupported overlay format: {ov.kv.get('cosyvoice.overlay.format')}")
    exp_base = req_str_meta("cosyvoice.overlay.base_architecture")
    if exp_base and exp_base != base_arch:
        raise ValueError(f"Base arch mismatch: {exp_base} vs {base_arch}")
    default_scale = req_f32_meta("cosyvoice.overlay.default_scale", 1.0)
    global_scale = float(scale) * default_scale
    if not math.isfinite(global_scale) or not ov.tensors:
        raise ValueError("Invalid overlay effective scale or empty tensor inventory")

    edits = {}
    for name in ov.tensors:
        if name.endswith(".lora_a"):
            tgt = name[:-7]
            slot = "a"
        elif name.endswith(".lora_b"):
            tgt = name[:-7]
            slot = "b"
        else:
            tgt = name
            slot = "replacement"
        if tgt not in base_tensors:
            raise ValueError(f"Voice overlay targets unknown base tensor: {tgt}")
        ed = edits.setdefault(tgt, {})
        if slot in ed:
            raise ValueError(f"Duplicate voice overlay tensor: {name}")
        ed[slot] = name

    for tgt, ed in edits.items():
        if "replacement" in ed:
            if "a" in ed or "b" in ed:
                raise ValueError(f"Voice overlay mixes replacement and LoRA for {tgt}")
        else:
            if "a" not in ed or "b" not in ed:
                raise ValueError(f"Voice overlay missing lora_a/lora_b pair for {tgt}")
            t_scale = req_f32_meta(f"cosyvoice.overlay.tensor_scale.{tgt}", 1.0)
            if not math.isfinite(global_scale * t_scale):
                raise ValueError(f"Non-finite overlay tensor scale for {tgt}")
    return ov, global_scale, edits, set()


def apply_overlay_to_tensor(name: str, arr: np.ndarray, overlay_ctx, keep_f32: bool = False):
    if overlay_ctx is None:
        return arr
    ov, global_scale, edits, consumed = overlay_ctx
    if name not in edits:
        return arr
    consumed.add(name)
    ed = edits[name]
    orig_dtype = arr.dtype
    if "replacement" in ed:
        rep = ov.read_tensor(ed["replacement"])
        if rep.shape != arr.shape:
            raise ValueError(f"Replacement shape mismatch for {name}: {rep.shape} vs {arr.shape}")
        if not np.all(np.isfinite(rep)):
            raise ValueError(f"Non-finite replacement weight for {name}")
        if keep_f32 or orig_dtype == np.float32:
            return rep.astype(np.float32)
        out_f16 = rep.astype(np.float16)
        if not np.all(np.isfinite(out_f16)):
            raise ValueError(f"FP16 overflow in replacement weight for {name}")
        return out_f16
    a = ov.read_tensor(ed["a"], as_f32=True)  # shape (rank, in_dim)
    b = ov.read_tensor(ed["b"], as_f32=True)  # shape (out_dim, rank)
    if arr.ndim != 2 or a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"LoRA edit requires 2D tensors for {name}")
    if a.shape[1] != arr.shape[1] or b.shape[0] != arr.shape[0] or a.shape[0] != b.shape[1]:
        raise ValueError(f"Incompatible LoRA shape for {name}: base={arr.shape}, a={a.shape}, b={b.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError(f"Non-finite LoRA factor for {name}")
    t_scale = float(ov.kv.get(f"cosyvoice.overlay.tensor_scale.{name}", 1.0))
    eff = global_scale * t_scale
    merged = arr.astype(np.float32) + eff * (b @ a)
    if not np.all(np.isfinite(merged)):
        raise ValueError(f"Non-finite merged weight for {name}")
    if keep_f32 or orig_dtype == np.float32:
        return merged
    out_f16 = merged.astype(np.float16)
    if not np.all(np.isfinite(out_f16)):
        raise ValueError(f"FP16 overflow in merged weight for {name}")
    return out_f16


def silu_f32(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def precompute_adaln_table(reader: GGUFReader, overlay_ctx, diffusion_steps: int = 10, depth: int = 22) -> np.ndarray:
    """
    Exact FP32 reproduction of cosyvoice-loader.cpp DiT AdaLN precomputation:
      Output shape: [diffusion_steps, 6*depth + 2, 1024] F32 (C-contiguous -> step s, row r, dim d)
      Per block b (0..21), rows [6*b .. 6*b+5]:
        0: shift_msa
        1: scale_msa + 1.0
        2: gate_msa
        3: shift_mlp
        4: scale_mlp + 1.0
        5: gate_mlp
      Final norm_out, rows [132, 133]:
        132: scale + 1.0
        133: shift
    """
    t_span = [1.0 - math.cos(0.5 * math.pi * i / diffusion_steps) for i in range(diffusion_steps + 1)]
    half_dim = 128
    emb_step = math.log(10000.0) / (half_dim - 1)
    emb_freq = np.array([math.exp(i * -emb_step) * 1000.0 for i in range(half_dim)], dtype=np.float32)

    def get_lin(prefix):
        w = apply_overlay_to_tensor(f"{prefix}.weight", reader.read_tensor(f"{prefix}.weight"), overlay_ctx).astype(np.float32)
        b = apply_overlay_to_tensor(f"{prefix}.bias", reader.read_tensor(f"{prefix}.bias"), overlay_ctx).astype(np.float32)
        return w, b

    w_m0, b_m0 = get_lin("decoder.estimator.time_embed.time_mlp.0")
    w_m2, b_m2 = get_lin("decoder.estimator.time_embed.time_mlp.2")

    t_embs = []
    for s in range(diffusion_steps):
        # Match get_t_and_dt accumulation in cosyvoice-graph.cpp
        t_val = np.float32(t_span[0])
        for cur in range(1, s + 1):
            t_val = np.float32(t_val + np.float32(np.float32(t_span[cur]) - np.float32(t_span[cur - 1])))
        arg = t_val * emb_freq
        sin_cos = np.concatenate([np.sin(arg), np.cos(arg)], axis=0).astype(np.float32)
        h = silu_f32(w_m0 @ sin_cos + b_m0)
        te = silu_f32(w_m2 @ h + b_m2)
        t_embs.append(te)
    t_embs = np.stack(t_embs, axis=0)  # [steps, 1024]

    n_rows = 6 * depth + 2
    table = np.zeros((diffusion_steps, n_rows, 1024), dtype=np.float32)

    for b in range(depth):
        w, bias = get_lin(f"decoder.estimator.transformer_blocks.{b}.attn_norm.linear")
        out = (t_embs @ w.T + bias[None, :]).reshape(diffusion_steps, 6, 1024)
        out[:, 1, :] += 1.0  # scale_msa + 1
        out[:, 4, :] += 1.0  # scale_mlp + 1
        table[:, b * 6 : b * 6 + 6, :] = out

    w_fn, b_fn = get_lin("decoder.estimator.norm_out.linear")
    out_fn = (t_embs @ w_fn.T + b_fn[None, :]).reshape(diffusion_steps, 2, 1024)
    out_fn[:, 0, :] += 1.0  # final scale + 1
    table[:, depth * 6 : depth * 6 + 2, :] = out_fn
    return table


def quantize_q8i_g64_soa(w_f32: np.ndarray):
    """
    Quantize a 2D weight matrix [M, K] (M % 64 == 0, K % 64 == 0) to Wave32-SoA Q8I-G64:
      - Symmetric int8 [-127..+127], zero tail clipping, per-64-group native IEEE FP32 scale d = amax / 127.0
      - Output bytes layout: uint32 array of shape [M // 32, K // 64, 17, 32]
        * words 0..15: 16 x u32 packing 4 consecutive signed int8 weights [k0,k1,k2,k3] for lane=0..31
        * word  16:    float32 scale d (bitcast as u32) for lane=0..31
    Returns (packed_u32_bytes, snr_db, rel_rmse, max_abs).
    """
    if w_f32.ndim != 2:
        raise ValueError(f"Q8I-G64 requires 2D matrix, got ndim={w_f32.ndim}")
    M, K = w_f32.shape
    if M <= 0 or K <= 0 or (M % 64) != 0 or (K % 64) != 0:
        raise ValueError(f"Shape ({M}, {K}) must be positive and aligned to (64, 64) for WMMA Q8I-G64")
    if not np.all(np.isfinite(w_f32)):
        raise ValueError("Cannot quantize tensor containing NaN or Inf")
    mt = M // 32
    kg = K // 64

    w_grp = w_f32.reshape(M, kg, 64)
    amax = np.max(np.abs(w_grp), axis=2)  # [M, kg]
    active = amax > 1e-12
    d = np.where(active, amax / 127.0, 0.0).astype(np.float32)  # [M, kg]
    inv_d = np.where(active, 127.0 / np.maximum(amax, 1e-12), 0.0).astype(np.float32)
    q = np.clip(np.rint(w_grp * inv_d[:, :, None]), -127, 127).astype(np.int8)  # [M, kg, 64]

    # Compute exact dequantization error metrics
    w_hat = (q.astype(np.float32) * d[:, :, None]).reshape(M, K)
    diff = w_f32 - w_hat
    err_norm = float(np.sqrt(np.mean(diff * diff)))
    sig_norm = float(np.sqrt(np.mean(w_f32 * w_f32)))
    rel_rmse = err_norm / max(sig_norm, 1e-12)
    snr_db = 20.0 * math.log10(max(sig_norm, 1e-12) / max(err_norm, 1e-12))
    max_abs = float(np.max(np.abs(diff)))

    # Pack to Wave32-SoA [mt, kg, 17, 32] uint32
    # q has shape [mt, 32, kg, 16, 4] int8 -> view as u32 [mt, 32, kg, 16] -> transpose to [mt, kg, 16, 32]
    q_u32 = np.ascontiguousarray(q.reshape(mt, 32, kg, 64)).view(np.uint32).reshape(mt, 32, kg, 16)
    q_soa = np.transpose(q_u32, (0, 2, 3, 1))  # [mt, kg, 16, 32]
    d_u32 = np.ascontiguousarray(d.reshape(mt, 32, kg)).view(np.uint32)  # [mt, 32, kg]
    d_soa = np.transpose(d_u32, (0, 2, 1))[:, :, None, :]  # [mt, kg, 1, 32]

    tile = np.ascontiguousarray(np.concatenate([q_soa, d_soa], axis=2))  # [mt, kg, 17, 32] uint32
    return tile.tobytes(), snr_db, rel_rmse, max_abs


def build_tokenizer_blob(reader: GGUFReader) -> bytes:
    """
    Pack tokenizer vocab, token_types, merges, and pre_tokenizer regex into a compact binary blob:
      u32 n_vocab, u32 n_merges, u32 regex_len, regex_bytes
      n_vocab x (i32 token_type, u32 len, utf8_bytes)
      n_merges x (u32 len, utf8_bytes)
    """
    tokens = reader.kv["tokenizer.vocab.tokens"]
    types  = reader.kv["tokenizer.vocab.token_types"]
    merges = reader.kv["tokenizer.model.merges"]
    regex  = reader.kv["tokenizer.pre_tokenizer.regex"].encode("utf-8", "surrogateescape")

    parts = [struct.pack("<III", len(tokens), len(merges), len(regex)), regex]
    for tok, tp in zip(tokens, types):
        b = tok.encode("utf-8", "surrogateescape")
        parts.append(struct.pack("<iI", int(tp), len(b)))
        parts.append(b)
    for m in merges:
        b = m.encode("utf-8", "surrogateescape")
        parts.append(struct.pack("<I", len(b)))
        parts.append(b)
    return b"".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Source CosyVoice3-2512_F16_HiFT-F32.gguf")
    ap.add_argument("--output", required=True, help="Destination .rcv3 file")
    ap.add_argument("--mode", choices=["f16", "q8i"], required=True, help="f16 (Lossless) or q8i (Q8I-G64)")
    ap.add_argument("--voice-overlay", default=None, help="Optional cosyvoice3-voice-overlay-v1 .gguf")
    ap.add_argument("--overlay-scale", type=float, default=1.0)
    ap.add_argument("--audit-json", default=None, help="Optional path to save quantization audit JSON")
    args = ap.parse_args()

    t0 = time.perf_counter()
    reader = GGUFReader(args.input)
    arch = reader.kv["general.architecture"]
    if arch != "cosyvoice3-2512":
        raise ValueError(f"Unexpected architecture: {arch}")

    overlay_ctx = None
    if args.voice_overlay:
        overlay_ctx = load_voice_overlay_edits(args.voice_overlay, args.overlay_scale, arch, set(reader.tensors.keys()))
        print(f"[PACK] Loaded voice overlay: {os.path.basename(args.voice_overlay)} (scale={args.overlay_scale})")

    def get_t(name, as_f32=False):
        arr = reader.read_tensor(name, as_f32=False)
        arr = apply_overlay_to_tensor(name, arr, overlay_ctx, keep_f32=(as_f32 or args.mode == "q8i"))
        if as_f32 and arr.dtype != np.float32:
            return arr.astype(np.float32)
        return arr

    # Build metadata dict
    diffusion_steps = int(reader.kv.get("decoder.diffusion_steps", 10))
    t_span = [1.0 - math.cos(0.5 * math.pi * i / diffusion_steps) for i in range(diffusion_steps + 1)]
    default_silent = [1, 2, 28, 29, 55, 248, 494, 2241, 2242, 2322, 2323]

    meta = {
        "architecture": arch,
        "quant_mode": args.mode,
        "voice_overlay": os.path.basename(args.voice_overlay) if args.voice_overlay else "",
        "sample_rate": int(reader.kv["sample_rate"]),
        "instruction_prefix": reader.kv.get("cosyvoice.instruction_prefix", ""),
        "llm": {
            "n_layers": int(reader.kv["num_hidden_layers"]),
            "n_heads": int(reader.kv["num_attention_heads"]),
            "n_kv_heads": int(reader.kv["num_key_value_heads"]),
            "dim": 896,
            "head_dim": 64,
            "ffn_dim": 4864,
            "vocab_size": 151936,
            "speech_vocab_size": 6761,
            "rms_norm_eps": float(reader.kv["rms_norm_eps"]),
            "rope_theta": float(reader.kv["rope_theta"]),
            "sos_token_id": int(reader.kv["sos_token_id"]),
            "task_token_id": int(reader.kv["task_token_id"]),
            "stop_token_ids": [int(x) for x in reader.kv["stop_token_ids"]],
            "silent_token_ids": [int(x) for x in reader.kv.get("silent_token_ids", default_silent)],
            "sampling": {
                "temperature": 1.0,
                "top_k": int(reader.kv["sampling.top_k"]),
                "top_p": float(reader.kv["sampling.top_p"]),
                "win_size": int(reader.kv["sampling.win_size"]),
                "tau_r": float(reader.kv["sampling.tau_r"]),
                "min_token_text_ratio": 2.0,
                "max_token_text_ratio": 20.0,
            },
        },
        "flow": {
            "token_mel_ratio": int(reader.kv["token_mel_ratio"]),
            "pre_lookahead_len": int(reader.kv["pre_lookahead_layer.pre_lookahead_len"]),
            "diffusion_steps": diffusion_steps,
            "t_span": t_span,
            "inference_cfg_rate": float(reader.kv["decoder.inference_cfg_rate"]),
            "dit_depth": int(reader.kv["decoder.estimator.depth"]),
            "dit_heads": int(reader.kv["decoder.estimator.heads"]),
            "dit_dim": 1024,
            "dit_head_dim": 64,
            "dit_ffn_dim": 2048,
            "mel_dim": int(reader.kv["decoder.estimator.mel_dim"]),
        },
        "hift": {
            "nb_harmonics": int(reader.kv["nb_harmonics"]),
            "nsf_alpha": float(reader.kv["nsf_alpha"]),
            "nsf_sigma": float(reader.kv["nsf_sigma"]),
            "nsf_voiced_threshold": int(reader.kv["nsf_voiced_threshold"]),
            "lrelu_slope": float(reader.kv["lrelu_slope"]),
            "audio_limit": float(reader.kv["audio_limit"]),
            "nfft": int(reader.kv["istft_params.n_fft"]),
            "hop_len": int(reader.kv["istft_params.hop_len"]),
            "num_kernels": int(reader.kv["num_kernels"]),
            "upsample_rates": [int(x) for x in reader.kv["upsample_rates"]],
            "resblock_dilations": [
                [int(x) for x in reader.kv[f"resblocks.{i}.dilations"]] for i in range(9)
            ],
            "source_resblock_dilations": [
                [int(x) for x in reader.kv[f"source_resblocks.{i}.dilations"]] for i in range(3)
            ],
        },
    }

    entries = []  # list of (name, dtype, shape, raw_bytes, vram_resident)
    quant_audit = []

    def add_f32(name: str, arr: np.ndarray, vram: bool = True):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.all(np.isfinite(a)):
            raise ValueError(f"Non-finite FP32 tensor: {name}")
        entries.append((name, DTYPE_F32, a.shape, a.tobytes(), vram))

    def add_f16(name: str, arr: np.ndarray, vram: bool = True):
        a = np.ascontiguousarray(arr, dtype=np.float16)
        if not np.all(np.isfinite(a)):
            raise ValueError(f"Non-finite or overflowed FP16 tensor: {name}")
        entries.append((name, DTYPE_F16, a.shape, a.tobytes(), vram))

    def add_linear_2d(name: str, arr_f16_or_f32: np.ndarray, stage: str):
        if args.mode == "f16":
            add_f16(name, arr_f16_or_f32, vram=True)
        else:
            w32 = arr_f16_or_f32.astype(np.float32)
            raw, snr_db, rel_rmse, max_abs = quantize_q8i_g64_soa(w32)
            entries.append((name, DTYPE_Q8I_G64, w32.shape, raw, True))
            quant_audit.append({
                "name": name, "stage": stage, "shape": list(w32.shape),
                "snr_db": round(snr_db, 3), "rel_rmse": round(rel_rmse, 6), "max_abs": round(max_abs, 6),
            })

    # 1. LLM Weights
    add_f16("llm.embed_tokens.weight", get_t("embed_tokens.weight"), vram=False)  # CPU mmap only!
    add_f32("llm.speech_embedding.weight", get_t("speech_embedding.weight", as_f32=True), vram=True)
    add_f32("llm.norm.weight", get_t("norm.weight", as_f32=True), vram=True)
    add_f32("llm.llm_decoder.weight", get_t("llm_decoder.weight", as_f32=True), vram=True)

    for i in range(meta["llm"]["n_layers"]):
        p = f"layers.{i}"
        add_f32(f"llm.L{i}.in_norm", get_t(f"{p}.input_layernorm.weight", as_f32=True))
        add_f32(f"llm.L{i}.post_norm", get_t(f"{p}.post_attention_layernorm.weight", as_f32=True))

        wq = get_t(f"{p}.self_attn.q_proj.weight")
        wk = get_t(f"{p}.self_attn.k_proj.weight")
        wv = get_t(f"{p}.self_attn.v_proj.weight")
        add_linear_2d(f"llm.L{i}.qkv.weight", np.concatenate([wq, wk, wv], axis=0), "llm")

        bq = get_t(f"{p}.self_attn.q_proj.bias", as_f32=True)
        bk = get_t(f"{p}.self_attn.k_proj.bias", as_f32=True)
        bv = get_t(f"{p}.self_attn.v_proj.bias", as_f32=True)
        add_f32(f"llm.L{i}.qkv.bias", np.concatenate([bq, bk, bv], axis=0))

        add_linear_2d(f"llm.L{i}.o.weight", get_t(f"{p}.self_attn.o_proj.weight"), "llm")

        wg = get_t(f"{p}.mlp.gate_proj.weight")
        wu = get_t(f"{p}.mlp.up_proj.weight")
        add_linear_2d(f"llm.L{i}.gate_up.weight", np.concatenate([wg, wu], axis=0), "llm")
        add_linear_2d(f"llm.L{i}.down.weight", get_t(f"{p}.mlp.down_proj.weight"), "llm")

    # 2. Flow Front-End + Pre-Folded AdaLN Table + DiT 22L
    add_f32("flow.input_embedding.weight", get_t("input_embedding.weight", as_f32=True))
    add_f32("flow.spk_affine.weight", get_t("spk_embed_affine_layer.weight", as_f32=True))
    add_f32("flow.spk_affine.bias", get_t("spk_embed_affine_layer.bias", as_f32=True))
    add_f32("flow.pre_lookahead.conv1.weight", get_t("pre_lookahead_layer.conv1.weight", as_f32=True))
    add_f32("flow.pre_lookahead.conv1.bias", get_t("pre_lookahead_layer.conv1.bias", as_f32=True))
    add_f32("flow.pre_lookahead.conv2.weight", get_t("pre_lookahead_layer.conv2.weight", as_f32=True))
    add_f32("flow.pre_lookahead.conv2.bias", get_t("pre_lookahead_layer.conv2.bias", as_f32=True))

    # Pre-folded AdaLN table [10, 134, 1024] F32 (saves 277 MB VRAM!)
    adaln_tbl = precompute_adaln_table(reader, overlay_ctx, diffusion_steps, meta["flow"]["dit_depth"])
    add_f32("dit.adaln_table", adaln_tbl)

    # InputEmbedding & Output proj (kept in native F16/F32, NEVER quantized!)
    add_f16("dit.input_proj.weight", get_t("decoder.estimator.input_embed.proj.weight"))
    add_f32("dit.input_proj.bias", get_t("decoder.estimator.input_embed.proj.bias", as_f32=True))
    add_f16("dit.conv_pos.conv1.weight", get_t("decoder.estimator.input_embed.conv_pos_embed.conv1.0.weight"))
    add_f32("dit.conv_pos.conv1.bias", get_t("decoder.estimator.input_embed.conv_pos_embed.conv1.0.bias", as_f32=True))
    add_f16("dit.conv_pos.conv2.weight", get_t("decoder.estimator.input_embed.conv_pos_embed.conv2.0.weight"))
    add_f32("dit.conv_pos.conv2.bias", get_t("decoder.estimator.input_embed.conv_pos_embed.conv2.0.bias", as_f32=True))
    add_f16("dit.proj_out.weight", get_t("decoder.estimator.proj_out.weight"))
    add_f32("dit.proj_out.bias", get_t("decoder.estimator.proj_out.bias", as_f32=True))

    for b in range(meta["flow"]["dit_depth"]):
        p = f"decoder.estimator.transformer_blocks.{b}"
        wq = get_t(f"{p}.attn.to_q.weight")
        wk = get_t(f"{p}.attn.to_k.weight")
        wv = get_t(f"{p}.attn.to_v.weight")
        add_linear_2d(f"dit.B{b}.qkv.weight", np.concatenate([wq, wk, wv], axis=0), "dit")

        bq = get_t(f"{p}.attn.to_q.bias", as_f32=True)
        bk = get_t(f"{p}.attn.to_k.bias", as_f32=True)
        bv = get_t(f"{p}.attn.to_v.bias", as_f32=True)
        add_f32(f"dit.B{b}.qkv.bias", np.concatenate([bq, bk, bv], axis=0))

        add_linear_2d(f"dit.B{b}.out.weight", get_t(f"{p}.attn.to_out.0.weight"), "dit")
        add_f32(f"dit.B{b}.out.bias", get_t(f"{p}.attn.to_out.0.bias", as_f32=True))

        add_linear_2d(f"dit.B{b}.ff0.weight", get_t(f"{p}.ff.ff.0.0.weight"), "dit")
        add_f32(f"dit.B{b}.ff0.bias", get_t(f"{p}.ff.ff.0.0.bias", as_f32=True))
        add_linear_2d(f"dit.B{b}.ff2.weight", get_t(f"{p}.ff.ff.2.weight"), "dit")
        add_f32(f"dit.B{b}.ff2.bias", get_t(f"{p}.ff.ff.2.bias", as_f32=True))

    # 3. HiFT Vocoder (100% F32, channel-last [C_out, K, C_in] conv weights + pre-clamped Snake!)
    def add_conv_f32(dst_prefix: str, src_prefix: str):
        w = get_t(f"{src_prefix}.weight", as_f32=True)
        if w.ndim == 3:
            w = np.ascontiguousarray(np.transpose(w, (0, 2, 1)))  # [C_out, C_in, K] -> [C_out, K, C_in]
        add_f32(f"{dst_prefix}.weight", w)
        add_f32(f"{dst_prefix}.bias", get_t(f"{src_prefix}.bias", as_f32=True))

    def add_snake_f32(dst_prefix: str, src_prefix: str):
        alpha = get_t(f"{src_prefix}.alpha", as_f32=True).copy()
        alpha[np.abs(alpha) < 1e-6] = 1e-6
        inv_alpha = (1.0 / alpha).astype(np.float32)
        add_f32(f"{dst_prefix}.alpha", alpha)
        add_f32(f"{dst_prefix}.inv_alpha", inv_alpha)

    for idx in [0, 2, 4, 6, 8]:
        add_conv_f32(f"hift.f0.condnet.{idx}", f"f0_predictor.condnet.{idx}")
    add_conv_f32("hift.f0.classifier", "f0_predictor.classifier")
    add_conv_f32("hift.m_source.l_linear", "m_source.l_linear")
    add_conv_f32("hift.conv_pre", "conv_pre")
    add_conv_f32("hift.conv_post", "conv_post")

    for i in range(3):
        add_conv_f32(f"hift.ups.{i}", f"ups.{i}")
        add_conv_f32(f"hift.source_downs.{i}", f"source_downs.{i}")
        for k in range(3):
            add_snake_f32(f"hift.source_resblocks.{i}.a1.{k}", f"source_resblocks.{i}.activations1.{k}")
            add_conv_f32(f"hift.source_resblocks.{i}.c1.{k}", f"source_resblocks.{i}.convs1.{k}")
            add_snake_f32(f"hift.source_resblocks.{i}.a2.{k}", f"source_resblocks.{i}.activations2.{k}")
            add_conv_f32(f"hift.source_resblocks.{i}.c2.{k}", f"source_resblocks.{i}.convs2.{k}")

    for i in range(9):
        for k in range(3):
            add_snake_f32(f"hift.resblocks.{i}.a1.{k}", f"resblocks.{i}.activations1.{k}")
            add_conv_f32(f"hift.resblocks.{i}.c1.{k}", f"resblocks.{i}.convs1.{k}")
            add_snake_f32(f"hift.resblocks.{i}.a2.{k}", f"resblocks.{i}.activations2.{k}")
            add_conv_f32(f"hift.resblocks.{i}.c2.{k}", f"resblocks.{i}.convs2.{k}")

    # 4. Verify every voice overlay edit was applied (zero silent skips!)
    if overlay_ctx is not None:
        _, _, edits, consumed = overlay_ctx
        unconsumed = sorted(set(edits.keys()) - consumed)
        if unconsumed:
            raise ValueError(f"Voice overlay contained unapplied tensor edits: {unconsumed[:5]}")

    # 5. Pack tokenizer blob
    tok_blob = build_tokenizer_blob(reader)

    # Compute exact offsets & write RCV3 binary container
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    # Header: magic(4) version(u32) quant_mode(u32) n_tensors(u32) meta_len(u64) tok_offset(u64) tok_len(u64)
    hdr_size = 4 + 4 + 4 + 4 + 8 + 8 + 8  # 40 bytes
    # Entry: name(96s) dtype(u32) ndims(u32) flags(u32) pad(u32) ne[4](4*u64) offset(u64) nbytes(u64) = 160 bytes
    ent_size = 96 + 16 + 32 + 16  # 160 bytes

    dir_start = align_up(hdr_size + len(meta_bytes), ALIGN)
    tok_offset = align_up(dir_start + len(entries) * ent_size, ALIGN)
    data_cur = align_up(tok_offset + len(tok_blob), ALIGN)

    dir_records = []
    vram_bytes = 0
    cpu_bytes = 0
    for name, dtype, shape, raw, vram in entries:
        nb = name.encode("utf-8")
        if len(nb) >= 96:
            raise ValueError(f"Tensor name too long: {name}")
        ne = list(shape) + [1] * (4 - len(shape))
        flags = 1 if vram else 0
        off = data_cur
        dir_records.append((nb.ljust(96, b"\x00"), dtype, len(shape), flags, ne, off, len(raw)))
        data_cur = align_up(data_cur + len(raw), ALIGN)
        if vram:
            vram_bytes += len(raw)
        else:
            cpu_bytes += len(raw)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as f:
        quant_id = 0 if args.mode == "f16" else 1
        f.write(struct.pack("<4sIIIQQQ", b"RCV3", 1, quant_id, len(entries), len(meta_bytes), tok_offset, len(tok_blob)))
        f.write(meta_bytes)
        f.write(b"\x00" * (dir_start - f.tell()))
        for nb, dtype, ndims, flags, ne, off, nbytes in dir_records:
            f.write(struct.pack("<96sIIII4QQQ", nb, dtype, ndims, flags, 0, ne[0], ne[1], ne[2], ne[3], off, nbytes))
        f.write(b"\x00" * (tok_offset - f.tell()))
        f.write(tok_blob)
        for (_, _, _, raw, _), rec in zip(entries, dir_records):
            off = rec[5]
            if f.tell() < off:
                f.write(b"\x00" * (off - f.tell()))
            f.write(raw)
        if f.tell() < data_cur:
            f.write(b"\x00" * (data_cur - f.tell()))

    dt = time.perf_counter() - t0
    file_mb = os.path.getsize(args.output) / 1048576.0
    print(f"[PACK] Wrote {args.output} ({file_mb:.2f} MB) in {dt:.2f}s | mode={args.mode} | tensors={len(entries)}")
    print(f"[PACK] Footprint: GPU_VRAM_weights={vram_bytes/1048576:.2f} MB | CPU_mmap_weights={cpu_bytes/1048576:.2f} MB | tok_blob={len(tok_blob)/1048576:.2f} MB")

    if quant_audit:
        for stg in ("llm", "dit"):
            sub = [x for x in quant_audit if x["stage"] == stg]
            min_snr = min(x["snr_db"] for x in sub)
            avg_snr = sum(x["snr_db"] for x in sub) / len(sub)
            max_rmse = max(x["rel_rmse"] for x in sub)
            worst = min(sub, key=lambda x: x["snr_db"])
            print(f"[AUDIT] {stg.upper():3s} Q8I-G64 ({len(sub):3d} matrices): avg_SNR={avg_snr:.2f} dB | min_SNR={min_snr:.2f} dB ({worst['name']}) | max_rel_rmse={max_rmse:.6f}")
            if min_snr < 38.0:
                raise ValueError(f"Quantization SNR below 38 dB on {worst['name']} ({min_snr:.2f} dB)!")
        if args.audit_json:
            with open(args.audit_json, "w", encoding="utf-8") as af:
                json.dump({"mode": args.mode, "vram_mb": round(vram_bytes/1048576, 2), "matrices": quant_audit}, af, indent=2)


if __name__ == "__main__":
    main()
