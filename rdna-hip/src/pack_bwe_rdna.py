#!/usr/bin/env python3
"""Pack official MIT AP-BWE 24k->48k safetensors into native RDNA .rbwe container format.
Supports:
  - f16 (lossless): ConvNeXt pwconv1/pwconv2 in FP16, all conv_pre/dwconv/norm/post in FP32 (~65 MB)
  - q8i (compact):  ConvNeXt pwconv1/pwconv2 in Wave32-SoA Q8I-G64, rest in FP32 (~43 MB)
Pure numpy + struct safetensors reader (zero PyTorch dependency).
"""
import argparse
import json
import math
import pathlib
import struct
import numpy as np

RCV3_MAGIC = b"RCV3RDNA"
DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q8I_G64 = 2


def load_safetensors_numpy(path: pathlib.Path) -> dict:
    dtype_map = {"F32": np.float32, "F16": np.float16, "F64": np.float64}
    out = {}
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            dt_str = info["dtype"]
            if dt_str not in dtype_map:
                raise ValueError(f"Unsupported safetensors dtype {dt_str} for {name}")
            o0, o1 = info["data_offsets"]
            f.seek(data_base + o0)
            raw = f.read(o1 - o0)
            arr = np.frombuffer(raw, dtype=dtype_map[dt_str]).reshape(info["shape"]).astype(np.float32)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite source weight in {name}")
            out[name] = arr
    return out


def quantize_q8i_g64_soa(w_f32: np.ndarray):
    """Exact same Wave32-SoA Q8I-G64 packing used by rdna_cv3_gemm.cuh!"""
    if w_f32.ndim != 2:
        raise ValueError(f"Q8I-G64 requires 2D weight, got ndim={w_f32.ndim}")
    M, K = w_f32.shape
    if M <= 0 or K <= 0 or (M % 64) != 0 or (K % 64) != 0:
        raise ValueError(f"Shape {(M, K)} must be positive and divisible by (64, 64) for WMMA Q8I-G64")
    if not np.all(np.isfinite(w_f32)):
        raise ValueError("Cannot quantize tensor containing NaN or Inf")
    n_tiles = M // 32
    n_kg = K // 64
    w_blocks = w_f32.reshape(n_tiles, 32, n_kg, 64).transpose(0, 2, 1, 3)  # [tiles, n_kg, 32, 64]
    amax = np.max(np.abs(w_blocks), axis=-1)  # [tiles, n_kg, 32]
    active = amax > 1e-12
    scales = np.where(active, amax / 127.0, 0.0).astype(np.float32)
    inv_s = np.where(active, 127.0 / np.maximum(amax, 1e-12), 0.0).astype(np.float32)
    q = np.clip(np.rint(w_blocks * inv_s[..., None]), -127, 127).astype(np.int8)

    w_hat = (q.astype(np.float32) * scales[..., None]).transpose(0, 2, 1, 3).reshape(M, K)
    diff = w_f32 - w_hat
    err_norm = float(np.sqrt(np.mean(diff * diff)))
    sig_norm = float(np.sqrt(np.mean(w_f32 * w_f32)))
    rel_rmse = err_norm / max(sig_norm, 1e-12)
    snr_db = 20.0 * math.log10(max(sig_norm, 1e-12) / max(err_norm, 1e-12))
    max_abs = float(np.max(np.abs(diff)))

    # Pack 64 int8 -> 16 uint32 per row, then SoA transpose to [tiles, n_kg, 16, 32]
    q_u32 = np.frombuffer(np.ascontiguousarray(q).tobytes(), dtype=np.uint32).reshape(n_tiles, n_kg, 32, 16)
    q_soa = np.ascontiguousarray(q_u32.transpose(0, 1, 3, 2))  # [tiles, n_kg, 16, 32]
    s_u32 = np.frombuffer(np.ascontiguousarray(scales).tobytes(), dtype=np.uint32).reshape(n_tiles, n_kg, 1, 32)
    packed = np.concatenate([q_soa, s_u32], axis=2)  # [tiles, n_kg, 17, 32]
    return np.ascontiguousarray(packed, dtype=np.uint32), snr_db, rel_rmse, max_abs


def pack_bwe(src_dir: pathlib.Path, out_path: pathlib.Path, quant_mode: str, audit_json: pathlib.Path = None):
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    sd = load_safetensors_numpy(src_dir / "g_24kto48k.safetensors")

    q_flag = 1 if quant_mode == "q8i" else 0
    tensors = []  # (name, dtype, shape, raw_bytes)
    quant_audit = []

    def add_tensor(name: str, arr: np.ndarray, dtype: int, logical_shape=None):
        shp = list(logical_shape) if logical_shape is not None else list(arr.shape)
        if dtype != DTYPE_Q8I_G64 and not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite or overflowed BWE tensor: {name}")
        raw = np.ascontiguousarray(arr).tobytes()
        tensors.append((name, dtype, shp, raw))

    # Pack conv_pre weights as [C_out, K, C_in] FP32 so channel-last [T, C] SGEMM is direct!
    for branch in ["mag", "pha"]:
        w = sd[f"conv_pre_{branch}.weight"]  # [512, 513, 7] -> [512, 7, 513]
        w_ck = np.ascontiguousarray(w.transpose(0, 2, 1), dtype=np.float32)
        add_tensor(f"bwe.conv_pre_{branch}.weight", w_ck, DTYPE_F32)
        add_tensor(f"bwe.conv_pre_{branch}.bias", sd[f"conv_pre_{branch}.bias"], DTYPE_F32)
        add_tensor(f"bwe.norm_pre_{branch}.weight", sd[f"norm_pre_{branch}.weight"], DTYPE_F32)
        add_tensor(f"bwe.norm_pre_{branch}.bias", sd[f"norm_pre_{branch}.bias"], DTYPE_F32)

        for l in range(cfg["ConvNeXt_layers"]):
            p_in = f"convnext_{branch}.{l}"
            p_out = f"bwe.{branch}.L{l}"
            dw = sd[f"{p_in}.dwconv.weight"].reshape(512, 7)
            add_tensor(f"{p_out}.dw.weight", dw, DTYPE_F32)
            add_tensor(f"{p_out}.dw.bias", sd[f"{p_in}.dwconv.bias"], DTYPE_F32)
            add_tensor(f"{p_out}.norm.weight", sd[f"{p_in}.norm.weight"], DTYPE_F32)
            add_tensor(f"{p_out}.norm.bias", sd[f"{p_in}.norm.bias"], DTYPE_F32)
            add_tensor(f"{p_out}.gamma", sd[f"{p_in}.gamma"], DTYPE_F32)

            for pw in ["pwconv1", "pwconv2"]:
                pw_w = sd[f"{p_in}.{pw}.weight"]
                if q_flag == 1:
                    q_arr, snr_db, rel_rmse, max_abs = quantize_q8i_g64_soa(pw_w)
                    add_tensor(f"{p_out}.{pw}.weight", q_arr, DTYPE_Q8I_G64, logical_shape=pw_w.shape)
                    quant_audit.append({
                        "name": f"{p_out}.{pw}.weight", "shape": list(pw_w.shape),
                        "snr_db": round(snr_db, 3), "rel_rmse": round(rel_rmse, 6), "max_abs": round(max_abs, 6),
                    })
                else:
                    add_tensor(f"{p_out}.{pw}.weight", pw_w.astype(np.float16), DTYPE_F16)
                add_tensor(f"{p_out}.{pw}.bias", sd[f"{p_in}.{pw}.bias"], DTYPE_F32)

        add_tensor(f"bwe.norm_post_{branch}.weight", sd[f"norm_post_{branch}.weight"], DTYPE_F32)
        add_tensor(f"bwe.norm_post_{branch}.bias", sd[f"norm_post_{branch}.bias"], DTYPE_F32)

    for post_nm in ["linear_post_mag", "linear_post_pha_r", "linear_post_pha_i"]:
        add_tensor(f"bwe.{post_nm}.weight", sd[f"{post_nm}.weight"], DTYPE_F32)
        add_tensor(f"bwe.{post_nm}.bias", sd[f"{post_nm}.bias"], DTYPE_F32)

    meta = {
        "format": "ap_bwe_24kto48k",
        "quant_mode": quant_mode,
        "n_fft": int(cfg["n_fft"]),
        "hop_size": int(cfg["hop_size"]),
        "win_size": int(cfg["win_size"]),
        "channels": int(cfg["ConvNeXt_channels"]),
        "layers": int(cfg["ConvNeXt_layers"]),
        "lr_sr": int(cfg["lr_sampling_rate"]),
        "hr_sr": int(cfg["hr_sampling_rate"]),
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    # Header: 8s magic, uint32 version(1), uint32 quant_mode, uint32 n_tensors, uint32 pre_pad, uint64 meta_len, uint64 tok_len(0)
    header_sz = 40
    dir_buf = bytearray()
    data_off = 0
    aligned_chunks = []
    for nm, dt, shp, raw in tensors:
        pad = (256 - (data_off % 256)) % 256
        if pad:
            aligned_chunks.append(b"\x00" * pad)
            data_off += pad
        nb = nm.encode("utf-8")
        dims4 = (shp + [1, 1, 1, 1])[:4]
        dir_buf += struct.pack("<HBB4IQQ", len(nb), dt, len(shp), dims4[0], dims4[1], dims4[2], dims4[3], data_off, len(raw))
        dir_buf += nb
        aligned_chunks.append(raw)
        data_off += len(raw)

    pre_data = header_sz + len(meta_bytes) + len(dir_buf)
    pre_pad = (256 - (pre_data % 256)) % 256

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8sIIIIQQ", RCV3_MAGIC, 1, q_flag, len(tensors), pre_pad, len(meta_bytes), 0))
        f.write(meta_bytes)
        f.write(dir_buf)
        if pre_pad:
            f.write(b"\x00" * pre_pad)
        for ch in aligned_chunks:
            f.write(ch)

    print(f"[PACK] {out_path.name:28s} | mode={quant_mode:3s} | tensors={len(tensors)} | size={out_path.stat().st_size/1048576:.2f} MB")
    if quant_audit:
        min_snr = min(x["snr_db"] for x in quant_audit)
        avg_snr = sum(x["snr_db"] for x in quant_audit) / len(quant_audit)
        worst = min(quant_audit, key=lambda x: x["snr_db"])
        print(f"[AUDIT] BWE Q8I-G64 ({len(quant_audit)} matrices): avg_SNR={avg_snr:.2f} dB | min_SNR={min_snr:.2f} dB ({worst['name']})")
        if min_snr < 38.0:
            raise ValueError(f"BWE quantization SNR below 38 dB on {worst['name']} ({min_snr:.2f} dB)")
        if audit_json is not None:
            audit_json.parent.mkdir(parents=True, exist_ok=True)
            audit_json.write_text(json.dumps({"mode": quant_mode, "matrices": quant_audit}, indent=2), encoding="utf-8")


def main():
    root = pathlib.Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Pack AP-BWE 24k->48k safetensors into native RDNA .rbwe")
    ap.add_argument("--input-dir", type=pathlib.Path, default=root / "models" / "bwe" / "ap_bwe_24kto48k" / "weights" / "24kto48k")
    ap.add_argument("--output", type=pathlib.Path, default=None, help="Output .rbwe path (default: pack both F16 & Q8I into models/)")
    ap.add_argument("--mode", choices=["f16", "q8i", "both"], default="both")
    ap.add_argument("--audit-json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    out_dir = root / "models"
    if args.mode == "both":
        if args.output is not None:
            raise ValueError("--output cannot be combined with --mode both (use --mode f16 or --mode q8i)")
        pack_bwe(args.input_dir, out_dir / "AP_BWE_24k48k_F16.rbwe", "f16")
        pack_bwe(args.input_dir, out_dir / "AP_BWE_24k48k_Q8I.rbwe", "q8i", audit_json=args.audit_json)
    else:
        default_name = "AP_BWE_24k48k_F16.rbwe" if args.mode == "f16" else "AP_BWE_24k48k_Q8I.rbwe"
        pack_bwe(args.input_dir, args.output or (out_dir / default_name), args.mode, audit_json=args.audit_json)


if __name__ == "__main__":
    main()
