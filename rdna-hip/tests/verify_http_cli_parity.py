"""Official Parity End-to-End Verification for rdna_cosyvoice.exe (CLI + OpenAI/AiTable HTTP Server)."""
import http.client
import io
import json
import os
import pathlib
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import wave


def main():
    root = pathlib.Path(__file__).resolve().parent.parent
    exe = os.environ.get("RDNA_CV3_EXE", str(root / "out" / "rdna_cosyvoice.exe"))
    model = os.environ.get("RDNA_CV3_MODEL", str(root / "models" / "CosyVoice3_RDNA_Q8I.rcv3"))
    ref = os.environ.get("RDNA_CV3_PROMPT", "")
    if not ref or not os.path.isfile(ref):
        raise SystemExit("Set RDNA_CV3_PROMPT=/path/to/voice_ref.gguf before running this test.")
    ov = os.environ.get("RDNA_CV3_OVERLAY", "")
    asmr = os.environ.get("RDNA_CV3_ASMR", "")
    voice_name = "mira"
    cli_w = os.path.join(tempfile.gettempdir(), f"_rdna_cv3_cli_parity_{os.getpid()}.wav")

    env = os.environ.copy()
    extra_paths = [p for p in [os.environ.get("RDNA_CV3_DLL_DIR", ""), os.path.join(os.environ.get("ROCM_SDK_DEVEL", os.environ.get("HIP_PATH", "")), "bin") if os.environ.get("ROCM_SDK_DEVEL") or os.environ.get("HIP_PATH") else ""] if p and os.path.isdir(p)]
    if extra_paths:
        env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    if asmr and os.path.isfile(asmr):
        env["AITABLE_COSY_ASMR_F32"] = asmr

    # 1. Test CLI One-Shot Mode (cosyvoice-cli.exe parity)
    r = subprocess.run(
        [
            exe, "--model", model, "--prompt-speech", ref,
            "--text", "你好，這是獨立執行檔的命令列測試。",
            "--speed", "1.0", "--seed", "12345", "--output", cli_w,
        ],
        capture_output=True, text=True, encoding="utf-8", env=env,
    )
    assert r.returncode == 0, f"CLI failed: {r.stderr}"
    with wave.open(cli_w, "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 24000
        nfr = wf.getnframes()
        assert nfr > 24000, f"CLI WAV too short: {nfr}"
    os.remove(cli_w)
    print(f"[PASS] CLI one-shot synthesis | {nfr / 24000:.2f}s valid 24kHz mono PCM16 WAV")

    # 2. Launch Server with EXACT AiTable command-line flags (incl. --voice-adapter & compatibility flags!)
    port = 19881
    proc = subprocess.Popen(
        [
            exe, "--api", "--model", model,
            *(("--voice-adapter", ov, "--voice-adapter-scale", "1.0") if (ov and os.path.isfile(ov)) else ()),
            "--served-model-name", "cosyvoice3-2512",
            "--voice-prompt", f"{voice_name}={ref}",
            "--inference-buffer-policy", "balanced", "--backend", "vulkan0",
            "--host", "127.0.0.1", "--port", str(port),
            "--llm-kv-cache-type", "f16", "--chunk-tokens", "125", "--stream",
            "--strict-seed", "1", "--api-key", "test-secret-key",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env,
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
        assert hz["status"] == "ok" and hz["model"] == "cosyvoice3-2512"
        assert voice_name in hz["voices"] and hz["voice_adapter_loaded"] is True
        assert hz["asmr_lora_protocol"] == 1 and hz["aitable_debug_policy"] == 1
        print(
            f"[PASS] GET /healthz | model={hz['model']} voices={hz['voices']} "
            f"overlay={hz['voice_adapter_loaded']} quant={hz['quant_mode']} gpu={hz['gpu']}"
        )

        # 3. Bearer auth check (401 without key, 200 with key)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2)
            raise AssertionError("Expected 401")
        except urllib.error.HTTPError as e:
            assert e.code == 401 and json.loads(e.read())["error"]["code"] == "invalid_api_key"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/models",
            headers={"Authorization": "Bearer test-secret-key"},
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            ml = json.load(resp)
            assert ml["object"] == "list" and ml["data"][0]["id"] == "cosyvoice3-2512"
        print("[PASS] GET /v1/models + Bearer Auth 401/200")

        # 4. Strict RFC 7230 Chunked Streaming WAV + Progress Trace + AiTable Debug Headers!
        trace_tok = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        payload = json.dumps({
            "model": "cosyvoice3-2512",
            "voice": voice_name,
            "input": "你好，歡迎回來。今天過得還好嗎？",
            "response_format": "wav",
            "stream": True,
            "seed": 12345,
            "speed": 1.0,
        }).encode("utf-8")
        conn.request(
            "POST", "/v1/audio/speech", body=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer test-secret-key",
                "X-AiTable-Debug-Level": "2",
                "X-AiTable-Trace": trace_tok,
            },
        )
        resp = conn.getresponse()
        assert resp.status == 200
        assert resp.getheader("Transfer-Encoding", "").lower() == "chunked"
        assert resp.getheader("X-AiTable-Debug-Protocol") == "1"
        assert resp.getheader("X-AiTable-Trace") == trace_tok
        data = resp.read()
        conn.close()
        assert len(data) > 44 + 24000 * 2
        assert data[:4] == b"RIFF" and data[8:12] == b"WAVE" and data[36:40] == b"data"
        data_sz = struct.unpack("<I", data[40:44])[0]
        assert data_sz == 0x7FFFFFFF, f"Expected streaming WAV 0x7FFFFFFF, got {hex(data_sz)}"
        print(
            f"[PASS] POST /v1/audio/speech (stream chunked WAV) | "
            f"bytes={len(data)} ({(len(data) - 44) / 48000:.2f}s) | streaming_hdr=0x7FFFFFFF"
        )

        # 5. GET /aitable/progress/<32hex>
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/aitable/progress/{trace_tok}", timeout=2) as resp:
            pg = json.load(resp)
            assert pg["schema"] == "aitable.cosy_progress@1" and pg["request_token"] == trace_tok and pg["active"] is False
        print(f"[PASS] GET /aitable/progress/<trace> | schema={pg['schema']} accepted={pg['accepted']}")

        # 6. Dynamic ASMR LoRA guard (400 mismatch -> 200 enabled -> 200 disabled!)
        def post_speech(obj):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/audio/speech",
                data=json.dumps(obj).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer test-secret-key"},
            )
            return urllib.request.urlopen(req, timeout=60)

        try:
            post_speech({
                "model": "cosyvoice3-2512", "voice": voice_name, "input": "晚安。",
                "response_format": "wav", "stream": False, "asmr_adapter": True, "instructions": "wrong prompt",
            })
            raise AssertionError("Expected 400 adapter_prompt_mismatch")
        except urllib.error.HTTPError as e:
            assert e.code == 400 and json.loads(e.read())["error"]["code"] == "adapter_prompt_mismatch"

        with post_speech({
            "model": "cosyvoice3-2512", "voice": voice_name, "input": "晚安，早點休息喔。",
            "response_format": "wav", "stream": False, "asmr_adapter": True,
            "instructions": "Please say a sentence in a very soft voice.", "seed": 12345,
        }) as resp:
            assert resp.headers["X-AiTable-LoRA-State"] == "enabled"
            wav_bytes = resp.read()
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                assert wf.getnframes() > 12000

        with post_speech({
            "model": "cosyvoice3-2512", "voice": voice_name, "input": "早安！",
            "response_format": "wav", "stream": False, "asmr_adapter": False, "seed": 12345,
        }) as resp:
            assert resp.headers["X-AiTable-LoRA-State"] == "disabled"
            wav_bytes2 = resp.read()
            with wave.open(io.BytesIO(wav_bytes2), "rb") as wf:
                assert wf.getnframes() > 12000
        print("[PASS] Dynamic ASMR LoRA HTTP toggle | guard=400 -> enabled=200 -> disabled=200 (exact headers + valid WAVs)")

        # 7. Error validation (400 invalid_voice, 400 model_not_found, 400 unsupported_format, 400 invalid_value)
        for bad_obj, exp_code in [
            ({"model": "wrong", "voice": voice_name, "input": "hi"}, "model_not_found"),
            ({"model": "cosyvoice3-2512", "voice": "unknown", "input": "hi"}, "invalid_voice"),
            ({"model": "cosyvoice3-2512", "voice": voice_name, "input": "hi", "response_format": "mp3"}, "unsupported_format"),
            ({"model": "cosyvoice3-2512", "voice": voice_name, "input": "hi", "response_format": "bogus_fmt"}, "invalid_value"),
        ]:
            try:
                post_speech(bad_obj)
                raise AssertionError(f"Expected 400 {exp_code}")
            except urllib.error.HTTPError as e:
                err = json.loads(e.read())["error"]["code"]
                assert e.code == 400 and err == exp_code, f"Got {e.code} {err}"
        print("[PASS] OpenAI Error JSON parity | model_not_found / invalid_voice / unsupported_format / invalid_value")

        # 8. Raw PCM format check
        with post_speech({
            "model": "cosyvoice3-2512", "voice": voice_name, "input": "你好。",
            "response_format": "pcm", "stream": False, "seed": 12345,
        }) as resp:
            pcm_bytes = resp.read()
            assert len(pcm_bytes) > 12000 and len(pcm_bytes) % 2 == 0 and pcm_bytes[:4] != b"RIFF"
        print(f"[PASS] POST /v1/audio/speech (raw PCM16) | bytes={len(pcm_bytes)}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    print("=== ALL HTTP SERVER & CLI OFFICIAL PARITY TESTS PASSED ===")


if __name__ == "__main__":
    main()
