"""Zero-dependency OpenAI-compatible HTTP server for Strata-Edu.

Endpoints (mirroring Strata's `serve_qwen38.py`):
- `GET  /health`               -> 200 JSON status
- `GET  /v1/telemetry`         -> 200 JSON full 3-tier cache / drive / session telemetry
- `POST /v1/chat/completions`  -> 200 OpenAI-compatible chat completion JSON
- `GET  /`                     -> 404 JSON (pure API mode)
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Tuple

from strata_edu.model.config import HybridMoEConfig
from strata_edu.runtime.engine import StrataEngine
from strata_edu.serve.tokenizer import ByteTokenizer


def create_http_server(
    engine: StrataEngine,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    tokenizer = engine.tokenizer

    class StrataHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep test output clean

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine": "strata-edu",
                        "device": str(engine.device),
                        "backend": engine.backend,
                    },
                )
                return
            if self.path == "/v1/telemetry":
                self._send_json(200, engine.telemetry())
                return
            self._send_json(404, {"error": "not_found", "path": self.path})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not_found", "path": self.path})
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            try:
                req = json.loads(body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"invalid_json: {exc}"})
                return

            messages = req.get("messages", [])
            if not messages:
                self._send_json(400, {"error": "messages must be non-empty"})
                return

            prompt_text = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
            prompt_tokens = tokenizer.encode(prompt_text, add_bos=True)
            max_tokens = int(req.get("max_tokens", 32))
            temperature = float(req.get("temperature", 0.0))
            use_spec = bool(req.get("use_spec", True))

            res = engine.generate(
                prompt_tokens=prompt_tokens,
                max_new_tokens=max_tokens,
                temperature=temperature,
                use_spec=use_spec,
            )
            text_out = tokenizer.decode(res.output_tokens)
            self._send_json(
                200,
                {
                    "id": f"chatcmpl-strata-edu-{int(time.time() * 1000)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": req.get("model", "strata-edu-hybrid-moe"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text_out},
                            "finish_reason": res.finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": len(prompt_tokens),
                        "completion_tokens": len(res.output_tokens),
                        "total_tokens": len(prompt_tokens) + len(res.output_tokens),
                        "reused_prefix_tokens": res.reused_prefix,
                    },
                    "strata_metrics": {
                        "prefill_ms": round(res.prefill_ms, 2),
                        "decode_ms": round(res.decode_ms, 2),
                        "decode_tps": round(res.decode_tps, 2),
                        "vram_hit_rate": round(res.vram_hit_rate, 4),
                        "draft_proposed": res.draft_proposed,
                        "draft_accepted": res.draft_accepted,
                    },
                },
            )

    return ThreadingHTTPServer((host, port), StrataHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Strata-Edu OpenAI-compatible HTTP server")
    parser.add_argument("--preset", choices=["tiny", "teaching", "demo_4090d"], default="teaching")
    parser.add_argument("--hf-moe", default=None, help="Path to HuggingFace Small-MoE directory (Qwen3-MoE/Qwen2-MoE/OLMoE)")
    parser.add_argument("--qwen38-gguf", default=None, help="Path to Qwen3.8-Flash-Next GGUF file (shard 1 or single file)")
    parser.add_argument("--pack-cache", default=None, help="Optional cached STRK expert pack path")
    parser.add_argument("--profile", default=None, help="Optional STRP expert routing profile path")
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", choices=["auto", "triton", "torch"], default="auto")
    parser.add_argument("--vram-slots", type=int, default=None)
    parser.add_argument("--ram-capacity", type=int, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    if args.hf_moe:
        engine = StrataEngine.from_hf_moe(
            args.hf_moe,
            pack_cache_path=args.pack_cache,
            profile_path=args.profile,
            vram_slots=args.vram_slots,
            ram_capacity=args.ram_capacity,
            max_seq_len=args.max_seq_len,
            device=args.device,
            backend=args.backend,
            verbose=True,
        )
    elif args.qwen38_gguf:
        engine = StrataEngine.from_qwen38_gguf(
            args.qwen38_gguf,
            pack_cache_path=args.pack_cache,
            profile_path=args.profile,
            vram_slots=args.vram_slots,
            ram_capacity=args.ram_capacity,
            max_seq_len=args.max_seq_len,
            device=args.device,
            backend=args.backend,
            verbose=True,
        )
    else:
        cfg = getattr(HybridMoEConfig, args.preset)()
        engine = StrataEngine.from_synthetic(
            cfg=cfg,
            vram_slots=args.vram_slots,
            ram_capacity=args.ram_capacity,
            profile_path=args.profile,
            device=args.device,
            backend=args.backend,
        )

    server = create_http_server(engine, host=args.host, port=args.port)
    print(
        f"[Strata-Edu] Listening on http://{args.host}:{args.port} "
        f"(arch={engine.cfg.arch_family}, device={engine.device}, backend={engine.backend})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()


if __name__ == "__main__":
    main()
