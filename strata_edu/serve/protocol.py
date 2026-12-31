"""Strata line-oriented stdio protocol server (READY / GEN / T / DONE / STOP / STATS / QUIT).

Mirrors Strata's `--serve` text protocol (`docs/LITE.md`):
- Startup emits: `READY proto=strata-edu/1 caps=stop,spec,stats`
- Commands:
    * `GEN <max_new> [temp=0.0] [spec=1] [draft=4] <tok1,tok2,...>`
        Emits `T <token_id>` per generated token, then:
        `DONE reason=<length|eos|stopped> produced=<n> reused=<r> prefill_ms=<ms> decode_ms=<ms> draft_prop=<p> draft_acc=<a> hit_rate=<h>`
    * `STOP`  -> cancels an in-flight `GEN` safely via `stop_event`
    * `RESET` -> resets session KV/GDN/PLE state, emits `OK`
    * `STATS` -> emits `STATS <json>`
    * `QUIT`  -> exits cleanly
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from typing import Callable, Dict, IO, List, Optional, Tuple

from strata_edu.model.config import HybridMoEConfig
from strata_edu.runtime.engine import StrataEngine


def parse_gen_command(line: str) -> Tuple[int, Dict[str, str], List[int]]:
    """Parse `GEN <max_new> [k=v ...] <tok1,tok2,...>`."""
    parts = line.strip().split()
    if len(parts) < 3 or parts[0] != "GEN":
        raise ValueError(f"Malformed GEN command: {line!r}")
    max_new = int(parts[1])
    opts: Dict[str, str] = {}
    tok_field: Optional[str] = None
    for field in parts[2:]:
        if "=" in field and tok_field is None:
            k, v = field.split("=", 1)
            opts[k] = v
        else:
            tok_field = field
            break
    if not tok_field:
        raise ValueError("Missing comma-separated token list in GEN command")
    tokens = [int(x) for x in tok_field.split(",") if x != ""]
    if not tokens:
        raise ValueError("Empty token list in GEN command")
    return max_new, opts, tokens


class LineProtocolServer:
    """Testable line-oriented Strata protocol handler supporting async STOP."""

    def __init__(self, engine: StrataEngine, out_stream: IO[str] = sys.stdout):
        self.engine = engine
        self.out = out_stream
        self._write_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

    def _emit(self, line: str) -> None:
        with self._write_lock:
            self.out.write(line + "\n")
            self.out.flush()

    def emit_ready(self) -> None:
        self._emit("READY proto=strata-edu/1 caps=stop,spec,stats,reset")

    def handle_line(self, raw_line: str) -> bool:
        """Process one protocol line. Returns False when QUIT is received."""
        line = raw_line.strip()
        if not line:
            return True
        cmd = line.split(None, 1)[0].upper()

        if cmd == "QUIT":
            self._stop_event.set()
            if self._worker is not None and self._worker.is_alive():
                self._worker.join(timeout=5.0)
            return False

        if cmd == "STOP":
            self._stop_event.set()
            return True

        if cmd == "RESET":
            if self._worker is not None and self._worker.is_alive():
                self._stop_event.set()
                self._worker.join(timeout=5.0)
            self.engine.reset_session()
            self._emit("OK")
            return True

        if cmd == "STATS":
            self._emit("STATS " + json.dumps(self.engine.telemetry(), ensure_ascii=False))
            return True

        if cmd == "GEN":
            if self._worker is not None and self._worker.is_alive():
                self._emit("ERR busy")
                return True
            try:
                max_new, opts, tokens = parse_gen_command(line)
            except Exception as exc:
                self._emit(f"ERR {exc}")
                return True

            temp = float(opts.get("temp", "0.0"))
            use_spec = opts.get("spec", "1") not in ("0", "false", "False")
            max_draft = int(opts.get("draft", "4"))
            reuse_prefix = opts.get("reuse", "1") not in ("0", "false", "False")

            self._stop_event.clear()
            self._worker = threading.Thread(
                target=self._run_gen,
                args=(tokens, max_new, temp, use_spec, max_draft, reuse_prefix),
                daemon=True,
            )
            self._worker.start()
            return True

        self._emit(f"ERR unknown_command:{cmd}")
        return True

    def _run_gen(
        self,
        tokens: List[int],
        max_new: int,
        temp: float,
        use_spec: bool,
        max_draft: int,
        reuse_prefix: bool,
    ) -> None:
        try:
            res = self.engine.generate(
                prompt_tokens=tokens,
                max_new_tokens=max_new,
                temperature=temp,
                use_spec=use_spec,
                max_draft=max_draft,
                reuse_prefix=reuse_prefix,
                stop_event=self._stop_event,
                on_token=lambda tok: self._emit(f"T {tok}"),
            )
            self._emit(
                f"DONE reason={res.finish_reason} produced={len(res.output_tokens)} "
                f"reused={res.reused_prefix} prefill_ms={res.prefill_ms:.2f} "
                f"decode_ms={res.decode_ms:.2f} draft_prop={res.draft_proposed} "
                f"draft_acc={res.draft_accepted} hit_rate={res.vram_hit_rate:.4f}"
            )
        except Exception as exc:
            self._emit(f"ERR {exc}")

    def wait_idle(self, timeout: float = 10.0) -> None:
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=timeout)

    def serve_forever(self, in_stream: IO[str] = sys.stdin) -> None:
        self.emit_ready()
        for line in in_stream:
            if not self.handle_line(line):
                break
        self.wait_idle()


def main() -> None:
    parser = argparse.ArgumentParser(description="Strata-Edu stdio line protocol server")
    parser.add_argument("--preset", choices=["tiny", "teaching", "demo_4090d"], default="teaching")
    parser.add_argument("--hf-moe", default=None, help="Path to HuggingFace Small-MoE directory")
    parser.add_argument("--qwen38-gguf", default=None, help="Path to Qwen3.8-Flash-Next GGUF file")
    parser.add_argument("--pack-cache", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", choices=["auto", "triton", "torch"], default="auto")
    parser.add_argument("--vram-slots", type=int, default=None)
    parser.add_argument("--ram-capacity", type=int, default=None)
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
    try:
        server = LineProtocolServer(engine)
        server.serve_forever()
    finally:
        engine.close()


if __name__ == "__main__":
    main()
