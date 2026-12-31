"""Tests for Strata line protocol (READY/GEN/T/DONE/STOP/STATS) and OpenAI HTTP server."""

import io
import json
import threading
import urllib.error
import urllib.request

from strata_edu.model.config import HybridMoEConfig
from strata_edu.runtime.engine import StrataEngine
from strata_edu.serve.http_server import create_http_server
from strata_edu.serve.protocol import LineProtocolServer


def test_line_protocol_server_lifecycle():
    cfg = HybridMoEConfig.tiny()
    engine = StrataEngine.from_synthetic(cfg=cfg, vram_slots=8, device="cpu", backend="torch", seed=11)
    out = io.StringIO()
    srv = LineProtocolServer(engine, out_stream=out)

    srv.emit_ready()
    assert srv.handle_line("GEN 5 temp=0.0 spec=1 10,11,12,13") is True
    srv.wait_idle()
    assert srv.handle_line("STATS") is True
    assert srv.handle_line("RESET") is True
    assert srv.handle_line("BADCMD") is True
    assert srv.handle_line("QUIT") is False

    lines = [ln for ln in out.getvalue().splitlines() if ln.strip()]
    assert lines[0].startswith("READY ")
    t_lines = [ln for ln in lines if ln.startswith("T ")]
    done_lines = [ln for ln in lines if ln.startswith("DONE ")]
    stats_lines = [ln for ln in lines if ln.startswith("STATS ")]
    assert len(t_lines) == 5
    assert len(done_lines) == 1 and "produced=5" in done_lines[0]
    assert len(stats_lines) == 1
    telemetry = json.loads(stats_lines[0][len("STATS ") :])
    assert telemetry["requests_completed"] == 1
    assert "OK" in lines
    assert any(ln.startswith("ERR unknown_command:BADCMD") for ln in lines)
    engine.close()


def test_openai_http_server_endpoints():
    cfg = HybridMoEConfig.tiny()
    engine = StrataEngine.from_synthetic(cfg=cfg, vram_slots=8, device="cpu", backend="torch", seed=19)
    httpd = create_http_server(engine, host="127.0.0.1", port=0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        # GET /health -> 200
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "ok"

        # GET / -> 404 JSON
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5)
            assert False, "Expected 404 on /"
        except urllib.error.HTTPError as err:
            assert err.code == 404

        # POST /v1/chat/completions -> 200 OpenAI schema
        payload = json.dumps(
            {
                "model": "strata-edu-tiny",
                "messages": [{"role": "user", "content": "Hello Strata!"}],
                "max_tokens": 8,
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
            assert body["object"] == "chat.completion"
            assert body["usage"]["completion_tokens"] == 8
            assert "vram_hit_rate" in body["strata_metrics"]

        # GET /v1/telemetry -> 200
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/telemetry", timeout=5) as resp:
            assert resp.status == 200
            tel = json.loads(resp.read().decode("utf-8"))
            assert tel["requests_completed"] == 1
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
        engine.close()
