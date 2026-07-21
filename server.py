#!/usr/bin/env python3
"""Lanes — a thin concurrent chat cockpit for local OpenAI-compatible models.

Derived from 2Wild-Coding-Agent-Latency-Monitor (MIT).  This keeps the useful
streaming/cancellation mechanics but turns benchmark runs into independent,
persistent conversations backed by the owner's existing XAV model registry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REGISTRY = Path(os.environ.get("LANES_REGISTRY", "~/.config/xav-agent/models.json")).expanduser()
ACTIVE: dict[str, Any] = {}
ACTIVE_LOCK = threading.Lock()
AGENT_CWDS: dict[str, str] = {}
AGENT_LOCK = threading.Lock()
XAV_ROOT = Path(os.environ.get("LANES_XAV_ROOT", "~/code/xav")).expanduser()
LANES_SESSIONS = Path(os.environ.get("LANES_SESSIONS", "~/vault/runs/lanes/sessions")).expanduser()
# Shared community room (same files as ~/bin/crew-room) — visible in the Lanes dash.
CREW_ROOM_DIR = Path(os.environ.get("CREW_ROOM_DIR", "~/vault/crew-room")).expanduser()
CREW_ROOM_JL = CREW_ROOM_DIR / "room.jsonl"
CREW_ROOM_MD = CREW_ROOM_DIR / "ROOM.md"
CREW_ROOM_PRESENCE = CREW_ROOM_DIR / "presence.json"
CREW_LOCK = threading.Lock()
_CREW_WHO = re.compile(r"^[A-Za-z0-9_./:@-]{1,40}$")

# Lanes harness mode is deliberately XAV's minimum path: owner-open tools, no
# council/router/orchestrator/model-judge calls, and live model deltas.
os.environ.setdefault("XAV_OPEN", "1")
os.environ.setdefault("XAV_ENABLE_WEB", "1")
os.environ.setdefault("XAV_ALLOW_REMOTE", "1")
os.environ.setdefault("XAV_COUNCIL", "0")
os.environ.setdefault("XAV_COUNCIL_ENFORCE", "0")
os.environ.setdefault("XAV_ORCHESTRATE", "0")
os.environ.setdefault("XAV_AGENT_STREAM", "1")
os.environ.setdefault("LANES_OWNER_APPROVAL", "1")


_DELETE_ACTION = re.compile(
    r"(?:^|[\s;&|])(?:rm|rmdir|unlink|shred|srm|gomi)\b|"
    r"\bfind\b[^\n]*(?:-delete|-exec\s+rm\b)|"
    r"\bgit\s+clean\b|\brsync\b[^\n]*--delete|"
    r"\b(?:os\.(?:remove|unlink)|shutil\.rmtree)\s*\(",
    re.IGNORECASE,
)
_POST_ACTION = re.compile(
    r"\bgit\s+push\b|\bscp\b|\brsync\b[^\n]+\w+:|"
    r"\bgh\s+(?:pr|issue|release)\s+(?:create|comment|edit|upload)\b|"
    r"\bcurl\b[^\n]*(?:-X|--request)\s*(?:POST|PUT|PATCH|DELETE)\b|"
    r"\bcurl\b[^\n]*(?:--data(?:-raw|-binary|-urlencode)?|-d)\b",
    re.IGNORECASE,
)


def approval_kind(tool: str, args: dict[str, Any]) -> str:
    """Return the owner approval class for a potentially external/destructive call."""
    if os.environ.get("LANES_OWNER_APPROVAL", "1").lower() in {"0", "false", "off", "no"}:
        return ""
    command = str(args.get("cmd") or args.get("command") or "")
    if tool in {"bash", "bg"} and _DELETE_ACTION.search(command):
        return "DELETE"
    if tool in {"bash", "bg"} and _POST_ACTION.search(command):
        return "POST"
    if tool == "browser":
        action = str(args.get("action") or "").lower().replace("_", "-")
        # Filling is reversible; clicks, Enter, and uploads can submit externally.
        if action in {"click", "dblclick", "upload"}:
            return "POST"
        if action == "press" and str(args.get("key") or "").lower() in {"enter", "return"}:
            return "POST"
    return ""


def approval_token(kind: str, tool: str, args: dict[str, Any]) -> str:
    canonical = json.dumps({"tool": tool, "args": args}, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode()).hexdigest()[:10].upper()
    return f"APPROVE {kind} {digest}"


def load_registry() -> dict[str, dict[str, Any]]:
    try:
        raw = json.loads(REGISTRY.read_text(encoding="utf-8"))
        models = raw.get("models", raw) if isinstance(raw, dict) else {}
        return {str(k): v for k, v in models.items() if isinstance(v, dict)}
    except Exception:
        return {}


def completion_url(row: dict[str, Any]) -> str:
    base = str(row.get("base") or "").rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def models_url(row: dict[str, Any]) -> str:
    return completion_url(row).rsplit("/chat/completions", 1)[0] + "/models"


def endpoint_root(row: dict[str, Any]) -> str:
    return models_url(row).rsplit("/v1/models", 1)[0]


def probe_endpoint(row: dict[str, Any]) -> tuple[bool, bool, set[str]]:
    """Return (reachable, residency_is_authoritative, available model ids)."""
    try:
        with urllib.request.urlopen(endpoint_root(row) + "/api/status", timeout=0.42) as response:
            body = json.loads(response.read().decode("utf-8", "replace"))
        if isinstance(body.get("loaded_models"), list):
            return True, True, {str(model) for model in body["loaded_models"]}
    except Exception:
        pass
    try:
        with urllib.request.urlopen(models_url(row), timeout=0.55) as response:
            body = json.loads(response.read().decode("utf-8", "replace"))
        ids = {str(item.get("id") or "") for item in body.get("data", []) if isinstance(item, dict)}
        return response.status == 200, False, ids
    except Exception:
        return False, False, set()


def local_weights_present(row: dict[str, Any]) -> bool | None:
    """Return real local weight presence, following HF snapshot symlinks."""
    raw = str(row.get("path") or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    try:
        if path.is_file():
            return path.stat().st_size > 1_000_000
        if not path.is_dir():
            return False
        for suffix in ("*.safetensors", "*.gguf", "*.bin", "*.npz"):
            for candidate in path.rglob(suffix):
                try:
                    if candidate.is_file() and candidate.stat().st_size > 1_000_000:
                        return True
                except OSError:
                    continue
        return False
    except OSError:
        return False


def public_model(key: str, row: dict[str, Any], state: tuple[bool, bool, set[str]]) -> dict[str, Any]:
    reachable, residency_known, available = state
    expected = {str(row.get("model") or ""), *map(str, row.get("server_model_ids") or [])}
    # oMLX /v1/models is a disk catalog. When loaded_models is available it is
    # authoritative, including when empty. Generic servers fall back to their
    # advertised model IDs; an empty but healthy catalog means endpoint-ready.
    live = reachable and (bool(available & expected) if (residency_known or available) else True)
    note = str(row.get("desc") or row.get("note") or "")
    weights = local_weights_present(row)
    missing = "weights missing" in note.lower() or row.get("on_disk") is False or weights is False
    seat_state = "ready" if live else ("missing" if missing else "installed")
    return {
        "key": key,
        "model": str(row.get("model") or key),
        "live": live,
        "state": seat_state,
        "nctx": int(row.get("nctx") or row.get("context_window") or 0),
        "expected_tps": float(row.get("ts") or 0),
        "note": note,
        "adapter": str(row.get("adapter") or "openai"),
    }


def public_models() -> list[dict[str, Any]]:
    # `eri` is a harness/profile alias for Gemma, not a distinct model. Harnesses
    # belong in the lane mode selector; exposing the alias here double-counts the
    # same weights and confuses residency truth.
    rows = [
        (key, row) for key, row in load_registry().items()
        if key != "eri" and row.get("base") and row.get("model")
    ]
    representatives: dict[str, dict[str, Any]] = {}
    for _key, row in rows:
        representatives.setdefault(endpoint_root(row), row)
    roots = list(representatives)
    with ThreadPoolExecutor(max_workers=min(12, max(1, len(roots)))) as pool:
        states = dict(zip(roots, pool.map(lambda root: probe_endpoint(representatives[root]), roots)))
    result = [public_model(key, row, states[endpoint_root(row)]) for key, row in rows]
    result.sort(key=lambda item: (not item["live"], item["key"]))
    return result


def harness_live() -> bool:
    return (XAV_ROOT / "xav" / "loop.py").is_file() and (XAV_ROOT / "xav" / "tools.py").is_file()


def safe_messages(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, list):
        return []
    output = []
    for item in value[-80:]:
        if not isinstance(item, dict) or item.get("role") not in {"system", "user", "assistant"}:
            continue
        output.append({"role": str(item["role"]), "content": str(item.get("content") or "")[:120_000]})
    return output


def read_json(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    size = min(int(handler.headers.get("Content-Length", "0") or 0), 4_000_000)
    value = json.loads(handler.rfile.read(size).decode("utf-8", "replace") or "{}")
    return value if isinstance(value, dict) else {}


def register(request_id: str, response: Any) -> None:
    with ACTIVE_LOCK:
        ACTIVE[request_id] = response


def unregister(request_id: str) -> None:
    with ACTIVE_LOCK:
        ACTIVE.pop(request_id, None)


def stop_request(request_id: str) -> bool:
    with ACTIVE_LOCK:
        response = ACTIVE.pop(request_id, None)
    if response is None:
        return False
    try:
        response.close()
    except Exception:
        pass
    return True


def stop_all_requests() -> int:
    """Cancel every in-flight upstream stream. Returns how many were closed."""
    with ACTIVE_LOCK:
        items = list(ACTIVE.items())
        ACTIVE.clear()
    n = 0
    for _rid, response in items:
        try:
            response.close()
            n += 1
        except Exception:
            pass
    return n


class AgentCancel:
    def __init__(self, session: Any):
        self.session = session

    def close(self) -> None:
        self.session.cancel_requested = True


def _crew_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def ensure_crew_room() -> None:
    CREW_ROOM_DIR.mkdir(parents=True, exist_ok=True)
    if not CREW_ROOM_JL.exists():
        CREW_ROOM_JL.write_text("", encoding="utf-8")
    if not CREW_ROOM_MD.exists():
        CREW_ROOM_MD.write_text(
            "# Crew Room — community chat (Lanes + crew-room CLI share this file)\n\n---\n\n",
            encoding="utf-8",
        )
    if not CREW_ROOM_PRESENCE.exists():
        CREW_ROOM_PRESENCE.write_text("{}\n", encoding="utf-8")


def _crew_sanitize_who(who: str) -> str:
    who = (who or "anon").strip().lower().replace(" ", "-")
    if not _CREW_WHO.match(who):
        who = re.sub(r"[^A-Za-z0-9_./:@-]", "-", who)[:40] or "anon"
    return who


def crew_append(who: str, text: str, lane: str = "general", via: str = "lanes") -> dict[str, Any]:
    ensure_crew_room()
    who = _crew_sanitize_who(who)
    text = (text or "").strip()
    if not text:
        raise ValueError("empty text")
    if len(text) > 8000:
        text = text[:8000] + "…"
    lane = _crew_sanitize_who(lane or "general")
    msg = {
        "id": f"{_crew_iso()}-{who}-{uuid.uuid4().hex[:6]}",
        "ts": _crew_iso(),
        "who": who,
        "lane": lane,
        "via": via,
        "text": text,
    }
    md_line = f"**[{msg['ts']}] {who}**" + (f" `{lane}`" if lane != "general" else "") + f": {text}"
    with CREW_LOCK:
        with CREW_ROOM_JL.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(msg, ensure_ascii=False) + "\n")
        with CREW_ROOM_MD.open("a", encoding="utf-8") as handle:
            handle.write(md_line + "\n\n")
        try:
            presence = json.loads(CREW_ROOM_PRESENCE.read_text(encoding="utf-8") or "{}")
        except Exception:
            presence = {}
        presence[who] = {"at": msg["ts"], "lane": lane, "via": via}
        CREW_ROOM_PRESENCE.write_text(json.dumps(presence, indent=2) + "\n", encoding="utf-8")
    return msg


def crew_tail(n: int = 50) -> list[dict[str, Any]]:
    ensure_crew_room()
    n = max(1, min(int(n), 500))
    out: list[dict[str, Any]] = []
    for line in CREW_ROOM_JL.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]:
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def crew_since(after_id: str, limit: int = 200) -> list[dict[str, Any]]:
    ensure_crew_room()
    msgs: list[dict[str, Any]] = []
    for line in CREW_ROOM_JL.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            msgs.append(json.loads(line))
        except Exception:
            continue
    if not after_id:
        return msgs[-limit:]
    idx = next((i for i, m in enumerate(msgs) if m.get("id") == after_id), -1)
    if idx < 0:
        return msgs[-limit:]
    return msgs[idx + 1 : idx + 1 + limit]


def crew_who() -> dict[str, Any]:
    ensure_crew_room()
    try:
        return json.loads(CREW_ROOM_PRESENCE.read_text(encoding="utf-8") or "{}")
    except Exception:
        return {}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        if os.environ.get("LANES_LOG"):
            super().log_message(format, *args)

    def send_bytes(self, code: int, content_type: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, code: int, value: Any) -> None:
        self.send_bytes(code, "application/json; charset=utf-8", json.dumps(value).encode())

    def emit(self, value: Any) -> None:
        self.wfile.write(("data: " + json.dumps(value, ensure_ascii=False) + "\n\n").encode())
        self.wfile.flush()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        if path in {"/", "/index.html"}:
            self.send_bytes(200, "text/html; charset=utf-8", (HERE / "index.html").read_bytes())
        elif path == "/api/models":
            self.send_json(200, {
                "models": public_models(), "harness_live": harness_live(),
                "registry": str(REGISTRY),
            })
        elif path == "/api/health":
            self.send_json(200, {"ok": True, "active": len(ACTIVE), "crew_room": str(CREW_ROOM_DIR)})
        elif path == "/api/crew/tail":
            n = int((qs.get("n") or ["50"])[0])
            self.send_json(200, {"messages": crew_tail(n), "dir": str(CREW_ROOM_DIR)})
        elif path == "/api/crew/since":
            mid = (qs.get("id") or [""])[0]
            self.send_json(200, {"messages": crew_since(mid)})
        elif path == "/api/crew/who":
            self.send_json(200, {"presence": crew_who()})
        else:
            self.send_bytes(404, "text/plain; charset=utf-8", b"not found")

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        try:
            payload = read_json(self)
            if path == "/api/stream":
                self.stream_turn(payload)
            elif path == "/api/stop":
                request_id = str(payload.get("request_id") or "")
                self.send_json(200, {"ok": True, "stopped": stop_request(request_id)})
            elif path == "/api/stop-all":
                self.send_json(200, {"ok": True, "stopped": stop_all_requests()})
            elif path == "/api/model-action":
                self.model_action(payload)
            elif path == "/api/crew/send":
                msg = crew_append(
                    str(payload.get("who") or "anon"),
                    str(payload.get("text") or ""),
                    str(payload.get("lane") or "general"),
                    str(payload.get("via") or "lanes"),
                )
                self.send_json(200, {"ok": True, "message": msg})
            else:
                self.send_bytes(404, "text/plain; charset=utf-8", b"not found")
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            self.send_json(400, {"error": str(exc)[:500]})

    def start_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "close")
        self.end_headers()

    def model_action(self, payload: dict[str, Any]) -> None:
        key = str(payload.get("model") or "").strip()
        action = str(payload.get("action") or "").strip().lower()
        registry = load_registry()
        if key == "eri" or key not in registry:
            raise ValueError(f"unknown model: {key}")
        if action not in {"load", "unload"}:
            raise ValueError("action must be load or unload")
        try:
            result = subprocess.run(
                ["xav", action, key], text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, timeout=900, env=os.environ.copy(),
            )
            output = (result.stdout or "").strip()
            self.send_json(200 if result.returncode == 0 else 409, {
                "ok": result.returncode == 0, "model": key,
                "action": action, "output": output[-6000:],
            })
        except subprocess.TimeoutExpired:
            self.send_json(504, {"ok": False, "model": key, "action": action, "error": "model action timed out"})

    def stream_turn(self, payload: dict[str, Any]) -> None:
        request_id = str(payload.get("request_id") or uuid.uuid4().hex)
        model_key = str(payload.get("model") or "")
        mode = str(payload.get("mode") or "model")
        messages = safe_messages(payload.get("messages"))
        if not messages:
            raise ValueError("messages are required")
        self.start_sse()
        self.emit({"type": "start", "request_id": request_id, "server_time": time.time()})
        if mode in {"harness", "eri"}:  # `eri` accepts old browser state
            self.stream_harness(request_id, model_key, messages, payload)
        else:
            self.stream_model(request_id, model_key, messages, payload)

    def stream_harness(self, request_id: str, model_key: str, messages: list[dict[str, str]], payload: dict[str, Any]) -> None:
        events: queue.Queue[Any] = queue.Queue()
        done = object()

        def worker() -> None:
            bus = None
            session = None
            try:
                if str(XAV_ROOT) not in sys.path:
                    sys.path.insert(0, str(XAV_ROOT))
                from xav.config import Config
                from xav.events import EventBus
                from xav.loop import agent_turn
                from xav.prompts import build_system
                from xav.session import Session
                from xav.tools import ToolRegistry

                class LanesToolRegistry(ToolRegistry):
                    """Owner-open tools with explicit delete/post approval boundaries."""

                    def run(self, name: str, args: dict) -> str:
                        kind = approval_kind(name, args)
                        if kind:
                            token = approval_token(kind, name, args)
                            latest_user = next(
                                (
                                    str(message.get("content") or "")
                                    for message in reversed(self.sess.messages)
                                    if message.get("role") == "user"
                                ),
                                "",
                            )
                            if token not in latest_user.upper():
                                return (
                                    f"OWNER APPROVAL REQUIRED ({kind}). Action was not run. "
                                    f"Ask the owner to reply exactly: {token}"
                                )
                        return super().run(name, args)

                sid = "lanes-" + uuid.uuid4().hex[:12]
                LANES_SESSIONS.mkdir(parents=True, exist_ok=True)
                bus = EventBus(sid, str(LANES_SESSIONS / f"{sid}.jsonl"))
                bus.subscribe(events.put)
                cfg = Config.from_env(model_key)
                cfg.stream = True
                cfg.want_tokens = max(256, min(int(payload.get("max_tokens") or 2048), 16_384))
                lane_id = str(payload.get("lane_id") or request_id)
                with AGENT_LOCK:
                    cwd = AGENT_CWDS.get(lane_id) or os.getcwd()
                session = Session(cfg, bus, session_id=sid, cwd=cwd)
                system = build_system(
                    cfg.persona, cfg.active_key, carbon=cfg.carbon,
                    context_window=int(cfg.slot_nctx or cfg.nctx or 0),
                )
                system += (
                    "\n\n=== LANES THIN OPEN HARNESS ===\n"
                    "Owner-open mode is active. Use the full XAV tool surface and do the task. "
                    "No council, judge, router, or extra model call is in this path. "
                    "Deleting data and posting, pushing, uploading, sending, or submitting "
                    "externally require the owner's exact approval token. Never evade that gate."
                )
                session.messages = [{"role": "system", "content": system}, *messages]
                register(request_id, AgentCancel(session))
                final = agent_turn(session, LanesToolRegistry(session))
                with AGENT_LOCK:
                    AGENT_CWDS[lane_id] = session.cwd
                events.put(("final", final))
            except Exception as exc:
                events.put(("error", str(exc)))
            finally:
                unregister(request_id)
                if bus is not None:
                    bus.close()
                events.put(done)

        threading.Thread(target=worker, daemon=True).start()
        emitted = False
        trace: list[dict[str, Any]] = []
        try:
            while True:
                event = events.get()
                if event is done:
                    break
                if isinstance(event, tuple):
                    kind, value = event
                    if kind == "error":
                        self.emit({"type": "error", "error": str(value)[:1000]})
                    elif kind == "final" and value and not emitted:
                        self.emit({"type": "delta", "content": str(value), "phase": "answer"})
                        emitted = True
                    continue
                kind = event.type
                data = event.data or {}
                if kind == "model.delta" and data.get("text"):
                    self.emit({"type": "delta", "content": str(data["text"]), "phase": "answer"})
                    emitted = True
                elif kind == "model.usage":
                    self.emit({
                        "type": "usage", "completion_tokens": data.get("completion_tokens"),
                        "reported_tps": data.get("t_s"), "prompt_tokens": data.get("prompt_tokens"),
                    })
                elif kind == "tool.call.started":
                    trace.append({"type": "tool", "status": "running", "name": data.get("name"), "args": data.get("args")})
                    self.emit({"type": "tool", "status": "running", "name": data.get("name")})
                elif kind == "tool.result":
                    trace.append({"type": "tool", "status": "done", "name": data.get("name"), "result": str(data.get("result") or "")[:3000]})
                    self.emit({"type": "tool", "status": "done", "name": data.get("name")})
                elif kind == "error":
                    trace.append({"type": "error", "error": data})
            if trace:
                self.emit({"type": "trace", "trace": trace})
            self.emit({"type": "done"})
        except (BrokenPipeError, ConnectionResetError):
            stop_request(request_id)

    def stream_model(self, request_id: str, model_key: str, messages: list[dict[str, str]], payload: dict[str, Any]) -> None:
        row = load_registry().get(model_key)
        if not isinstance(row, dict):
            self.emit({"type": "error", "error": f"unknown model: {model_key}"})
            return
        upstream: dict[str, Any] = {
            "model": row.get("model"),
            "messages": messages,
            "max_tokens": max(1, min(int(payload.get("max_tokens") or 1024), 16_384)),
            "temperature": max(0.0, min(float(payload.get("temperature") or 0.2), 2.0)),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if payload.get("thinking"):
            kwargs: dict[str, Any] = {"enable_thinking": True}
            model_name = str(row.get("model") or "").lower()
            if "minimax" in model_name or "m3" in model_name:
                kwargs["thinking_mode"] = "enabled"
            upstream["chat_template_kwargs"] = kwargs
        request = urllib.request.Request(
            completion_url(row), data=json.dumps(upstream).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        response = None
        try:
            response = urllib.request.urlopen(request, timeout=1800)
            register(request_id, response)
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    item = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if item.get("error"):
                    raise RuntimeError(str(item["error"]))
                choice = (item.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                thinking = delta.get("reasoning_content") or delta.get("reasoning") or ""
                content = delta.get("content") or ""
                if thinking:
                    self.emit({"type": "delta", "content": thinking, "phase": "thinking"})
                if content:
                    self.emit({"type": "delta", "content": content, "phase": "answer"})
                usage = item.get("usage") or {}
                if usage.get("completion_tokens") is not None:
                    self.emit({"type": "usage", "completion_tokens": usage["completion_tokens"]})
            self.emit({"type": "done"})
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:1000]
            self.emit({"type": "error", "error": f"model HTTP {exc.code}: {detail}"})
        except Exception as exc:
            self.emit({"type": "error", "error": str(exc)[:500]})
        finally:
            unregister(request_id)
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Thin concurrent chat cockpit")
    parser.add_argument("--host", default=os.environ.get("LANES_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("LANES_PORT", "7901")))
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Lanes on http://{args.host}:{args.port}/  registry={REGISTRY}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
