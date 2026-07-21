from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import server as lanes


class FakeModel(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": "test-model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        size = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(size))
        assert payload["stream"] is True
        events = [
            {"choices": [{"delta": {"reasoning_content": "brief thought"}}]},
            {"choices": [{"delta": {"content": "LANE_"}}]},
            {"choices": [{"delta": {"content": "OK"}}]},
            {"choices": [], "usage": {"completion_tokens": 9}},
        ]
        body = "".join(f"data: {json.dumps(item)}\n\n" for item in events) + "data: [DONE]\n\n"
        encoded = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


class LanesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fake = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        cls.fake_thread = threading.Thread(target=cls.fake.serve_forever, daemon=True)
        cls.fake_thread.start()
        cls.temp = tempfile.TemporaryDirectory()
        registry = Path(cls.temp.name) / "models.json"
        registry.write_text(json.dumps({"models": {"test": {
            "model": "test-model", "base": f"http://127.0.0.1:{cls.fake.server_port}/v1",
            "nctx": 8192, "ts": 42,
        }}}))
        lanes.REGISTRY = registry
        lanes.ERI_URL = "http://127.0.0.1:1"
        cls.app = ThreadingHTTPServer(("127.0.0.1", 0), lanes.Handler)
        cls.app_thread = threading.Thread(target=cls.app.serve_forever, daemon=True)
        cls.app_thread.start()
        cls.base = f"http://127.0.0.1:{cls.app.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.app.shutdown()
        cls.fake.shutdown()
        cls.temp.cleanup()

    def test_registry_probe(self):
        with urllib.request.urlopen(self.base + "/api/models") as response:
            body = json.load(response)
        self.assertEqual(body["models"][0]["key"], "test")
        self.assertTrue(body["models"][0]["live"])

    def test_stream_preserves_reasoning_answer_usage_and_done(self):
        payload = {
            "request_id": "test-request", "mode": "model", "model": "test",
            "messages": [{"role": "user", "content": "Say LANE_OK"}],
            "max_tokens": 64, "temperature": 0.2,
        }
        request = urllib.request.Request(
            self.base + "/api/stream", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request) as response:
            text = response.read().decode()
        events = [json.loads(block[6:]) for block in text.strip().split("\n\n")]
        self.assertIn("brief thought", [e.get("content") for e in events])
        self.assertEqual("".join(e.get("content", "") for e in events if e.get("phase") == "answer"), "LANE_OK")
        self.assertIn(9, [e.get("completion_tokens") for e in events])
        self.assertEqual(events[-1]["type"], "done")

    def test_owner_approval_classifies_delete_and_external_post(self):
        self.assertEqual(lanes.approval_kind("bash", {"cmd": "rm /tmp/example"}), "DELETE")
        self.assertEqual(
            lanes.approval_kind("bash", {"cmd": "curl -X POST https://example.com -d hello"}),
            "POST",
        )
        self.assertEqual(lanes.approval_kind("web", {"action": "search", "query": "example"}), "")
        self.assertEqual(lanes.approval_kind("browser", {"action": "click", "target": "e12"}), "POST")

    def test_crew_room_send_and_tail(self):
        room = Path(self.temp.name) / "crew-room"
        lanes.CREW_ROOM_DIR = room
        lanes.CREW_ROOM_JL = room / "room.jsonl"
        lanes.CREW_ROOM_MD = room / "ROOM.md"
        lanes.CREW_ROOM_PRESENCE = room / "presence.json"
        payload = {"who": "human", "text": "ASK ALL · 2 lanes: hello crew", "lane": "ask-all"}
        request = urllib.request.Request(
            self.base + "/api/crew/send", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request) as response:
            body = json.load(response)
        self.assertTrue(body["ok"])
        self.assertEqual(body["message"]["who"], "human")
        with urllib.request.urlopen(self.base + "/api/crew/tail?n=5") as response:
            tail = json.load(response)
        self.assertTrue(any("ASK ALL" in (m.get("text") or "") for m in tail["messages"]))


if __name__ == "__main__":
    unittest.main()
