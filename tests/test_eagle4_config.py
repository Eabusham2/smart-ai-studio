"""Offline capability checks; the fixture is not an inference or speed benchmark."""
import json
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from core.eagle4_config import (
    DEFAULT_BASE_URL, DEFAULT_TARGET_MODEL as TARGET, DEFAULT_DRAFT_MODEL as DRAFT,
    Eagle4Config, load_eagle4_preferences, probe_eagle4, save_eagle4_preferences,
)


@contextmanager
def metadata_server(routes):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, self.headers.get("Authorization")))
            status, data = routes.get(self.path, (404, {}))
            self.send_response(status)
            if status == 302:
                self.send_header("Location", data)
            self.end_headers()
            if status != 302:
                self.wfile.write(data if isinstance(data, bytes) else json.dumps(data).encode())

        def log_message(self, *unused):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    worker.start()
    try:
        yield Eagle4Config(f"http://127.0.0.1:{server.server_port}/v1", TARGET, DRAFT), requests
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def endpoints():
    return {
        "/server_info": (200, {"speculative_algorithm": "EAGLE_HARNESS",
                               "model_path": TARGET, "speculative_draft_model_path": DRAFT}),
        "/model_info": (200, {"model_path": TARGET, "is_generation": True,
                              "served_model_name": "my-local-qwen"}),
    }


class Eagle4ConfigTests(unittest.TestCase):
    def test_origin_is_only_an_explicit_loopback_and_preserves_ipv6(self):
        cases = [
            ("http://localhost:30000/v1/", DEFAULT_BASE_URL),
            ("https://[::1]:8443/", "https://[::1]:8443"),
        ]
        for raw, expected in cases:
            self.assertEqual(Eagle4Config(raw, TARGET, DRAFT).base_url, expected)
        for raw in ("https://models.example", "http://0.0.0.0", "http://127.0.0.1:0",
                    "http://alice:token@127.0.0.1", "http://127.0.0.1/path",
                    "http://localhost#token", "http://localhost?token", "file:///etc/hosts"):
            with self.subTest(url=raw), self.assertRaises(ValueError):
                Eagle4Config(raw, TARGET, DRAFT)
        for target, draft in (("", DRAFT), (TARGET, ""), (TARGET, TARGET),
                              ("another/repository", DRAFT)):
            with self.subTest(target=target, draft=draft), self.assertRaises(ValueError):
                Eagle4Config(DEFAULT_BASE_URL, target, draft)

    def test_confirmed_runtime_reports_served_name_without_generating(self):
        with metadata_server(endpoints()) as (config, calls):
            status = probe_eagle4(config, api_key="local-token")
            self.assertTrue(status.available, status.reason)
            self.assertEqual(status.served_model, "my-local-qwen")
            self.assertEqual(calls, [("/server_info", "Bearer local-token"),
                                     ("/model_info", "Bearer local-token")])

    def test_generic_or_mismatched_backends_are_never_eagle4(self):
        for endpoint, changed in (
            ("/server_info", {"speculative_algorithm": "EAGLE3"}),
            ("/server_info", {"speculative_algorithm": None}),
            ("/server_info", {"speculative_algorithm_config": '{"draft_family":"eagle3"}'}),
            ("/server_info", {"speculative_algorithm_config": {"draft_family": "eagle"}}),
            ("/server_info", {"speculative_algorithm_config": '{"mode":"calibrate"}'}),
            ("/server_info", {"speculative_algorithm_config": "/host/private.json"}),
            ("/server_info", {"model_path": "different/repo"}),
            ("/server_info", {"speculative_draft_model_path": "different/draft"}),
            ("/server_info", {"speculative_draft_load_format": "dummy"}),
            ("/model_info", {"model_path": "updated/other-model"}),
            ("/model_info", {"load_format": "dummy"}),
            ("/model_info", {"is_generation": False}),
        ):
            routes = endpoints()
            routes[endpoint][1].update(changed)
            with self.subTest(changed=changed), metadata_server(routes) as (config, calls):
                self.assertFalse(probe_eagle4(config).available)
                self.assertTrue(all(p in ("/server_info", "/model_info") for p, _ in calls))
        with metadata_server({"/v1/models": (200, {"data": [{"id": TARGET}]})}) as (config, calls):
            self.assertFalse(probe_eagle4(config).available)
            self.assertEqual(len(calls), 1)

    def test_no_redirects_no_exposure_of_server_response(self):
        for response in ((302, "/unexpected"), (403, b'sensitive-server-body'),
                         (200, b'not JSON sensitive-server-body'), (200, b'x' * (1024 * 1024 + 1))):
            with self.subTest(status=response[0]), metadata_server({"/server_info": response}) as (config, calls):
                status = probe_eagle4(config)
                self.assertFalse(status.available)
                self.assertNotIn("sensitive-server-body", status.reason)
                self.assertEqual(calls, [("/server_info", None)])

    def test_save_and_reload_keep_all_prior_preferences_byte_identical(self):
        with tempfile.TemporaryDirectory() as folder:
            old = Path(folder, "app_preferences.json")
            old.write_text('{"old_setting": 12, "unrelated": true}')
            baseline = old.read_bytes()
            self.assertIsNone(load_eagle4_preferences(old))
            cfg = Eagle4Config(DEFAULT_BASE_URL, TARGET, DRAFT)
            save_eagle4_preferences(old, cfg)
            self.assertEqual(load_eagle4_preferences(old), cfg)
            with patch("core.eagle4_config.os.replace", side_effect=OSError("locked")):
                with self.assertRaises(OSError):
                    save_eagle4_preferences(old, Eagle4Config("http://[::1]:1432", TARGET, DRAFT))
            self.assertEqual(load_eagle4_preferences(old), cfg)
            self.assertEqual(old.read_bytes(), baseline)
            saved = old.with_name("eagle4_preferences.json")
            saved.write_bytes(b'{}')
            with self.assertRaises(ValueError):
                load_eagle4_preferences(old)
