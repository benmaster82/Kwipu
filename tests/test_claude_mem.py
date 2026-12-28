from __future__ import annotations

import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest import mock

import kwipu_claude_mem as cm


class _MockWorkerState:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.routes: dict[str, Any] = {}
        self.raw_routes: dict[str, tuple[int, dict[str, str], bytes]] = {}


class _MockWorkerHandler(BaseHTTPRequestHandler):
    state: _MockWorkerState

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _record(self, method: str) -> bytes | None:
        length = int(self.headers.get("Content-Length") or "0")
        raw_body = self.rfile.read(length) if length > 0 else b""
        self.state.requests.append(
            {
                "method": method,
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": raw_body.decode("utf-8", errors="replace"),
            }
        )
        return raw_body

    def _dispatch(self, method: str) -> None:
        self._record(method)
        base_path = self.path.split("?", 1)[0]
        if base_path in self.state.raw_routes:
            status, hdrs, payload = self.state.raw_routes[base_path]
            self.send_response(status)
            for k, v in hdrs.items():
                self.send_header(k, v)
            self.end_headers()
            if payload:
                self.wfile.write(payload)
            return

        handler = self.state.routes.get(base_path)
        if handler is None:
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":"not_found"}')
            return

        status, body_obj = handler(self.path, self.state.requests[-1])
        encoded = json.dumps(body_obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")


class ClaudeMemReadOnlyBridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.state = _MockWorkerState()

        class _BoundHandler(_MockWorkerHandler):
            state = self.state

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _BoundHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.worker_url = f"http://{host}:{port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _client(self, **overrides: Any) -> cm.ClaudeMemClient:
        cfg = cm.ClaudeMemConfig(
            enabled=True,
            worker_url=self.worker_url,
            project="kwipu-test",
            token="tok-secret-123",
            **overrides,
        )
        return cm.ClaudeMemClient(cfg)

    def test_module_is_strictly_read_only_without_hosted_presets(self) -> None:
        self.assertFalse(hasattr(cm.ClaudeMemClient, "save"))
        self.assertFalse(hasattr(cm, "record_query_note"))
        self.assertFalse(hasattr(cm.ClaudeMemConfig(), "allow_save"))
        self.assertFalse(hasattr(cm, "PINNED_HTTP_MCP_SPEC"))
        self.assertFalse(hasattr(cm, "get_claude_mem_mcp_presets"))
        self.assertFalse(hasattr(cm, "build_claude_code_mcp_entry"))

    def test_disabled_by_default_makes_zero_network_calls(self) -> None:
        cfg = cm.resolve_kwipu_claude_mem_config(env={})
        self.assertFalse(cfg.enabled)
        self.assertFalse(cfg.allow_remote)

        cfg.worker_url = self.worker_url
        cfg.project = "kwipu-test"
        client = cm.ClaudeMemClient(cfg)

        with mock.patch(
            "kwipu_claude_mem.urllib.request.build_opener",
            side_effect=AssertionError("disabled mode must never open network connections"),
        ):
            self.assertEqual(client.health(), {"ok": False, "disabled": True, "offline": False})
            search_res = client.search("anything")
            self.assertFalse(search_res["ok"])
            self.assertTrue(search_res["disabled"])
            sem_res = client.semantic_context("query long enough for semantic")
            self.assertFalse(sem_res["ok"])
            self.assertTrue(sem_res["disabled"])
            tl_res = client.timeline(anchor=1)
            self.assertFalse(tl_res["ok"])
            self.assertTrue(tl_res["disabled"])
            batch_res = client.observations_batch([1])
            self.assertFalse(batch_res["ok"])
            self.assertTrue(batch_res["disabled"])
            recall_res = cm.recall_vault_context("query long enough for semantic", config=cfg, include_timeline=True)
            self.assertFalse(recall_res["ok"])
            self.assertTrue(recall_res["disabled"])
        self.assertEqual(self.state.requests, [])

    def test_health_sends_no_auth_headers_and_clean_user_agent(self) -> None:
        self.state.routes["/api/health"] = lambda _p, _r: (200, {"status": "ok"})
        res = self._client().health()
        self.assertTrue(res["ok"])
        req = self.state.requests[-1]
        self.assertEqual(req["headers"].get("user-agent"), "claude-mem-kwipu/0.1.0")
        self.assertNotIn("x-claude-mem-token", req["headers"])
        self.assertNotIn("authorization", req["headers"])
        for forbidden in ("origin", "referer", "sec-fetch-site", "sec-fetch-mode"):
            self.assertNotIn(forbidden, req["headers"])

    def test_semantic_20_char_threshold_project_scoping_and_search_fallback(self) -> None:
        self.state.routes["/api/search"] = lambda _p, _r: (
            200,
            {
                "observations": [
                    {"id": 10, "project": "kwipu-test", "obs_type": "decision", "text": "keep"},
                    {"id": 11, "project": "other-proj", "obs_type": "decision", "text": "drop"},
                ],
                "sessions": [{"id": 2, "project": "kwipu-test"}],
                "prompts": [{"id": 3, "project": None}],
            },
        )
        self.state.routes["/api/context/semantic"] = lambda _p, _r: (
            200,
            {
                "context": (
                    "## Relevant Past Work (semantic match)\n\n"
                    "- #10 Prior Kwipu decision — Auth lock (2026-12-28)\n"
                    "- #11 Foreign project note (2026-12-28)\n"
                ),
                "count": 2,
            },
        )
        self.state.routes["/api/observations/batch"] = lambda _p, _r: (
            200,
            {
                "observations": [
                    {
                        "id": 10,
                        "project": "kwipu-test",
                        "title": "Prior Kwipu decision",
                        "narrative": "Use deterministic BM25 cache lock.",
                        "created_at": "2026-12-28T10:00:00Z",
                    },
                    {
                        "id": 11,
                        "project": "other-proj",
                        "title": "Foreign project note",
                        "narrative": "SECRET OTHER PROJECT DATA",
                        "created_at": "2026-12-28T10:00:00Z",
                    },
                ]
            },
        )

        client = self._client()
        # Blank query: 0 network calls
        blank = client.semantic_context("   ")
        self.assertTrue(blank["ok"])
        self.assertEqual(self.state.requests, [])

        # 19-char query must NOT hit /api/context/semantic
        short_res = client.semantic_context("1234567890123456789")
        self.assertTrue(short_res["ok"])
        self.assertEqual(short_res["fallback"], "search")
        self.assertEqual(self.state.requests[-1]["path"].split("?", 1)[0], "/api/search")
        self.assertEqual(len(short_res["observations"]), 1)
        self.assertEqual(short_res["totalResults"], 2)
        self.assertIn("keep", short_res["context"])
        self.assertNotIn("drop", short_res["context"])

        # 20-char query hits /api/context/semantic with format=index, hydrates & verifies via batch,
        # and builds context strictly from project-verified observations.
        self.state.requests.clear()
        long_res = client.semantic_context("12345678901234567890")
        self.assertTrue(long_res["ok"])
        self.assertEqual([o["id"] for o in long_res["observations"]], [10])
        self.assertEqual(long_res["count"], 1)
        self.assertIn("Prior Kwipu decision", long_res["context"])
        self.assertIn("BM25 cache lock", long_res["context"])
        self.assertNotIn("Foreign project note", long_res["context"])
        self.assertNotIn("SECRET OTHER PROJECT DATA", long_res["context"])
        sem_req = self.state.requests[0]
        self.assertEqual(sem_req["path"], "/api/context/semantic")
        self.assertEqual(sem_req["headers"].get("x-claude-mem-token"), "tok-secret-123")
        self.assertEqual(sem_req["headers"].get("authorization"), "Bearer tok-secret-123")
        sem_body = json.loads(sem_req["body"])
        self.assertEqual(sem_body["q"], "12345678901234567890")
        self.assertEqual(sem_body["project"], "kwipu-test")
        self.assertEqual(sem_body["format"], "index")
        self.assertEqual(self.state.requests[1]["path"], "/api/observations/batch")

        # Mixed inline observations + raw rendered context: rendered context MUST NOT leak foreign row
        self.state.routes["/api/context/semantic"] = lambda _p, _r: (
            200,
            {
                "context": "Obs 10 safe + Obs 99 FOREIGN LEAK",
                "count": 2,
                "observations": [
                    {"id": 10, "project": "kwipu-test", "title": "Safe obs", "text": "Only this"},
                    {"id": 99, "project": "other-proj", "title": "Foreign obs", "text": "FOREIGN LEAK"},
                ],
            },
        )
        mixed_res = client.semantic_context("12345678901234567890")
        self.assertTrue(mixed_res["ok"])
        self.assertEqual([o["id"] for o in mixed_res["observations"]], [10])
        self.assertEqual(mixed_res["count"], 1)
        self.assertIn("Safe obs", mixed_res["context"])
        self.assertNotIn("FOREIGN LEAK", mixed_res["context"])
        self.assertNotIn("Foreign obs", mixed_res["context"])

        # Cross-project semantic response is dropped cleanly
        self.state.routes["/api/context/semantic"] = lambda _p, _r: (
            200,
            {
                "context": "Leaked context",
                "count": 2,
                "observations": [{"id": 99, "project": "other-proj"}],
            },
        )
        cross_res = client.semantic_context("12345678901234567890")
        self.assertTrue(cross_res["ok"])
        self.assertEqual(cross_res["observations"], [])
        self.assertEqual(cross_res["context"], "")
        self.assertEqual(cross_res["count"], 0)

        # Mismatched top-level project in semantic response is dropped
        self.state.routes["/api/context/semantic"] = lambda _p, _r: (
            200,
            {"project": "other-proj", "context": "Wrong project", "count": 1},
        )
        wrong_proj_res = client.semantic_context("12345678901234567890")
        self.assertTrue(wrong_proj_res["ok"])
        self.assertEqual(wrong_proj_res["context"], "")
        self.assertEqual(wrong_proj_res["count"], 0)

        # Unverified raw context with no project metadata & no matching search rows MUST NOT leak
        self.state.routes["/api/context/semantic"] = lambda _p, _r: (
            200,
            {"context": "Unverified foreign prose without IDs or project", "count": 1},
        )
        self.state.routes["/api/search"] = lambda _p, _r: (
            200,
            {"observations": [{"id": 99, "project": "other-proj", "text": "foreign"}]},
        )
        unverified_res = client.semantic_context("12345678901234567890")
        self.assertTrue(unverified_res["ok"])
        self.assertEqual(unverified_res["observations"], [])
        self.assertEqual(unverified_res["context"], "")
        self.assertEqual(unverified_res["count"], 0)

        # Fallback when /api/context/semantic errors
        self.state.routes["/api/context/semantic"] = lambda _p, _r: (503, {"error": "down"})
        fb_res = client.semantic_context("12345678901234567890")
        self.assertTrue(fb_res["ok"])
        self.assertEqual(fb_res["fallback"], "search")

    def test_search_separates_obs_type_and_type_and_isolates_project(self) -> None:
        self.state.routes["/api/search"] = lambda _p, _r: (
            200,
            {
                "observations": [
                    {"id": 1, "project": "kwipu-test", "obs_type": "bugfix"},
                    {"id": 2, "project": "", "obs_type": "bugfix"},
                    {"id": 3, "obs_type": "bugfix"},
                    {"id": 4, "project": "wrong", "obs_type": "bugfix"},
                ]
            },
        )
        res = self._client().search("graph lock", obs_type="bugfix", result_type="observations")
        self.assertTrue(res["ok"])
        self.assertEqual([o["id"] for o in res["observations"]], [1])
        req_path = self.state.requests[-1]["path"]
        self.assertIn("project=kwipu-test", req_path)
        self.assertIn("obs_type=bugfix", req_path)
        self.assertIn("type=observations", req_path)

    def test_timeline_xor_is_error_and_structural_id_parsing(self) -> None:
        client = self._client()
        self.assertFalse(client.timeline()["ok"])
        self.assertFalse(client.timeline(anchor=5, query="hello")["ok"])
        self.assertFalse(client.timeline(anchor=0)["ok"])
        self.assertFalse(client.timeline(anchor=True)["ok"])  # type: ignore[arg-type]
        self.assertEqual(self.state.requests, [])

        # isError: true must fail closed before parsing IDs
        self.state.routes["/api/timeline"] = lambda _p, _r: (
            200,
            {
                "isError": True,
                "content": [{"type": "text", "text": "| #999 | error |"}],
            },
        )
        err_res = client.timeline(anchor=12)
        self.assertFalse(err_res["ok"])
        self.assertEqual(err_res["observation_ids"], [])

        # Ignores User Prompt #<n> headings, inline prose #<n>, and cross-project rows/IDs
        self.state.routes["/api/timeline"] = lambda _p, _r: (
            200,
            {
                "isError": False,
                "observations": [
                    {"id": 101, "project": "kwipu-test"},
                    {"id": 102, "project": "other"},
                ],
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "### User Prompt #404\n"
                            "Discussed issue #505 in prose.\n"
                            "| PR | Status |\n"
                            "|---|---|\n"
                            "| #79 | Ready |\n"
                            "## Notes\n"
                            "- #88\n"
                            "| ID | Title |\n"
                            "|---|---|\n"
                            "| #102 | Cross-project row must stay excluded |\n"
                            "| #202 | Valid table row |\n"
                            "Observation #303: Valid heading\n"
                        ),
                    }
                ],
            },
        )
        ok_res = client.timeline(query="lock")
        self.assertTrue(ok_res["ok"])
        self.assertEqual(ok_res["observation_ids"], [101, 202, 303])
        self.assertEqual([o["id"] for o in ok_res["observations"]], [101])

    def test_observations_batch_forces_count_access_false_and_filters_project(self) -> None:
        self.state.routes["/api/observations/batch"] = lambda _p, _r: (
            200,
            {
                "observations": [
                    {"id": 7, "project": "kwipu-test"},
                    {"id": 8, "project": None},
                    {"id": 9, "project": "other-project"},
                ]
            },
        )
        res = self._client().observations_batch([7, 8, 9, 7])
        self.assertTrue(res["ok"])
        self.assertEqual([o["id"] for o in res["observations"]], [7])
        body = json.loads(self.state.requests[-1]["body"])
        self.assertEqual(body["ids"], [7, 8, 9])
        self.assertEqual(body["project"], "kwipu-test")
        self.assertIs(body["countAccess"], False)

    def test_per_request_url_token_revalidation_and_transport_hardening(self) -> None:
        client = self._client()
        self.state.routes["/api/health"] = lambda _p, _r: (200, {"status": "ok"})
        self.assertTrue(client.health()["ok"])

        # Post-init mutation to remote http:// must be rejected per request
        client.config.worker_url = "http://example.com:37777"
        bad = client.health()
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error"], "remote_worker_disallowed")

        client.config.allow_remote = True
        bad_tls = client.health()
        self.assertFalse(bad_tls["ok"])
        self.assertEqual(bad_tls["error"], "remote_https_required")

        # IPv4-mapped IPv6 loopback accepted; control chars / userinfo rejected
        self.assertTrue(cm.is_loopback_host("::ffff:127.0.0.1"))
        self.assertFalse(cm.is_loopback_host("192.0.2.1"))
        self.assertEqual(cm.validate_worker_url("http://user:pass@127.0.0.1:37777")[1], "invalid_worker_url")
        self.assertEqual(cm.validate_worker_url("http://127.0.0.1:37777\r\n")[1], "invalid_worker_url")

        # Live token update takes effect on next request
        client.config.worker_url = self.worker_url
        client.config.allow_remote = False
        client.config.token = "live-rotated-token"
        self.state.routes["/api/search"] = lambda _p, _r: (200, {"observations": []})
        client.search("hello")
        self.assertEqual(self.state.requests[-1]["headers"].get("x-claude-mem-token"), "live-rotated-token")

        # Environment HTTP proxy settings are ignored via ProxyHandler({})
        with mock.patch.dict(os.environ, {"http_proxy": "http://127.0.0.1:1", "HTTP_PROXY": "http://127.0.0.1:1"}):
            self.assertTrue(client.health()["ok"])

        # Redirects are blocked
        self.state.raw_routes["/api/search"] = (302, {"Location": "http://127.0.0.1:9999/"}, b"")
        redir = client.search("hello")
        self.assertFalse(redir["ok"])

        # 1 MiB cap & Content-Length mismatch detection
        self.state.raw_routes["/api/search"] = (
            200,
            {"Content-Type": "application/json", "Content-Length": "200"},
            b"{}",
        )
        trunc = client.search("hello")
        self.assertFalse(trunc["ok"])
        self.assertEqual(trunc["error"], "truncated_response")

        self.state.raw_routes["/api/search"] = (
            200,
            {"Content-Type": "application/json", "Content-Length": str(cm.MAX_RESPONSE_BYTES + 10)},
            b"{}",
        )
        big = client.search("hello")
        self.assertFalse(big["ok"])
        self.assertEqual(big["error"], "response_too_large")

        # >4,300-digit integer JSON ValueError & RecursionError handling
        huge_int_json = b'{"observations": [], "big": ' + (b"9" * 5000) + b"}"
        self.state.raw_routes["/api/search"] = (
            200,
            {"Content-Type": "application/json", "Content-Length": str(len(huge_int_json))},
            huge_int_json,
        )
        huge_res = client.search("hello")
        self.assertFalse(huge_res["ok"])
        self.assertIn("invalid_json", huge_res["error"])

        with mock.patch("kwipu_claude_mem.json.loads", side_effect=RecursionError("deep")):
            self.state.raw_routes.pop("/api/search", None)
            rec_res = client.search("hello")
            self.assertFalse(rec_res["ok"])
            self.assertEqual(rec_res["error"], "invalid_json:RecursionError")

        # Offline graceful degradation
        client.config.worker_url = "http://127.0.0.1:1"
        off_res = client.health()
        self.assertFalse(off_res["ok"])
        self.assertTrue(off_res["offline"])

    def test_project_isolation_fails_closed_across_all_read_routes(self) -> None:
        # Whitespace-only CLAUDE_MEM_PROJECT fails closed immediately
        with self.assertRaises(ValueError):
            cm.resolve_kwipu_claude_mem_config(env={"CLAUDE_MEM_PROJECT": "   "})
        with self.assertRaises(ValueError):
            cm.resolve_kwipu_claude_mem_config(env={"KWIPU_CLAUDE_MEM_PROJECT": "bad\nproj"})

        # Deterministic project derivation from vault path
        derived = cm.resolve_kwipu_claude_mem_config(knowledge_dir="/tmp/My Vault", env={})
        self.assertIsNotNone(derived.project)
        self.assertTrue(str(derived.project).startswith("my-vault-"))
        self.assertFalse(derived.enabled)

        # Unconfigured project refuses all project-scoped reads with 0 HTTP calls
        client = cm.ClaudeMemClient(cm.ClaudeMemConfig(enabled=True, worker_url=self.worker_url, project=None))
        for res in (
            client.search("test"),
            client.semantic_context("12345678901234567890"),
            client.timeline(anchor=1),
            client.observations_batch([1]),
        ):
            self.assertFalse(res["ok"])
            self.assertEqual(res["error"], "project_required")
        self.assertEqual(self.state.requests, [])

        # Locked project rejects any caller override mismatch with 0 HTTP calls
        locked = self._client()
        for res in (
            locked.search("test", project="different-project"),
            locked.semantic_context("12345678901234567890", project="different-project"),
            locked.timeline(anchor=1, project="different-project"),
            locked.observations_batch([1], project="different-project"),
        ):
            self.assertFalse(res["ok"])
            self.assertEqual(res["error"], "project_override_disallowed")
        self.assertEqual(self.state.requests, [])

    def test_recall_vault_context_progressive_disclosure_is_project_scoped(self) -> None:
        self.state.routes["/api/search"] = lambda _p, _r: (
            200,
            {
                "observations": [
                    {"id": 12, "project": "kwipu-vault", "text": "note"},
                    {"id": 13, "project": "other-vault", "text": "foreign"},
                ]
            },
        )
        self.state.routes["/api/timeline"] = lambda _p, _r: (
            200,
            {
                "isError": False,
                "observations": [
                    {"id": 12, "project": "kwipu-vault"},
                    {"id": 14, "project": "other-vault"},
                ],
            },
        )
        self.state.routes["/api/observations/batch"] = lambda _p, _r: (
            200,
            {
                "observations": [
                    {"id": 12, "project": "kwipu-vault", "text": "full note"},
                    {"id": 14, "project": "other-vault", "text": "must be filtered"},
                ]
            },
        )

        cfg = cm.ClaudeMemConfig(
            enabled=True,
            worker_url=self.worker_url,
            project="kwipu-vault",
        )
        recalled = cm.recall_vault_context("short", config=cfg, include_timeline=True)
        self.assertTrue(recalled["ok"])
        self.assertEqual([o["id"] for o in recalled["observations"]], [12])
        self.assertEqual(recalled["observations"][0]["text"], "full note")
        self.assertEqual(recalled["timeline_ids"], [12])
        self.assertIn("full note", recalled["context"])
        self.assertNotIn("must be filtered", recalled["context"])

    def test_semantic_long_query_reaches_timeline_and_batch_with_verified_context(self) -> None:
        """@benmaster82 review: >=20-char semantic query reaches timeline + batch and verifies context."""
        # 1. Real claude-mem v18.0.1 {context, count} index response (ignores inline PR #999 and User Prompt #77)
        self.state.routes["/api/context/semantic"] = lambda _p, _r: (
            200,
            {
                "context": (
                    "## Relevant Past Work (semantic match)\n\n"
                    "### User Prompt #77\n"
                    "- #888 Ignored inside user prompt\n"
                    "### Observations\n"
                    "- #21 BM25 corpus refresh (see PR #999) — Cache consistency (2026-12-28)\n"
                    "- #22 Foreign vault item — Should be dropped (2026-12-28)\n\n"
                    "For relevant hits, inspect timeline around the matching IDs."
                ),
                "count": 2,
            },
        )
        self.state.routes["/api/timeline"] = lambda _p, _r: (
            200,
            {
                "isError": False,
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "| ID | Time | T | Title | Tokens |\n"
                            "|----|------|---|-------|--------|\n"
                            "| #21 | 10:00 | 🟣 | BM25 corpus refresh | ~40 |\n"
                            "| #23 | 10:05 | 🔵 | Finite citation scores | ~35 |\n"
                            "| #22 | 10:06 | 🔴 | Foreign vault item | ~20 |\n"
                        ),
                    }
                ],
            },
        )
        self.state.routes["/api/observations/batch"] = lambda _p, _r: (
            200,
            [
                {
                    "id": 21,
                    "project": "kwipu-vault",
                    "title": "BM25 corpus refresh",
                    "narrative": "Keep BM25 corpus statistics consistent across queries.",
                    "created_at": "2026-12-28T10:00:00Z",
                },
                {
                    "id": 22,
                    "project": "other-vault",
                    "title": "Foreign vault item",
                    "narrative": "CONFIDENTIAL OTHER VAULT NOTE",
                    "created_at": "2026-12-28T10:06:00Z",
                },
                {
                    "id": 23,
                    "project": "kwipu-vault",
                    "title": "Finite citation scores",
                    "narrative": "Filter non-finite citation scores before ranking.",
                    "created_at": "2026-12-28T10:05:00Z",
                },
            ],
        )

        cfg = cm.ClaudeMemConfig(
            enabled=True,
            worker_url=self.worker_url,
            project="kwipu-vault",
        )
        recalled = cm.recall_vault_context(
            "how does kwipu keep bm25 corpus statistics consistent",
            config=cfg,
            limit=5,
            include_timeline=True,
        )
        self.assertTrue(recalled["ok"])
        paths = [r["path"].split("?", 1)[0] for r in self.state.requests]
        self.assertEqual(paths, ["/api/context/semantic", "/api/timeline", "/api/observations/batch"])
        self.assertIn("anchor=21", self.state.requests[1]["path"])
        batch_body = json.loads(self.state.requests[2]["body"])
        self.assertEqual(batch_body["ids"], [21, 22, 23])
        self.assertNotIn(77, batch_body["ids"])
        self.assertNotIn(888, batch_body["ids"])
        self.assertNotIn(999, batch_body["ids"])
        self.assertIs(batch_body["countAccess"], False)
        self.assertEqual([o["id"] for o in recalled["observations"]], [21, 23])
        self.assertEqual(recalled["timeline_ids"], [21, 23])
        self.assertEqual(recalled["count"], 2)
        self.assertIn("BM25 corpus refresh", recalled["context"])
        self.assertIn("Finite citation scores", recalled["context"])
        self.assertNotIn("Foreign vault item", recalled["context"])
        self.assertNotIn("CONFIDENTIAL OTHER VAULT NOTE", recalled["context"])

        # 2. Default {context, count} narrative without IDs still reaches timeline + batch via search fallback
        self.state.requests.clear()
        self.state.routes["/api/context/semantic"] = lambda _p, _r: (
            200,
            {"context": "Unverified narrative with CONFIDENTIAL OTHER VAULT NOTE", "count": 2},
        )
        self.state.routes["/api/search"] = lambda _p, _r: (
            200,
            {
                "observations": [
                    {"id": 21, "project": "kwipu-vault", "title": "BM25 corpus refresh"},
                    {"id": 22, "project": "other-vault", "title": "Foreign vault item"},
                ]
            },
        )
        recalled_narrative = cm.recall_vault_context(
            "how does kwipu keep bm25 corpus statistics consistent",
            config=cfg,
            limit=5,
            include_timeline=True,
        )
        self.assertTrue(recalled_narrative["ok"])
        paths_narr = [r["path"].split("?", 1)[0] for r in self.state.requests]
        self.assertEqual(
            paths_narr,
            ["/api/context/semantic", "/api/search", "/api/timeline", "/api/observations/batch"],
        )
        self.assertEqual([o["id"] for o in recalled_narrative["observations"]], [21, 23])
        self.assertEqual(recalled_narrative["timeline_ids"], [21, 23])
        self.assertIn("BM25 corpus refresh", recalled_narrative["context"])
        self.assertNotIn("CONFIDENTIAL OTHER VAULT NOTE", recalled_narrative["context"])

        self.state.routes["/api/observations/batch"] = lambda _p, _r: (403, {"error": "forbidden"})
        refused = cm.recall_vault_context(
            "how does kwipu keep bm25 corpus statistics consistent",
            config=cfg,
            include_timeline=True,
        )
        self.assertFalse(refused["ok"])
        self.assertEqual(refused["error"], "http_error_403")
        self.assertEqual(refused["timeline_ids"], [])

    def test_r2_security_refusal_health_repr_and_framing_guards(self) -> None:
        client = self._client()
        self.assertNotIn("tok-secret-123", repr(client.config))
        self.assertNotIn("tok-secret-123", str(client.config))

        # Percent-encoded hostname loopback bypass rejected
        self.assertFalse(cm.is_loopback_host("127.0.0.1%2eexample.com"))
        self.assertEqual(
            cm.validate_worker_url("http://127.0.0.1%2eexample.com:37777")[1],
            "invalid_worker_url",
        )

        # /api/health rejects {} and isError payloads
        self.state.routes["/api/health"] = lambda _p, _r: (200, {})
        self.assertFalse(client.health()["ok"])
        self.state.routes["/api/health"] = lambda _p, _r: (200, {"isError": True, "status": "ok"})
        self.assertFalse(client.health()["ok"])

        # /api/context/semantic must NOT fall back to /api/search on security/protocol refusals
        self.state.routes["/api/search"] = lambda _p, _r: (200, {"observations": []})
        for raw_resp in (
            (302, {"Location": "http://127.0.0.1:9999/"}, b""),
            (200, {"Content-Type": "application/json", "Content-Length": "+10"}, b"{}"),
            (200, {"Content-Type": "application/json"}, b'{"context": "", "count": NaN}'),
            (401, {"Content-Type": "application/json"}, b'{"error":"unauthorized"}'),
        ):
            self.state.requests.clear()
            self.state.raw_routes["/api/context/semantic"] = raw_resp
            sem_refused = client.semantic_context("12345678901234567890")
            self.assertFalse(sem_refused["ok"])
            self.assertEqual([r["path"].split("?", 1)[0] for r in self.state.requests], ["/api/context/semantic"])
        self.state.raw_routes.pop("/api/context/semantic", None)

        # observations_batch rejects isError and drops missing-id rows
        self.state.routes["/api/observations/batch"] = lambda _p, _r: (200, {"isError": True, "observations": []})
        self.assertFalse(client.observations_batch([1])["ok"])
        self.state.routes["/api/observations/batch"] = lambda _p, _r: (
            200,
            {
                "observations": [
                    {"id": 7, "project": "kwipu-test"},
                    {"project": "kwipu-test", "text": "missing id"},
                    {"id": "9" * 25, "project": "kwipu-test"},
                ]
            },
        )
        batch_ok = client.observations_batch([7])
        self.assertEqual([o["id"] for o in batch_ok["observations"]], [7])

        # Bold User Prompt heading, multiline prompt PR table/heading, & >20-digit IDs ignored
        parsed = cm.parse_structural_timeline_ids(
            "**User Prompt #12**\n"
            "| PR | Status |\n|---|---|\n| #79 | Ready |\n"
            "## Related PRs\n- #88\n"
            "### Observations\n"
            "| #123456789012345678901 | too long |\n"
            "| #42 | valid |\n"
        )
        self.assertEqual(parsed, [42])

        # Non-ASCII and whitespace tokens rejected cleanly as invalid_token (0 HTTP calls)
        self.state.requests.clear()
        for bad_tok in ("tok-é", "tok space", "tok\r\nbad"):
            tok_client = cm.ClaudeMemClient(
                cm.ClaudeMemConfig(
                    enabled=True,
                    worker_url=self.worker_url,
                    project="kwipu-test",
                    token=bad_tok,
                )
            )
            tok_res = tok_client.search("valid query")
            self.assertFalse(tok_res["ok"])
            self.assertEqual(tok_res["error"], "invalid_token")
        self.assertEqual(self.state.requests, [])

        # Non-empty URL path rejected on worker_url
        self.assertEqual(cm.validate_worker_url("http://127.0.0.1:37777/api")[1], "invalid_worker_url")
        self.assertEqual(cm.validate_worker_url("http://127.0.0.1:37777/")[0], "http://127.0.0.1:37777")

        # timeline() and recall_vault_context() enforce <=20-digit positive-int IDs on JSON rows
        self.state.routes["/api/timeline"] = lambda _p, _r: (
            200,
            {
                "isError": False,
                "observations": [
                    {"id": True, "project": "kwipu-test"},
                    {"id": 0, "project": "kwipu-test"},
                    {"id": 10**25, "project": "kwipu-test"},
                    {"id": 55, "project": "kwipu-test"},
                ],
            },
        )
        tl_bounded = client.timeline(query="bounded check")
        self.assertEqual(tl_bounded["observation_ids"], [55])

        self.state.requests.clear()
        self.state.routes["/api/context/semantic"] = lambda _p, _r: (
            200,
            {
                "context": "ctx",
                "count": 1,
                "observations": [{"id": 10**25, "project": "kwipu-test"}],
            },
        )
        rec_bounded = cm.recall_vault_context(
            "12345678901234567890",
            config=cm.ClaudeMemConfig(enabled=True, worker_url=self.worker_url, project="kwipu-test"),
            include_timeline=True,
        )
        self.assertTrue(rec_bounded["ok"])
        self.assertEqual([r["path"].split("?", 1)[0] for r in self.state.requests], ["/api/context/semantic"])


if __name__ == "__main__":
    unittest.main()
