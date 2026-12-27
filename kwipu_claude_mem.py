"""Opt-in, disabled-by-default, read-only local Claude-Mem (:37777) bridge for Kwipu.

This module uses only the Python standard library so Kwipu's pinned dependency
locks (``requirements.txt``, ``requirements-dev.lock``) remain untouched.
When ``enabled`` is False (the default), no network calls or background work occur.
Write/save operations and hosted MCP presets are intentionally out of scope.
"""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

USER_AGENT = "claude-mem-kwipu/0.1.0"
DEFAULT_WORKER_URL = "http://127.0.0.1:37777"
DEFAULT_TIMEOUT_SECONDS = 2.0
MAX_RESPONSE_BYTES = 1_048_576  # 1 MiB response ceiling
SEMANTIC_MIN_QUERY_LEN = 20

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_PROJECT_SLUG_RE = re.compile(r"[^a-z0-9]+")

# Structural observation IDs only; ignores "User Prompt #<n>" headings and inline prose "#<n>".
_STRUCTURAL_OBS_ID_RE = re.compile(
    r"(?m)^(?:\|\s*#(?P<table>\d+)\s*\||(?:Observation|ID)\s+#(?P<label>\d+)\b)"
)
_USER_PROMPT_HEADING_RE = re.compile(r"(?i)^\s*(?:#+\s*)?User\s+Prompt\s+#\d+\b")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail closed on 3xx redirects so tokens and requests never leave the validated origin."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirects are disabled ({code})",
            headers,
            fp,
        )


@dataclass
class ClaudeMemConfig:
    """Opt-in configuration for read-only Claude-Mem worker calls."""

    enabled: bool = False
    worker_url: str = DEFAULT_WORKER_URL
    project: str | None = None
    token: str | None = None
    allow_remote: bool = False
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


def _truthy_env(value: str | None) -> bool:
    return value is not None and value.strip().lower() in {"1", "true", "yes", "on"}


def derive_project_id(knowledge_dir: str | Path) -> str:
    """Derive a deterministic ``<basename>-<sha256_8>`` project identifier."""
    resolved = Path(knowledge_dir).expanduser().resolve(strict=False)
    raw_name = resolved.name.lower() or "kwipu"
    slug = _PROJECT_SLUG_RE.sub("-", raw_name).strip("-") or "kwipu"
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:8]
    return f"{slug[:48]}-{digest}"


def validate_project(project: str | None) -> str | None:
    """Validate project identifier; return stripped string or ``None`` if invalid."""
    if not isinstance(project, str):
        return None
    if _CTRL_RE.search(project):
        return None
    cleaned = project.strip()
    if not cleaned or len(cleaned) > 128:
        return None
    return cleaned


def is_loopback_host(hostname: str | None) -> bool:
    """Return True only for explicit loopback hosts (handles IPv4-mapped IPv6)."""
    if not hostname:
        return False
    host = hostname.strip().lower()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    host = host.split("%", 1)[0].rstrip(".")
    if host == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return addr.is_loopback


def validate_worker_url(
    raw_url: str | None,
    *,
    allow_remote: bool = False,
) -> tuple[str | None, str | None]:
    """Validate ``worker_url`` per request; returns ``(normalized_url, error_code)``."""
    if not isinstance(raw_url, str) or not raw_url.strip() or _CTRL_RE.search(raw_url):
        return None, "invalid_worker_url"
    try:
        parsed = urllib.parse.urlsplit(raw_url.strip())
        _ = parsed.port
    except ValueError:
        return None, "invalid_worker_url"

    scheme = parsed.scheme.lower()
    if (
        scheme not in {"http", "https"}
        or parsed.username is not None
        or parsed.password is not None
        or bool(parsed.query)
        or bool(parsed.fragment)
        or not parsed.netloc
        or not parsed.hostname
    ):
        return None, "invalid_worker_url"

    if not is_loopback_host(parsed.hostname):
        if not allow_remote:
            return None, "remote_worker_disallowed"
        if scheme != "https":
            return None, "remote_https_required"

    normalized = urllib.parse.urlunsplit(
        (scheme, parsed.netloc, parsed.path.rstrip("/"), "", "")
    )
    return normalized, None


def _validate_token(raw_token: str | None) -> tuple[str, bool]:
    if raw_token is None:
        return "", True
    if not isinstance(raw_token, str) or _CTRL_RE.search(raw_token):
        return "", False
    return raw_token.strip(), True


def resolve_kwipu_claude_mem_config(
    knowledge_dir: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> ClaudeMemConfig:
    """Resolve opt-in read-only Claude-Mem config from environment variables.

    Raises ``ValueError`` immediately if an explicit project env var is blank/invalid
    or if an enabled worker URL violates loopback/TLS policy.
    """
    source = os.environ if env is None else env
    enabled = _truthy_env(
        source.get("KWIPU_CLAUDE_MEM_ENABLED") or source.get("CLAUDE_MEM_ENABLED")
    )
    allow_remote = _truthy_env(
        source.get("KWIPU_CLAUDE_MEM_ALLOW_REMOTE") or source.get("CLAUDE_MEM_ALLOW_REMOTE")
    )
    raw_url = (
        source.get("KWIPU_CLAUDE_MEM_URL")
        or source.get("CLAUDE_MEM_WORKER_URL")
        or DEFAULT_WORKER_URL
    )
    raw_token = source.get("KWIPU_CLAUDE_MEM_TOKEN") or source.get("CLAUDE_MEM_TOKEN")

    project: str | None = None
    if "KWIPU_CLAUDE_MEM_PROJECT" in source:
        project = validate_project(source.get("KWIPU_CLAUDE_MEM_PROJECT"))
        if project is None:
            raise ValueError("KWIPU_CLAUDE_MEM_PROJECT must be a non-empty valid project name")
    elif "CLAUDE_MEM_PROJECT" in source:
        project = validate_project(source.get("CLAUDE_MEM_PROJECT"))
        if project is None:
            raise ValueError("CLAUDE_MEM_PROJECT must be a non-empty valid project name")
    elif knowledge_dir is not None:
        project = derive_project_id(knowledge_dir)

    if enabled:
        _, url_err = validate_worker_url(raw_url, allow_remote=allow_remote)
        if url_err is not None:
            raise ValueError(f"Invalid Claude-Mem worker URL: {url_err}")

    return ClaudeMemConfig(
        enabled=enabled,
        worker_url=raw_url,
        project=project,
        token=raw_token,
        allow_remote=allow_remote,
    )


def filter_project_rows(
    rows: Sequence[Any],
    expected_project: str,
) -> list[dict[str, Any]]:
    """Keep only dict rows whose ``project`` exactly matches ``expected_project``."""
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_proj = row.get("project")
        if isinstance(row_proj, str) and row_proj.strip() == expected_project:
            filtered.append(row)
    return filtered


def parse_structural_timeline_ids(content: str) -> list[int]:
    """Extract observation IDs from structural positions only (never prose or User Prompt headings)."""
    if not content:
        return []
    ids: list[int] = []
    seen: set[int] = set()
    for line in content.splitlines():
        if _USER_PROMPT_HEADING_RE.match(line):
            continue
        for match in _STRUCTURAL_OBS_ID_RE.finditer(line):
            raw = match.group("table") or match.group("label")
            if raw is None:
                continue
            obs_id = int(raw)
            if obs_id > 0 and obs_id not in seen:
                seen.add(obs_id)
                ids.append(obs_id)
    return ids


class ClaudeMemClient:
    """Hardened stdlib read-only client for local Claude-Mem ``:37777`` routes."""

    def __init__(self, config: ClaudeMemConfig | None = None) -> None:
        self.config = config or ClaudeMemConfig()

    def _effective_project(self, override_project: str | None = None) -> tuple[str | None, str | None]:
        configured = self.config.project
        if configured is not None:
            valid_cfg = validate_project(configured)
            if valid_cfg is None:
                return None, "invalid_project"
            if override_project is not None:
                valid_ovr = validate_project(override_project)
                if valid_ovr is None or valid_ovr != valid_cfg:
                    return None, "project_override_disallowed"
            return valid_cfg, None
        if override_project is not None:
            valid_ovr = validate_project(override_project)
            if valid_ovr is None:
                return None, "invalid_project"
            return valid_ovr, None
        return None, "project_required"

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        include_auth: bool = True,
    ) -> dict[str, Any]:
        # Revalidate worker_url and read live token per call to block post-init mutation bypasses.
        base_url, url_err = validate_worker_url(
            self.config.worker_url,
            allow_remote=self.config.allow_remote,
        )
        if url_err is not None or base_url is None:
            return {"ok": False, "offline": False, "error": url_err or "invalid_worker_url"}

        token, token_ok = _validate_token(self.config.token)
        if not token_ok:
            return {"ok": False, "offline": False, "error": "invalid_token"}

        headers: dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        data: bytes | None = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")

        if include_auth and token:
            headers["X-Claude-Mem-Token"] = token
            headers["Authorization"] = f"Bearer {token}"

        url = f"{base_url}{path}"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler(),
        )

        try:
            with opener.open(req, timeout=self.config.timeout_seconds) as resp:
                status = getattr(resp, "status", 200)
                if 300 <= status < 400:
                    return {"ok": False, "offline": False, "error": f"redirect_disallowed_{status}"}
                declared_len = resp.headers.get("Content-Length")
                expected_len: int | None = None
                if declared_len is not None:
                    try:
                        expected_len = int(declared_len.strip())
                    except ValueError:
                        return {"ok": False, "offline": False, "error": "invalid_content_length"}
                    if expected_len < 0 or expected_len > MAX_RESPONSE_BYTES:
                        return {"ok": False, "offline": False, "error": "response_too_large"}

                raw = resp.read(MAX_RESPONSE_BYTES + 1)
                if len(raw) > MAX_RESPONSE_BYTES:
                    return {"ok": False, "offline": False, "error": "response_too_large"}
                if expected_len is not None and len(raw) != expected_len:
                    return {"ok": False, "offline": True, "error": "truncated_response"}

                decoded = raw.decode("utf-8")
                payload = json.loads(decoded)
                return {"ok": True, "offline": False, "status": status, "data": payload}
        except urllib.error.HTTPError as exc:
            code = exc.code
            exc.close()
            return {
                "ok": False,
                "offline": code >= 500,
                "status": code,
                "error": f"http_error_{code}",
            }
        except (urllib.error.URLError, TimeoutError, OSError, http.client.IncompleteRead) as exc:
            return {"ok": False, "offline": True, "error": f"transport_error:{type(exc).__name__}"}
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
            return {"ok": False, "offline": False, "error": f"invalid_json:{type(exc).__name__}"}

    def health(self) -> dict[str, Any]:
        """Call ``GET /api/health`` with zero auth headers."""
        if not self.config.enabled:
            return {"ok": False, "disabled": True, "offline": False}
        res = self._request_json("GET", "/api/health", include_auth=False)
        if not res["ok"]:
            return res
        return {"ok": True, "offline": False, "health": res["data"]}

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        offset: int = 0,
        obs_type: str | None = None,
        result_type: str | None = None,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Call ``GET /api/search?format=json`` with strict project filtering."""
        if not self.config.enabled:
            return {
                "ok": False,
                "disabled": True,
                "offline": False,
                "observations": [],
                "sessions": [],
                "prompts": [],
                "totalResults": 0,
            }
        eff_project, proj_err = self._effective_project(project)
        if proj_err is not None or eff_project is None:
            return {
                "ok": False,
                "offline": False,
                "error": proj_err,
                "observations": [],
                "sessions": [],
                "prompts": [],
                "totalResults": 0,
            }

        trimmed = (query or "").strip()
        if not trimmed:
            return {
                "ok": True,
                "offline": False,
                "observations": [],
                "sessions": [],
                "prompts": [],
                "totalResults": 0,
            }

        params: dict[str, str] = {
            "format": "json",
            "query": trimmed,
            "project": eff_project,
            "limit": str(max(1, min(int(limit), 100))),
            "offset": str(max(0, int(offset))),
        }
        if obs_type:
            params["obs_type"] = obs_type
        if result_type:
            params["type"] = result_type

        qs = urllib.parse.urlencode(params)
        res = self._request_json("GET", f"/api/search?{qs}", include_auth=True)
        if not res["ok"]:
            return {
                **res,
                "observations": [],
                "sessions": [],
                "prompts": [],
                "totalResults": 0,
            }

        data = res["data"]
        if isinstance(data, list):
            obs = filter_project_rows(data, eff_project)
            return {
                "ok": True,
                "offline": False,
                "observations": obs,
                "sessions": [],
                "prompts": [],
                "totalResults": len(obs),
            }
        if not isinstance(data, dict):
            return {
                "ok": False,
                "offline": False,
                "error": "invalid_search_payload",
                "observations": [],
                "sessions": [],
                "prompts": [],
                "totalResults": 0,
            }

        obs_raw = data.get("observations") if isinstance(data.get("observations"), list) else []
        sess_raw = data.get("sessions") if isinstance(data.get("sessions"), list) else []
        prompt_raw = data.get("prompts") if isinstance(data.get("prompts"), list) else []
        obs = filter_project_rows(obs_raw, eff_project)
        sessions = filter_project_rows(sess_raw, eff_project)
        prompts = filter_project_rows(prompt_raw, eff_project)
        return {
            "ok": True,
            "offline": False,
            "observations": obs,
            "sessions": sessions,
            "prompts": prompts,
            "totalResults": len(obs) + len(sessions) + len(prompts),
        }

    def semantic_context(
        self,
        query: str,
        *,
        limit: int = 10,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /api/context/semantic`` when ``len(trimmed) >= 20``, else search fallback."""
        if not self.config.enabled:
            return {
                "ok": False,
                "disabled": True,
                "offline": False,
                "context": "",
                "count": 0,
                "observations": [],
            }
        eff_project, proj_err = self._effective_project(project)
        if proj_err is not None or eff_project is None:
            return {
                "ok": False,
                "offline": False,
                "error": proj_err,
                "context": "",
                "count": 0,
                "observations": [],
            }

        trimmed = (query or "").strip()
        if not trimmed:
            return {
                "ok": True,
                "offline": False,
                "context": "",
                "count": 0,
                "observations": [],
            }

        if len(trimmed) < SEMANTIC_MIN_QUERY_LEN:
            fallback = self.search(trimmed, limit=limit, project=eff_project)
            return {
                **fallback,
                "fallback": "search",
                "context": "",
                "count": fallback.get("totalResults", 0),
            }

        res = self._request_json(
            "POST",
            "/api/context/semantic",
            body={
                "q": trimmed,
                "project": eff_project,
                "limit": max(1, min(int(limit), 100)),
            },
            include_auth=True,
        )
        if not res["ok"] or not isinstance(res.get("data"), dict) or res["data"].get("isError") is True:
            fallback = self.search(trimmed, limit=limit, project=eff_project)
            return {
                **fallback,
                "fallback": "search",
                "context": "",
                "count": fallback.get("totalResults", 0),
            }

        data = res["data"]
        resp_project = data.get("project")
        if resp_project is not None and (
            not isinstance(resp_project, str) or resp_project.strip() != eff_project
        ):
            return {
                "ok": True,
                "offline": False,
                "context": "",
                "count": 0,
                "observations": [],
            }

        context_text = data.get("context") if isinstance(data.get("context"), str) else ""
        raw_count = data.get("count")
        count = raw_count if isinstance(raw_count, int) and not isinstance(raw_count, bool) else 0
        obs_raw = data.get("observations") if isinstance(data.get("observations"), list) else []
        obs = filter_project_rows(obs_raw, eff_project)
        if obs_raw:
            count = len(obs)
            if not obs:
                context_text = ""
        return {
            "ok": True,
            "offline": False,
            "context": context_text,
            "count": count,
            "observations": obs,
        }

    def timeline(
        self,
        *,
        anchor: int | None = None,
        query: str | None = None,
        depth_before: int = 3,
        depth_after: int = 3,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Call ``GET /api/timeline`` enforcing ``anchor`` XOR ``query`` and project isolation."""
        if not self.config.enabled:
            return {
                "ok": False,
                "disabled": True,
                "offline": False,
                "observations": [],
                "observation_ids": [],
            }
        eff_project, proj_err = self._effective_project(project)
        if proj_err is not None or eff_project is None:
            return {
                "ok": False,
                "offline": False,
                "error": proj_err,
                "observations": [],
                "observation_ids": [],
            }

        if anchor is not None and (isinstance(anchor, bool) or not isinstance(anchor, int) or anchor <= 0):
            return {
                "ok": False,
                "offline": False,
                "error": "invalid_anchor",
                "observations": [],
                "observation_ids": [],
            }

        has_anchor = anchor is not None
        trimmed_query = (query or "").strip() if query is not None else ""
        if has_anchor == bool(trimmed_query):
            return {
                "ok": False,
                "offline": False,
                "error": "timeline_requires_anchor_xor_query",
                "observations": [],
                "observation_ids": [],
            }

        params: dict[str, str] = {
            "project": eff_project,
            "depth_before": str(max(0, int(depth_before))),
            "depth_after": str(max(0, int(depth_after))),
        }
        if has_anchor:
            params["anchor"] = str(anchor)
        else:
            params["query"] = trimmed_query

        qs = urllib.parse.urlencode(params)
        res = self._request_json("GET", f"/api/timeline?{qs}", include_auth=True)
        if not res["ok"]:
            return {**res, "observations": [], "observation_ids": []}

        data = res["data"]
        if not isinstance(data, dict):
            return {
                "ok": False,
                "offline": False,
                "error": "invalid_timeline_payload",
                "observations": [],
                "observation_ids": [],
            }
        # Fail closed on isError before parsing any IDs from error prose.
        if data.get("isError") is True:
            return {
                "ok": False,
                "offline": False,
                "error": "timeline_worker_error",
                "observations": [],
                "observation_ids": [],
            }

        resp_project = data.get("project")
        if resp_project is not None and (
            not isinstance(resp_project, str) or resp_project.strip() != eff_project
        ):
            return {
                "ok": True,
                "offline": False,
                "observations": [],
                "observation_ids": [],
            }

        raw_obs = data.get("observations") if isinstance(data.get("observations"), list) else []
        obs = filter_project_rows(raw_obs, eff_project)
        obs_ids: list[int] = []
        allowed_id_set: set[int] = set()
        for row in obs:
            row_id = row.get("id")
            if isinstance(row_id, int) and not isinstance(row_id, bool) and row_id > 0:
                allowed_id_set.add(row_id)
                if row_id not in obs_ids:
                    obs_ids.append(row_id)

        rejected_ids: set[int] = set()
        for row in raw_obs:
            if not isinstance(row, dict):
                continue
            row_id = row.get("id")
            if (
                isinstance(row_id, int)
                and not isinstance(row_id, bool)
                and row_id > 0
                and row_id not in allowed_id_set
            ):
                rejected_ids.add(row_id)

        content_blocks: list[str] = []
        if isinstance(data.get("content"), list):
            for block in data["content"]:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    content_blocks.append(block["text"])
        elif isinstance(data.get("content"), str):
            content_blocks.append(data["content"])

        for block_text in content_blocks:
            for parsed_id in parse_structural_timeline_ids(block_text):
                if parsed_id not in obs_ids and parsed_id not in rejected_ids:
                    obs_ids.append(parsed_id)

        return {
            "ok": True,
            "offline": False,
            "observations": obs,
            "observation_ids": obs_ids,
        }

    def observations_batch(
        self,
        ids: Sequence[int],
        *,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /api/observations/batch`` with ``countAccess: false`` and project filtering."""
        if not self.config.enabled:
            return {"ok": False, "disabled": True, "offline": False, "observations": []}
        eff_project, proj_err = self._effective_project(project)
        if proj_err is not None or eff_project is None:
            return {"ok": False, "offline": False, "error": proj_err, "observations": []}

        clean_ids: list[int] = []
        for obs_id in ids:
            if (
                isinstance(obs_id, int)
                and not isinstance(obs_id, bool)
                and obs_id > 0
                and obs_id not in clean_ids
            ):
                clean_ids.append(obs_id)
        if not clean_ids:
            return {"ok": True, "offline": False, "observations": []}

        res = self._request_json(
            "POST",
            "/api/observations/batch",
            body={"ids": clean_ids, "countAccess": False, "project": eff_project},
            include_auth=True,
        )
        if not res["ok"]:
            return {**res, "observations": []}

        data = res["data"]
        if isinstance(data, list):
            obs_raw = data
        elif isinstance(data, dict) and isinstance(data.get("observations"), list):
            obs_raw = data["observations"]
        else:
            return {
                "ok": False,
                "offline": False,
                "error": "invalid_batch_payload",
                "observations": [],
            }
        return {
            "ok": True,
            "offline": False,
            "observations": filter_project_rows(obs_raw, eff_project),
        }


def recall_vault_context(
    query: str,
    *,
    config: ClaudeMemConfig | None = None,
    limit: int = 5,
    include_timeline: bool = False,
) -> dict[str, Any]:
    """Opt-in read-only 3-step progressive disclosure recall for Kwipu knowledge queries."""
    client = ClaudeMemClient(config)
    sem = client.semantic_context(query, limit=limit)
    if not sem.get("ok") or not include_timeline:
        return sem

    observations = list(sem.get("observations") or [])
    if observations and isinstance(observations[0].get("id"), int):
        tl = client.timeline(anchor=observations[0]["id"])
        ids = tl.get("observation_ids") or []
        if tl.get("ok") and ids:
            batch = client.observations_batch(ids[:limit])
            if batch.get("ok") and batch.get("observations"):
                return {
                    **sem,
                    "observations": batch["observations"],
                    "timeline_ids": ids,
                }
    return sem


__all__ = [
    "DEFAULT_TIMEOUT_SECONDS",
    "DEFAULT_WORKER_URL",
    "MAX_RESPONSE_BYTES",
    "SEMANTIC_MIN_QUERY_LEN",
    "USER_AGENT",
    "ClaudeMemClient",
    "ClaudeMemConfig",
    "derive_project_id",
    "filter_project_rows",
    "is_loopback_host",
    "parse_structural_timeline_ids",
    "recall_vault_context",
    "resolve_kwipu_claude_mem_config",
    "validate_project",
    "validate_worker_url",
]
