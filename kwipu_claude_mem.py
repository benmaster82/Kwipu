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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

USER_AGENT = "claude-mem-kwipu/0.1.0"
DEFAULT_WORKER_URL = "http://127.0.0.1:37777"
DEFAULT_TIMEOUT_SECONDS = 2.0
MAX_RESPONSE_BYTES = 1_048_576  # 1 MiB response ceiling
SEMANTIC_MIN_QUERY_LEN = 20
MAX_JSON_DEPTH = 64
MAX_JSON_INT_DIGITS = 4300
MAX_OBS_ID_DIGITS = 20

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_PROJECT_SLUG_RE = re.compile(r"[^a-z0-9]+")

# Structural observation IDs only; ignores "User Prompt #<n>" headings and inline prose "#<n>".
_STRUCTURAL_OBS_ID_RE = re.compile(
    r"(?m)^(?:\|\s*#(?P<table>\d{1,20})\s*\||(?:Observation|ID)\s+#(?P<label>\d{1,20})\b)"
)
_SEMANTIC_INDEX_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+\.)\s*(?:\*\*|\[)?#(\d{1,20})\b")
_USER_PROMPT_HEADING_RE = re.compile(
    r"(?i)^\s*(?:(?:#+\s+|💬\s*|\*\*\s*){0,3})User\s+Prompt\s+#\d+\b"
)
_WORKER_OBS_SECTION_RE = re.compile(
    r"(?i)^\s*(?:#{1,6}\s+(?:(?:💬|📋|🔍|🧠|⏱️?)\s*)?"
    r"(?:Observations?|Timeline|Relevant\s+(?:Observations?|Past\s+Work|Context|Memories)|"
    r"Context\s+Timeline|Memory\s+Timeline)\b"
    r"|(?:#{1,6}\s+|\*\*\s*)?(?:Observation|ID)\s+#\d+\b)"
)
_TABLE_SEP_RE = re.compile(r"^\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?$")
_TABLE_CELL_ID_RE = re.compile(r"^(?:\*\*|\[)?#(\d{1,20})(?:\*\*|\])?$")
_WORKER_TABLE_META_COLS = frozenset(
    {"title", "time", "date", "type", "summary", "read", "work", "t", "tokens", "created", "observation"}
)
_SECURITY_REFUSAL_PREFIXES = (
    "redirect_disallowed_",
    "response_too_large",
    "invalid_content_length",
    "invalid_json",
    "truncated_response",
    "http_error_401",
    "http_error_403",
    "protocol_error",
    "invalid_worker_url",
    "remote_worker_disallowed",
    "remote_https_required",
    "invalid_token",
)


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
    token: str | None = field(default=None, repr=False)
    allow_remote: bool = False
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


def _truthy_env(value: str | None) -> bool:
    return value is not None and value.strip().lower() in {"1", "true", "yes", "on"}


def claude_mem_enabled(*, env: Mapping[str, str] | None = None) -> bool:
    """Return whether the process has opted in to Claude-Mem reads."""
    source = os.environ if env is None else env
    return _truthy_env(source.get("KWIPU_CLAUDE_MEM_ENABLED") or source.get("CLAUDE_MEM_ENABLED"))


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
    if not hostname or "%" in hostname:
        return False
    host = hostname.strip().lower()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    host = host.rstrip(".")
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
        or parsed.path not in ("", "/")
        or bool(parsed.query)
        or bool(parsed.fragment)
        or not parsed.netloc
        or not parsed.hostname
        or "%" in parsed.netloc
    ):
        return None, "invalid_worker_url"

    if not is_loopback_host(parsed.hostname):
        if not allow_remote:
            return None, "remote_worker_disallowed"
        if scheme != "https":
            return None, "remote_https_required"

    normalized = urllib.parse.urlunsplit(
        (scheme, parsed.netloc, "", "", "")
    )
    return normalized, None


def _validate_token(raw_token: str | None) -> tuple[str, bool]:
    if raw_token is None:
        return "", True
    if not isinstance(raw_token, str) or _CTRL_RE.search(raw_token):
        return "", False
    cleaned = raw_token.strip()
    if not cleaned:
        return "", True
    if not cleaned.isascii() or any(ord(ch) < 33 or ord(ch) == 127 for ch in cleaned):
        return "", False
    return cleaned, True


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
    enabled = claude_mem_enabled(env=source)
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


def _bounded_obs_id(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if 1 <= raw < 10**MAX_OBS_ID_DIGITS else None
    if isinstance(raw, str):
        s = raw.strip()
        if not s or not s.isascii() or not s.isdigit() or len(s) > MAX_OBS_ID_DIGITS:
            return None
        val = int(s)
        return val if val > 0 else None
    return None


def _bounded_parse_int(raw: str) -> int:
    digits = raw.removeprefix("-")
    if len(digits) > MAX_JSON_INT_DIGITS:
        raise ValueError("json_integer_too_large")
    return int(raw)


def _reject_non_finite_constant(val: str) -> Any:
    raise ValueError(f"non_finite_json_constant:{val}")


def _check_json_depth(value: Any, max_depth: int = MAX_JSON_DEPTH) -> None:
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > max_depth:
            raise ValueError("json_depth_exceeded")
        if isinstance(current, dict):
            for v in current.values():
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        elif isinstance(current, list):
            for v in current:
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))


def _is_payload_refusal(data: Any) -> bool:
    if not isinstance(data, Mapping):
        return False
    return data.get("isError") is True or data.get("ok") is False or data.get("success") is False


def _is_security_refusal(err: str | None) -> bool:
    if not err:
        return False
    return any(err == p or err.startswith(p) for p in _SECURITY_REFUSAL_PREFIXES)


def filter_project_rows(
    rows: Sequence[Any],
    expected_project: str,
    *,
    require_id: bool = False,
) -> list[dict[str, Any]]:
    """Keep only dict rows whose ``project`` exactly matches ``expected_project``."""
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_proj = row.get("project")
        if isinstance(row_proj, str) and row_proj.strip() == expected_project:
            if require_id and _bounded_obs_id(row.get("id")) is None:
                continue
            filtered.append(row)
    return filtered


def _is_worker_timeline_table_header(stripped_line: str) -> int | None:
    if not stripped_line.startswith("|") or _TABLE_SEP_RE.match(stripped_line):
        return None
    cells = [c.strip() for c in stripped_line.strip("|").split("|")]
    header_idx = next(
        (idx for idx, cell in enumerate(cells) if cell.lower() in {"id", "#"}),
        None,
    )
    if header_idx is not None and any(c.lower() in _WORKER_TABLE_META_COLS for c in cells):
        return header_idx
    return None


def render_verified_context(
    observations: Sequence[Mapping[str, Any]],
    expected_project: str,
) -> str:
    """Build context strictly from observations whose ``project`` matches ``expected_project``."""
    verified = filter_project_rows(observations, expected_project)
    if not verified:
        return ""
    lines: list[str] = []
    for obs in verified:
        obs_id = _bounded_obs_id(obs.get("id"))
        prefix = f"- #{obs_id}" if obs_id is not None else "-"
        title = str(obs.get("title") or "").strip()
        subtitle = str(obs.get("subtitle") or "").strip()
        body = str(obs.get("narrative") or obs.get("text") or "").strip()
        created = str(obs.get("created_at") or obs.get("date") or "").strip()[:10]
        header_parts: list[str] = [prefix]
        if title:
            header_parts.append(title)
        if subtitle and subtitle != title:
            header_parts.append(f"— {subtitle}")
        if created:
            header_parts.append(f"({created})")
        header = " ".join(header_parts)
        if body and body != title:
            lines.append(f"{header}\n  {body}" if title else f"{header}: {body}")
        else:
            lines.append(header)
    return "\n".join(lines)


def parse_structural_semantic_ids(content: str) -> list[int]:
    """Extract leading observation IDs from semantic index lines or structural tables.

    Ignores ``User Prompt #<n>`` multiline blocks and inline prose ``#123`` mentions.
    """
    if not content:
        return []
    ids: list[int] = []
    seen: set[int] = set()
    in_user_prompt = False
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _USER_PROMPT_HEADING_RE.match(line):
            in_user_prompt = True
            continue
        if in_user_prompt:
            if _is_worker_timeline_table_header(stripped) is not None or _WORKER_OBS_SECTION_RE.match(line):
                in_user_prompt = False
            else:
                continue
        sem_match = _SEMANTIC_INDEX_LINE_RE.match(line)
        if sem_match is not None:
            obs_id = _bounded_obs_id(sem_match.group(1))
            if obs_id is not None and obs_id not in seen:
                seen.add(obs_id)
                ids.append(obs_id)
            continue
        if stripped.startswith("|") and not _TABLE_SEP_RE.match(stripped):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if cells:
                cell_match = _TABLE_CELL_ID_RE.match(cells[0])
                if cell_match is not None:
                    obs_id = _bounded_obs_id(cell_match.group(1))
                    if obs_id is not None and obs_id not in seen:
                        seen.add(obs_id)
                        ids.append(obs_id)
            continue
        for match in _STRUCTURAL_OBS_ID_RE.finditer(line):
            raw = match.group("table") or match.group("label")
            obs_id = _bounded_obs_id(raw)
            if obs_id is not None and obs_id not in seen:
                seen.add(obs_id)
                ids.append(obs_id)
    return ids


def _extract_verified_ids(rows: Sequence[Mapping[str, Any]]) -> list[int]:
    ids: list[int] = []
    seen: set[int] = set()
    for row in rows:
        raw_id = row.get("id")
        obs_id = _bounded_obs_id(raw_id) if isinstance(raw_id, int) and not isinstance(raw_id, bool) else None
        if obs_id is not None and obs_id not in seen:
            seen.add(obs_id)
            ids.append(obs_id)
    return ids


def parse_structural_timeline_ids(content: str) -> list[int]:
    """Extract observation IDs from structural positions only (never prose or User Prompt blocks)."""
    if not content:
        return []
    ids: list[int] = []
    seen: set[int] = set()
    in_user_prompt = False
    table_id_col: int | None = None

    for line in content.splitlines():
        stripped = line.strip()
        if not stripped:
            table_id_col = None
            continue
        if _USER_PROMPT_HEADING_RE.match(line):
            in_user_prompt = True
            table_id_col = None
            continue
        header_idx = _is_worker_timeline_table_header(stripped)
        if in_user_prompt:
            if header_idx is not None:
                in_user_prompt = False
                table_id_col = header_idx
                continue
            if _WORKER_OBS_SECTION_RE.match(line):
                in_user_prompt = False
            else:
                continue

        if stripped.startswith("|"):
            if _TABLE_SEP_RE.match(stripped):
                continue
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if header_idx is not None:
                table_id_col = header_idx
                continue
            if table_id_col is not None and table_id_col < len(cells):
                cell_match = _TABLE_CELL_ID_RE.match(cells[table_id_col])
                if cell_match is not None:
                    obs_id = _bounded_obs_id(cell_match.group(1))
                    if obs_id is not None and obs_id not in seen:
                        seen.add(obs_id)
                        ids.append(obs_id)
                continue

        table_id_col = None
        for match in _STRUCTURAL_OBS_ID_RE.finditer(line):
            raw = match.group("table") or match.group("label")
            obs_id = _bounded_obs_id(raw)
            if obs_id is not None and obs_id not in seen:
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
                raw_cl_values = (
                    resp.headers.get_all("Content-Length")
                    if hasattr(resp.headers, "get_all")
                    else ([resp.headers["Content-Length"]] if "Content-Length" in resp.headers else [])
                )
                expected_len: int | None = None
                if raw_cl_values:
                    if len(raw_cl_values) > 1:
                        return {"ok": False, "offline": False, "error": "invalid_content_length"}
                    token_cl = str(raw_cl_values[0]).strip()
                    if not token_cl or not token_cl.isascii() or not token_cl.isdigit():
                        return {"ok": False, "offline": False, "error": "invalid_content_length"}
                    normalized_cl = token_cl.lstrip("0") or "0"
                    if len(normalized_cl) > MAX_OBS_ID_DIGITS:
                        return {"ok": False, "offline": False, "error": "response_too_large"}
                    expected_len = int(normalized_cl)
                    if expected_len > MAX_RESPONSE_BYTES:
                        return {"ok": False, "offline": False, "error": "response_too_large"}

                raw = resp.read(MAX_RESPONSE_BYTES + 1)
                if len(raw) > MAX_RESPONSE_BYTES:
                    return {"ok": False, "offline": False, "error": "response_too_large"}
                if expected_len is not None and len(raw) != expected_len:
                    return {"ok": False, "offline": True, "error": "truncated_response"}

                decoded = raw.decode("utf-8")
                payload = json.loads(
                    decoded,
                    parse_constant=_reject_non_finite_constant,
                    parse_int=_bounded_parse_int,
                )
                _check_json_depth(payload)
                return {"ok": True, "offline": False, "status": status, "data": payload}
        except urllib.error.HTTPError as exc:
            code = exc.code
            exc.close()
            if 300 <= code < 400:
                return {
                    "ok": False,
                    "offline": False,
                    "status": code,
                    "error": f"redirect_disallowed_{code}",
                }
            return {
                "ok": False,
                "offline": code >= 500,
                "status": code,
                "error": f"http_error_{code}",
            }
        except (urllib.error.URLError, TimeoutError, OSError, http.client.IncompleteRead) as exc:
            return {"ok": False, "offline": True, "error": f"transport_error:{type(exc).__name__}"}
        except http.client.HTTPException as exc:
            return {"ok": False, "offline": False, "error": f"protocol_error:{type(exc).__name__}"}
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
            return {"ok": False, "offline": False, "error": f"invalid_json:{type(exc).__name__}"}

    def health(self) -> dict[str, Any]:
        """Call ``GET /api/health`` with zero auth headers."""
        if not self.config.enabled:
            return {"ok": False, "disabled": True, "offline": False}
        res = self._request_json("GET", "/api/health", include_auth=False)
        if not res["ok"]:
            return res
        data = res.get("data")
        if not isinstance(data, Mapping) or _is_payload_refusal(data) or data.get("healthy") is False:
            return {"ok": False, "offline": False, "error": "unhealthy_payload"}
        status_val = data.get("status")
        confirmed = (
            data.get("ok") is True
            or data.get("success") is True
            or data.get("healthy") is True
            or (isinstance(status_val, str) and status_val.strip().lower() in {"ok", "healthy", "ready"})
        )
        if not confirmed:
            return {"ok": False, "offline": False, "error": "unconfirmed_health_status"}
        return {"ok": True, "offline": False, "health": data}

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
        if not isinstance(data, dict) or _is_payload_refusal(data):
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

    def _semantic_context_stage(
        self,
        query: str,
        *,
        limit: int = 10,
        project: str | None = None,
        hydrate_batch: bool = True,
    ) -> dict[str, Any]:
        """Execute semantic recall stage, enforcing strict project verification on context."""
        if not self.config.enabled:
            return {
                "ok": False,
                "disabled": True,
                "offline": False,
                "context": "",
                "count": 0,
                "observations": [],
                "observation_ids": [],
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
                "observation_ids": [],
            }

        trimmed = (query or "").strip()
        bounded_limit = max(1, min(int(limit), 100))
        if not trimmed:
            return {
                "ok": True,
                "offline": False,
                "context": "",
                "count": 0,
                "observations": [],
                "observation_ids": [],
            }

        if len(trimmed) < SEMANTIC_MIN_QUERY_LEN:
            fallback = self.search(trimmed, limit=bounded_limit, project=eff_project)
            fb_obs = list(fallback.get("observations") or [])
            return {
                **fallback,
                "fallback": "search",
                "context": render_verified_context(fb_obs, eff_project),
                "count": len(fb_obs),
                "observation_ids": _extract_verified_ids(fb_obs),
            }

        res = self._request_json(
            "POST",
            "/api/context/semantic",
            body={
                "q": trimmed,
                "project": eff_project,
                "limit": bounded_limit,
                "format": "index",
            },
            include_auth=True,
        )
        if not res["ok"]:
            if _is_security_refusal(res.get("error")):
                return {
                    **res,
                    "context": "",
                    "count": 0,
                    "observations": [],
                    "observation_ids": [],
                }
            fallback = self.search(trimmed, limit=bounded_limit, project=eff_project)
            fb_obs = list(fallback.get("observations") or [])
            return {
                **fallback,
                "fallback": "search",
                "context": render_verified_context(fb_obs, eff_project),
                "count": len(fb_obs),
                "observation_ids": _extract_verified_ids(fb_obs),
            }
        if not isinstance(res.get("data"), dict) or _is_payload_refusal(res["data"]):
            fallback = self.search(trimmed, limit=bounded_limit, project=eff_project)
            fb_obs = list(fallback.get("observations") or [])
            return {
                **fallback,
                "fallback": "search",
                "context": render_verified_context(fb_obs, eff_project),
                "count": len(fb_obs),
                "observation_ids": _extract_verified_ids(fb_obs),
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
                "observation_ids": [],
            }

        raw_context = data.get("context") if isinstance(data.get("context"), str) else ""
        raw_count = data.get("count")
        reported_count = raw_count if isinstance(raw_count, int) and not isinstance(raw_count, bool) else 0
        obs_raw = data.get("observations") if isinstance(data.get("observations"), list) else []
        obs = filter_project_rows(obs_raw, eff_project)

        verified_obs_ids = _extract_verified_ids(obs)
        allowed_id_set = set(verified_obs_ids)
        rejected_ids: set[int] = set()
        for row in obs_raw:
            if not isinstance(row, dict):
                continue
            raw_id = row.get("id")
            row_id = _bounded_obs_id(raw_id) if isinstance(raw_id, int) and not isinstance(raw_id, bool) else None
            if row_id is not None and row_id not in allowed_id_set:
                rejected_ids.add(row_id)

        candidate_ids: list[int] = list(verified_obs_ids)
        seen_candidates = set(candidate_ids)

        hits_raw = data.get("hits") if isinstance(data.get("hits"), list) else []
        for hit in hits_raw:
            if not isinstance(hit, dict):
                continue
            hit_id = _bounded_obs_id(hit.get("id"))
            if hit_id is not None and hit_id not in seen_candidates and hit_id not in rejected_ids:
                seen_candidates.add(hit_id)
                candidate_ids.append(hit_id)

        for parsed_id in parse_structural_semantic_ids(raw_context):
            if parsed_id not in seen_candidates and parsed_id not in rejected_ids:
                seen_candidates.add(parsed_id)
                candidate_ids.append(parsed_id)

        # If a worker returned default {context, count} prose without index IDs and without
        # inline observation rows, fall back to lexical search so we still obtain verifiable IDs.
        if not candidate_ids and not obs_raw and (raw_context.strip() or reported_count > 0):
            search_fb = self.search(trimmed, limit=bounded_limit, project=eff_project)
            if search_fb.get("ok"):
                obs = list(search_fb.get("observations") or [])
                candidate_ids = _extract_verified_ids(obs)
                return {
                    "ok": True,
                    "offline": False,
                    "context": render_verified_context(obs, eff_project),
                    "count": len(obs),
                    "observations": obs,
                    "observation_ids": candidate_ids,
                }
            if _is_security_refusal(search_fb.get("error")):
                return {
                    **search_fb,
                    "context": "",
                    "count": 0,
                    "observations": [],
                    "observation_ids": [],
                }

        # Hydrate and project-verify candidate IDs via /api/observations/batch when not
        # already backed by inline project-verified observation rows.
        if hydrate_batch and candidate_ids and not obs:
            batch = self.observations_batch(candidate_ids[:bounded_limit], project=eff_project)
            if batch.get("ok"):
                obs = list(batch.get("observations") or [])
                candidate_ids = _extract_verified_ids(obs)
            elif _is_security_refusal(batch.get("error")):
                return {
                    **batch,
                    "context": "",
                    "count": 0,
                    "observations": [],
                    "observation_ids": [],
                }
            else:
                obs = []
                candidate_ids = []

        # Never pass raw worker-rendered context through unverified; always render from verified rows.
        verified_context = render_verified_context(obs, eff_project)
        return {
            "ok": True,
            "offline": False,
            "context": verified_context,
            "count": len(obs),
            "observations": obs,
            "observation_ids": candidate_ids,
        }

    def semantic_context(
        self,
        query: str,
        *,
        limit: int = 10,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /api/context/semantic`` when ``len(trimmed) >= 20``, else search fallback.

        The returned ``context`` is always built from observations whose ``project`` has
        been verified against the configured project (never raw unverified worker prose).
        """
        return self._semantic_context_stage(query, limit=limit, project=project, hydrate_batch=True)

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

        if anchor is not None and _bounded_obs_id(anchor) is None:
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
            raw_id = row.get("id")
            row_id = _bounded_obs_id(raw_id) if isinstance(raw_id, int) and not isinstance(raw_id, bool) else None
            if row_id is not None:
                allowed_id_set.add(row_id)
                if row_id not in obs_ids:
                    obs_ids.append(row_id)

        rejected_ids: set[int] = set()
        for row in raw_obs:
            if not isinstance(row, dict):
                continue
            raw_id = row.get("id")
            row_id = _bounded_obs_id(raw_id) if isinstance(raw_id, int) and not isinstance(raw_id, bool) else None
            if row_id is not None and row_id not in allowed_id_set:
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
            bounded_id = _bounded_obs_id(obs_id) if isinstance(obs_id, int) and not isinstance(obs_id, bool) else None
            if bounded_id is not None and bounded_id not in clean_ids:
                clean_ids.append(bounded_id)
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
        elif isinstance(data, dict) and not _is_payload_refusal(data) and isinstance(data.get("observations"), list):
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
            "observations": filter_project_rows(obs_raw, eff_project, require_id=True),
        }


def recall_vault_context(
    query: str,
    *,
    config: ClaudeMemConfig | None = None,
    limit: int = 5,
    include_timeline: bool = False,
) -> dict[str, Any]:
    """Opt-in read-only 3-step progressive disclosure recall for Kwipu knowledge queries.

    For queries with ``len(query.strip()) >= 20`` and ``include_timeline=True``,
    executes ``POST /api/context/semantic`` -> ``GET /api/timeline`` ->
    ``POST /api/observations/batch`` and builds ``context`` strictly from
    project-verified observations.
    """
    client = ClaudeMemClient(config)
    if not include_timeline:
        return client.semantic_context(query, limit=limit)

    sem = client._semantic_context_stage(query, limit=limit, hydrate_batch=False)
    if not sem.get("ok"):
        return sem

    eff_project, proj_err = client._effective_project(None)
    if proj_err is not None or eff_project is None:
        return sem

    candidate_ids: list[int] = list(sem.get("observation_ids") or [])
    if not candidate_ids:
        candidate_ids = _extract_verified_ids(sem.get("observations") or [])

    bounded_limit = max(1, min(int(limit), 100))
    if candidate_ids:
        first_id = candidate_ids[0]
        tl = client.timeline(anchor=first_id)
        tl_ids = list(tl.get("observation_ids") or []) if tl.get("ok") else []

        merged_ids: list[int] = []
        seen_ids: set[int] = set()
        for raw_id in [*candidate_ids, *tl_ids]:
            obs_id = _bounded_obs_id(raw_id) if isinstance(raw_id, int) and not isinstance(raw_id, bool) else None
            if obs_id is not None and obs_id not in seen_ids:
                seen_ids.add(obs_id)
                merged_ids.append(obs_id)

        batch = client.observations_batch(merged_ids[:bounded_limit])
        if batch.get("ok"):
            verified_obs = list(batch.get("observations") or [])
            verified_ids = _extract_verified_ids(verified_obs)
            verified_id_set = set(verified_ids)
            return {
                **sem,
                "observations": verified_obs,
                "observation_ids": verified_ids,
                "timeline_ids": [obs_id for obs_id in tl_ids if obs_id in verified_id_set],
                "context": render_verified_context(verified_obs, eff_project),
                "count": len(verified_obs),
            }
        if _is_security_refusal(batch.get("error")):
            return {
                **batch,
                "context": "",
                "count": 0,
                "observations": [],
                "observation_ids": [],
                "timeline_ids": [],
            }

    verified_fallback = filter_project_rows(sem.get("observations") or [], eff_project)
    return {
        **sem,
        "observations": verified_fallback,
        "observation_ids": _extract_verified_ids(verified_fallback),
        "context": render_verified_context(verified_fallback, eff_project),
        "count": len(verified_fallback),
    }


__all__ = [
    "DEFAULT_TIMEOUT_SECONDS",
    "DEFAULT_WORKER_URL",
    "MAX_RESPONSE_BYTES",
    "SEMANTIC_MIN_QUERY_LEN",
    "USER_AGENT",
    "ClaudeMemClient",
    "ClaudeMemConfig",
    "claude_mem_enabled",
    "derive_project_id",
    "filter_project_rows",
    "is_loopback_host",
    "parse_structural_semantic_ids",
    "parse_structural_timeline_ids",
    "recall_vault_context",
    "render_verified_context",
    "resolve_kwipu_claude_mem_config",
    "validate_project",
    "validate_worker_url",
]
