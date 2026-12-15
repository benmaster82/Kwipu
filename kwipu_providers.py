"""Availability probe for the existing Pithos OpenAI-compatible API."""
from __future__ import annotations

import json
from urllib import error, request


def probe_pithos(model: str, base_url: str, timeout: float) -> dict:
    result = {
        "status": "error", "reachable": False, "endpoint": base_url,
        "models": [{"name": model, "available": False}], "detail": None,
    }
    try:
        with request.urlopen(f"{base_url}/models", timeout=timeout) as response:
            result["reachable"] = True
            payload = json.loads(response.read().decode("utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise ValueError("Invalid model list")
        available = any(isinstance(item, dict) and item.get("id") == model for item in payload["data"])
        result["models"][0]["available"] = available
        result["status"] = "ok" if available else "error"
        if not available:
            result["detail"] = "Configured model is not reported by Pithos /v1/models."
    except error.HTTPError as exc:
        result["reachable"] = True
        result["detail"] = f"Pithos returned HTTP {exc.code}."
    except (ValueError, UnicodeDecodeError):
        result["detail"] = "Pithos returned an invalid model-list response."
    except (error.URLError, TimeoutError, OSError):
        result["detail"] = "Pithos endpoint is not reachable."
    return result
