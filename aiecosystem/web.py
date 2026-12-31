"""Pure-stdlib Web & HTTP tools (web_fetch with HTML-to-text extraction and http_request)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from html.parser import HTMLParser
from typing import Any

from .agent import Tool
from .types import AIEcosystemError


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.title: str = ""
        self._in_title = False
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        clean = " ".join(data.split())
        if not clean:
            return
        if self._in_title and not self.title:
            self.title = clean
        self._parts.append(clean + " ")

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [ln.strip() for ln in raw.splitlines()]
        return "\n".join(ln for ln in lines if ln)


def web_fetch(
    url: str,
    *,
    max_chars: int = 12000,
    timeout: float = 15.0,
    user_agent: str = "AIEcosystem-Agent/0.1",
) -> dict[str, Any]:
    """Fetch a web page or JSON endpoint and return extracted readable text."""
    if not url.startswith(("http://", "https://")):
        raise AIEcosystemError(f"Unsupported URL scheme: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": user_agent}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            ctype = resp.headers.get("Content-Type", "")
            raw_bytes = resp.read(max(1024, max_chars * 8))
    except urllib.error.URLError as exc:
        raise AIEcosystemError(f"web_fetch failed for {url}: {exc}") from exc

    body = raw_bytes.decode("utf-8", errors="replace")
    title = ""
    if "html" in ctype.lower() or "<html" in body[:512].lower():
        parser = _TextExtractor()
        parser.feed(body)
        text = parser.get_text()
        title = parser.title
    else:
        text = body
    if len(text) > max_chars:
        text = text[:max_chars] + "\n...[truncated]"
    return {
        "url": url,
        "status": status,
        "content_type": ctype,
        "title": title,
        "text": text,
    }


def http_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: str | dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Perform a pure-stdlib HTTP request and return status, headers, and body."""
    if not url.startswith(("http://", "https://")):
        raise AIEcosystemError(f"Unsupported URL scheme: {url}")
    hdrs = {"User-Agent": "AIEcosystem-Agent/0.1", **(headers or {})}
    data_bytes: bytes | None = None
    if isinstance(body, dict):
        data_bytes = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    elif isinstance(body, str):
        data_bytes = body.encode("utf-8")

    req = urllib.request.Request(url, data=data_bytes, headers=hdrs, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(65536).decode("utf-8", errors="replace")
            return {
                "url": url,
                "status": getattr(resp, "status", 200),
                "body": raw,
            }
    except urllib.error.HTTPError as exc:
        return {
            "url": url,
            "status": exc.code,
            "body": exc.read().decode("utf-8", errors="replace"),
        }
    except urllib.error.URLError as exc:
        raise AIEcosystemError(f"http_request failed for {url}: {exc}") from exc


def web_tools() -> list[Tool]:
    """Return built-in pure-stdlib web_fetch and http_request Tools for Agents."""
    return [
        Tool(
            name="web_fetch",
            description="Fetch a URL and extract clean readable text (HTML stripped).",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer"},
                },
                "required": ["url"],
            },
            fn=lambda url, max_chars=12000: web_fetch(url, max_chars=max_chars),
        ),
        Tool(
            name="http_request",
            description="Perform an HTTP request (GET/POST/PUT/DELETE) to a URL.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "method": {"type": "string"},
                    "headers": {"type": "object"},
                    "body": {"type": "string"},
                },
                "required": ["url"],
            },
            fn=lambda url, method="GET", headers=None, body=None: http_request(
                url, method=method, headers=headers, body=body
            ),
        ),
    ]
