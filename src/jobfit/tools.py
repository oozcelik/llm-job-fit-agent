"""Tools the agent can call, and the page fetchers behind them.

Two fetchers share one interface:
  * LiveFetcher     - fetches the real page over HTTP (for everyday use).
  * SnapshotFetcher - replays a saved copy of the page (for the evaluation).
    Job pages change and disappear, so an evaluation that hits the live web
    is not reproducible. Snapshots freeze the input; only the model varies.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

from .schema import VERDICT_SCHEMA

MAX_PAGE_CHARS = 40_000


@dataclass
class FetchResult:
    requested_url: str
    final_url: str
    status_code: int
    text: str

    def to_tool_text(self) -> str:
        redirected = self.final_url.rstrip("/") != self.requested_url.rstrip("/")
        header = {
            "requested_url": self.requested_url,
            "final_url": self.final_url,
            "redirected": redirected,
            "http_status": self.status_code,
        }
        body = self.text[:MAX_PAGE_CHARS]
        if len(self.text) > MAX_PAGE_CHARS:
            body += f"\n[... page cut at {MAX_PAGE_CHARS} characters]"
        return json.dumps(header) + "\n\n" + body


class Fetcher(Protocol):
    def fetch(self, url: str) -> FetchResult: ...


_SCRIPT_RE = re.compile(r"<(script|style|noscript)\b.*?</\1>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"[ \t]+")


def html_to_text(raw: str) -> str:
    """Very small HTML-to-text step. Good enough for job pages; no extra deps."""
    raw = _SCRIPT_RE.sub(" ", raw)
    raw = re.sub(r"<(br|/p|/div|/li|/h\d)\b[^>]*>", "\n", raw, flags=re.I)
    text = html.unescape(_TAG_RE.sub(" ", raw))
    lines = [_WS_RE.sub(" ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


class LiveFetcher:
    def __init__(self, timeout: float = 20.0):
        self.client = httpx.Client(
            follow_redirects=True,
            timeout=timeout,
            headers={"User-Agent": "jobfit-agent/0.1 (research prototype)"},
        )

    def fetch(self, url: str) -> FetchResult:
        r = self.client.get(url)
        return FetchResult(url, str(r.url), r.status_code, html_to_text(r.text))


class SnapshotFetcher:
    """Serves saved pages. `index` maps a URL to a snapshot record:

    {"file": "snapshots/abc.txt", "final_url": "...", "http_status": 200}
    """

    def __init__(self, root: Path, index: dict[str, dict[str, Any]]):
        self.root = Path(root)
        self.index = index

    def fetch(self, url: str) -> FetchResult:
        rec = self.index.get(url)
        if rec is None:
            return FetchResult(url, url, 404, "Not found (no snapshot for this URL).")
        text = (self.root / rec["file"]).read_text(encoding="utf-8")
        if rec["file"].endswith((".html", ".htm")):
            text = html_to_text(text)
        return FetchResult(url, rec.get("final_url", url), int(rec.get("http_status", 200)), text)


# ---- Tool definitions sent to Claude ---------------------------------------

TOOLS: list[dict[str, Any]] = [
    {
        "name": "fetch_page",
        "description": (
            "Fetch a web page and return its visible text, plus the final URL after redirects "
            "and the HTTP status. Use it on the job posting link. You may also use it on the "
            "employer's own careers page if the first page is a job board copy."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"url": {"type": "string", "description": "Absolute http(s) URL."}},
            "required": ["url"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_candidate_profile",
        "description": "Return the candidate's CV / profile as plain text.",
        "strict": True,
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "submit_verdict",
        "description": (
            "Submit the final verdict. Call this exactly once, after you have read the posting "
            "and the candidate profile. This ends the task."
        ),
        "strict": True,
        "input_schema": VERDICT_SCHEMA,
    },
]


class ToolBox:
    """Runs the tools Claude asks for. Keeps a per-run cap on page fetches."""

    def __init__(self, fetcher: Fetcher, profile_text: str, max_fetches: int = 4):
        self.fetcher = fetcher
        self.profile_text = profile_text
        self.max_fetches = max_fetches
        self.fetches = 0

    def run(self, name: str, args: dict[str, Any]) -> tuple[str, bool]:
        """Return (result_text, is_error)."""
        if name == "fetch_page":
            url = str(args.get("url", ""))
            if not url.startswith(("http://", "https://")):
                return "Error: url must start with http:// or https://", True
            if self.fetches >= self.max_fetches:
                return f"Error: fetch limit ({self.max_fetches}) reached. Decide with what you have.", True
            self.fetches += 1
            try:
                return self.fetcher.fetch(url).to_tool_text(), False
            except httpx.HTTPError as e:
                return f"Error fetching {url}: {type(e).__name__}: {e}", True
        if name == "read_candidate_profile":
            return self.profile_text, False
        return f"Error: unknown tool {name!r}", True
