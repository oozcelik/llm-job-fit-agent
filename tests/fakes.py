"""A stand-in for the Anthropic client, so the loop and the evaluation can be tested offline."""

from __future__ import annotations

import itertools
import re
from types import SimpleNamespace as NS
from typing import Any, Callable

_ids = itertools.count()


def tool_use(name: str, inp: dict[str, Any]) -> NS:
    return NS(type="tool_use", id=f"toolu_{next(_ids)}", name=name, input=inp)


def text(t: str) -> NS:
    return NS(type="text", text=t)


def response(content: list[NS], stop_reason: str = "tool_use") -> NS:
    return NS(content=content, stop_reason=stop_reason, usage=NS(input_tokens=100, output_tokens=20, cache_read_input_tokens=0))


class ScriptedClient:
    """Replies with responses produced by `script(call_index, kwargs)`; records every request."""

    def __init__(self, script: Callable[[int, dict[str, Any]], NS]):
        self.script = script
        self.calls: list[dict[str, Any]] = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        # Snapshot the history: the agent keeps appending to the same list.
        kwargs = dict(kwargs, messages=list(kwargs["messages"]))
        self.calls.append(kwargs)
        return self.script(len(self.calls) - 1, kwargs)


def oracle_client(answers: dict[str, tuple[str, str]]) -> ScriptedClient:
    """A fake model that reads the page and profile, then answers from `answers[url]`.

    Works per conversation (looks at the messages, not a global counter), so it is
    safe to share across threads.
    """

    def script(_i, kw):
        msgs = kw["messages"]
        url = re.search(r"Job posting link: (\S+)", msgs[0]["content"]).group(1)
        if len(msgs) == 1:
            return response([tool_use("fetch_page", {"url": url}), tool_use("read_candidate_profile", {})])
        status, fit = answers[url]
        return response(
            [
                tool_use(
                    "submit_verdict",
                    {
                        "posting_status": status,
                        "status_evidence": "fake",
                        "fit": fit,
                        "matched_requirements": [],
                        "missing_requirements": [],
                        "summary": "fake",
                    },
                )
            ]
        )

    return ScriptedClient(script)
