"""The job-fit agent: a hand-written tool-use loop on the Claude Messages API.

The loop is written out (rather than using an SDK helper) so every step is
visible and can be logged for the evaluation: which tools were called, how
many turns it took, and what it cost in tokens.
"""

from __future__ import annotations

import time
from importlib import resources
from typing import Any

import anthropic

from .schema import RunRecord, Verdict
from .tools import TOOLS, ToolBox

DEFAULT_MODEL = "claude-opus-5-5"

# Server-side refusal fallbacks exist for these model families only.
_FALLBACK_MODELS = ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5")
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


def load_prompt(version: str) -> str:
    """Load prompts/<version>.md, e.g. 'v2_rubric'."""
    return resources.files("jobfit.prompts").joinpath(f"{version}.md").read_text(encoding="utf-8")


def list_prompts() -> list[str]:
    return sorted(p.name[:-3] for p in resources.files("jobfit.prompts").iterdir() if p.name.endswith(".md"))


class JobFitAgent:
    def __init__(
        self,
        client: Any | None = None,
        model: str = DEFAULT_MODEL,
        prompt_version: str = "v2_rubric",
        effort: str = "medium",
        max_turns: int = 8,
        max_tokens: int = 16_000,
        use_fallbacks: bool = True,
    ):
        self.client = client if client is not None else anthropic.Anthropic()
        self.model = model
        self.prompt_version = prompt_version
        self.system = load_prompt(prompt_version)
        self.effort = effort
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.use_fallbacks = use_fallbacks and model.startswith(_FALLBACK_MODELS)

    def _create(self, messages: list[dict[str, Any]]):
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system,
            tools=TOOLS,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
        )
        if self.use_fallbacks:
            kwargs["betas"] = [_FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return self.client.beta.messages.create(**kwargs)

    def run(self, url: str, toolbox: ToolBox, as_of: str | None = None) -> RunRecord:
        rec = RunRecord(verdict=None, model=self.model, prompt_version=self.prompt_version)
        task = f"Job posting link: {url}"
        if as_of:
            task += f"\nToday's date: {as_of}"
        messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
        nudged = False
        t0 = time.monotonic()

        try:
            while rec.turns < self.max_turns:
                rec.turns += 1
                resp = self._create(messages)
                u = resp.usage
                rec.input_tokens += u.input_tokens or 0
                rec.output_tokens += u.output_tokens or 0
                rec.cache_read_tokens += getattr(u, "cache_read_input_tokens", 0) or 0

                if resp.stop_reason == "refusal":
                    rec.error = "refusal"
                    break
                if resp.stop_reason == "max_tokens":
                    rec.error = "max_tokens"
                    break

                # Keep the full content (thinking blocks included) in the history.
                messages.append({"role": "assistant", "content": resp.content})
                tool_uses = [b for b in resp.content if b.type == "tool_use"]

                if not tool_uses:
                    # The model stopped without a verdict: ask once, then give up.
                    if nudged:
                        rec.error = "no_verdict"
                        break
                    nudged = True
                    messages.append({"role": "user", "content": "Please call submit_verdict now."})
                    continue

                results = []
                done = False
                for b in tool_uses:
                    rec.tool_calls.append({"name": b.name, "input": b.input})
                    if b.name == "submit_verdict":
                        try:
                            rec.verdict = Verdict.from_dict(b.input)
                            done = True
                            results.append({"type": "tool_result", "tool_use_id": b.id, "content": "Recorded."})
                        except ValueError as e:
                            results.append(
                                {"type": "tool_result", "tool_use_id": b.id, "content": f"Error: {e}", "is_error": True}
                            )
                        continue
                    text, is_err = toolbox.run(b.name, b.input)
                    r = {"type": "tool_result", "tool_use_id": b.id, "content": text}
                    if is_err:
                        r["is_error"] = True
                    results.append(r)
                if done:
                    break
                # All results for one assistant turn go back in a single user message.
                messages.append({"role": "user", "content": results})
            else:
                rec.error = "max_turns"
        except anthropic.APIStatusError as e:
            rec.error = f"api_error_{e.status_code}"
        except anthropic.APIConnectionError:
            rec.error = "api_connection_error"

        rec.latency_s = time.monotonic() - t0
        return rec
