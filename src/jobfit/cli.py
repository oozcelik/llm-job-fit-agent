"""Check one job link from the command line.

    jobfit https://example.com/jobs/123 --profile my_cv.txt
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .agent import DEFAULT_MODEL, JobFitAgent, list_prompts
from .tools import LiveFetcher, ToolBox


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Check if a job posting is open and how well a CV fits it.")
    p.add_argument("url")
    p.add_argument("--profile", type=Path, required=True, help="Plain-text CV / profile file")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--prompt", default="v2_rubric", choices=list_prompts())
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    a = p.parse_args(argv)

    agent = JobFitAgent(model=a.model, prompt_version=a.prompt, effort=a.effort)
    rec = agent.run(a.url, ToolBox(LiveFetcher(), a.profile.read_text(encoding="utf-8")))
    print(json.dumps(asdict(rec), indent=2, default=str))
    return 0 if rec.verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
