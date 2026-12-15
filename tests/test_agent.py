from pathlib import Path

from fakes import ScriptedClient, oracle_client, response, text, tool_use

from jobfit import JobFitAgent, list_prompts
from jobfit.tools import FetchResult, SnapshotFetcher, ToolBox, html_to_text

VERDICT = {
    "posting_status": "open",
    "status_evidence": "Apply button",
    "fit": "Good",
    "matched_requirements": ["Python"],
    "missing_requirements": ["SQL"],
    "summary": "ok",
}


class StubFetcher:
    def __init__(self):
        self.urls = []

    def fetch(self, url):
        self.urls.append(url)
        return FetchResult(url, url, 200, "Job text. Apply now.")


def make_toolbox():
    return ToolBox(StubFetcher(), "CV text")


def test_prompts_exist():
    assert {"v1_minimal", "v2_rubric"} <= set(list_prompts())


def test_happy_path_records_trace_and_tokens():
    client = oracle_client({"https://x.example/j": ("open", "Good")})
    tb = make_toolbox()
    rec = JobFitAgent(client=client).run("https://x.example/j", tb, as_of="2026-12-15")
    assert rec.verdict.posting_status == "open" and rec.verdict.fit == "Good"
    assert [c["name"] for c in rec.tool_calls] == ["fetch_page", "read_candidate_profile", "submit_verdict"]
    assert rec.turns == 2 and rec.input_tokens == 200
    assert tb.fetcher.urls == ["https://x.example/j"]
    # Both tool results of one turn go back in a single user message.
    second = client.calls[1]["messages"]
    assert second[-1]["role"] == "user" and len(second[-1]["content"]) == 2
    assert "Today's date: 2026-12-15" in client.calls[0]["messages"][0]["content"]


def test_request_shape_for_opus():
    client = oracle_client({"https://x.example/j": ("open", "Good")})
    JobFitAgent(client=client, effort="high").run("https://x.example/j", make_toolbox())
    kw = client.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["thinking"] == {"type": "adaptive"}
    assert kw["output_config"] == {"effort": "high"}
    assert kw["fallbacks"] == "default"
    assert "tool_choice" not in kw  # forced tool choice is rejected on this model


def test_no_fallbacks_for_haiku():
    client = oracle_client({"https://x.example/j": ("open", "Good")})
    JobFitAgent(client=client, model="claude-haiku-5-5").run("https://x.example/j", make_toolbox())
    assert "fallbacks" not in client.calls[0] and "betas" not in client.calls[0]


def test_nudges_once_then_gives_up():
    client = ScriptedClient(lambda i, kw: response([text("I think it is open.")], "end_turn"))
    rec = JobFitAgent(client=client).run("https://x.example/j", make_toolbox())
    assert rec.verdict is None and rec.error == "no_verdict" and rec.turns == 2


def test_nudge_then_verdict():
    def script(i, kw):
        if i == 0:
            return response([text("Done.")], "end_turn")
        return response([tool_use("submit_verdict", VERDICT)])

    rec = JobFitAgent(client=ScriptedClient(script)).run("https://x.example/j", make_toolbox())
    assert rec.verdict.fit == "Good" and rec.error is None


def test_invalid_verdict_is_returned_as_error_and_retried():
    bad = dict(VERDICT, fit="Excellent")

    def script(i, kw):
        if i == 0:
            return response([tool_use("submit_verdict", bad)])
        last = kw["messages"][-1]["content"][0]
        assert last["is_error"] is True
        return response([tool_use("submit_verdict", VERDICT)])

    rec = JobFitAgent(client=ScriptedClient(script)).run("https://x.example/j", make_toolbox())
    assert rec.verdict.fit == "Good" and rec.turns == 2


def test_refusal_and_max_turns():
    rec = JobFitAgent(client=ScriptedClient(lambda i, kw: response([], "refusal"))).run("https://x.example/j", make_toolbox())
    assert rec.error == "refusal"

    loop = ScriptedClient(lambda i, kw: response([tool_use("read_candidate_profile", {})]))
    rec = JobFitAgent(client=loop, max_turns=3).run("https://x.example/j", make_toolbox())
    assert rec.error == "max_turns" and rec.turns == 3


def test_fetch_limit_and_bad_url():
    tb = ToolBox(StubFetcher(), "cv", max_fetches=1)
    assert tb.run("fetch_page", {"url": "https://a.example"})[1] is False
    out, err = tb.run("fetch_page", {"url": "https://b.example"})
    assert err and "limit" in out
    assert tb.run("fetch_page", {"url": "file:///etc/passwd"})[1] is True
    assert tb.run("nope", {})[1] is True


def test_snapshot_fetcher_reports_redirect(tmp_path: Path):
    (tmp_path / "s.txt").write_text("Search jobs")
    f = SnapshotFetcher(tmp_path, {"https://a.example/job/1": {"file": "s.txt", "final_url": "https://a.example/search"}})
    out = f.fetch("https://a.example/job/1").to_tool_text()
    assert '"redirected": true' in out and "Search jobs" in out
    assert f.fetch("https://unknown.example").status_code == 404


def test_html_to_text():
    t = html_to_text("<html><script>x=1</script><h1>Role</h1><p>Python &amp; SQL</p></html>")
    assert "x=1" not in t and "Role" in t and "Python & SQL" in t


def test_verdict_keeps_v5_coverage_fields():
    from jobfit.schema import Verdict
    v = Verdict.from_dict({"posting_status": "open", "status_evidence": "", "fit": "Good",
                           "matched_requirements": [], "missing_requirements": [], "summary": "",
                           "worth_applying": True, "blocking_gaps": [],
                           "core_requirements_total": 5, "core_requirements_met": 4.5})
    assert (v.core_requirements_total, v.core_requirements_met) == (5, 4.5)
