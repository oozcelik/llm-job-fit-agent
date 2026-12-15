"""Run the agent over a labelled test set and write a report.

    # run two prompt versions on two models, 3 repeats each
    jobfit-eval run --data data/demo --prompts v1_minimal v2_rubric \
        --models claude-opus-5-5 claude-haiku-5-5 --repeats 3 --out results/demo.jsonl

    # turn the results into a markdown report
    jobfit-eval report results/demo.jsonl --data data/demo > results/demo_report.md

The run step is resumable: rows already in --out are skipped, so an
interrupted run costs nothing to restart.

Test set layout (one folder):
    cases.jsonl     one labelled case per line (see README)
    profiles/       candidate profiles as plain text
    snapshots/      saved copies of each job page
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from typing import Any

from ..agent import DEFAULT_MODEL, JobFitAgent
from ..schema import FIT_LABELS, STATUS_LABELS
from ..tools import SnapshotFetcher, ToolBox
from . import metrics as M

# ---- data -------------------------------------------------------------------


def load_cases(data_dir: Path) -> list[dict[str, Any]]:
    cases = []
    with open(Path(data_dir) / "cases.jsonl", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            c = json.loads(line)
            for key in ("id", "url", "profile", "snapshots", "label_status", "label_fit"):
                if key not in c:
                    raise ValueError(f"cases.jsonl line {ln}: missing {key!r}")
            if c["label_status"] not in ("open", "closed"):
                raise ValueError(f"line {ln}: label_status must be open or closed")
            if c["label_fit"] is not None and c["label_fit"] not in FIT_LABELS:
                raise ValueError(f"line {ln}: label_fit must be one of {FIT_LABELS} or null")
            c.setdefault("label_apply", None)
            if c["label_apply"] not in (True, False, None):
                raise ValueError(f"line {ln}: label_apply must be true, false or null")
            cases.append(c)
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids")
    return cases


def toolbox_for(case: dict[str, Any], data_dir: Path) -> ToolBox:
    profile = (Path(data_dir) / case["profile"]).read_text(encoding="utf-8")
    return ToolBox(SnapshotFetcher(data_dir, case["snapshots"]), profile)


# ---- run --------------------------------------------------------------------


def _key(row: dict[str, Any]) -> tuple:
    return (row["case_id"], row["model"], row["prompt_version"], row["effort"], row["repeat"])


def run_eval(
    data_dir: Path,
    out: Path,
    models: list[str],
    prompts: list[str],
    efforts: list[str],
    repeats: int,
    workers: int = 4,
    client: Any = None,
    limit: int | None = None,
) -> int:
    cases = load_cases(data_dir)[:limit]
    done: set[tuple] = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(_key(json.loads(line)))

    jobs = [
        (c, m, p, e, r)
        for m in models
        for p in prompts
        for e in efforts
        for r in range(repeats)
        for c in cases
        if (c["id"], m, p, e, r) not in done
    ]
    print(f"{len(jobs)} runs to do ({len(done)} already in {out})", file=sys.stderr)
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def work(job):
        c, m, p, e, r = job
        agent = JobFitAgent(client=client, model=m, prompt_version=p, effort=e)
        rec = agent.run(c["url"], toolbox_for(c, data_dir), as_of=c.get("as_of"))
        row = {"case_id": c["id"], "model": m, "prompt_version": p, "effort": e, "repeat": r}
        row.update(asdict(rec))
        return row

    n = 0
    with ThreadPoolExecutor(max_workers=workers) as pool, open(out, "a", encoding="utf-8") as f:
        futs = [pool.submit(work, j) for j in jobs]
        for fut in as_completed(futs):
            row = fut.result()
            with lock:
                f.write(json.dumps(row, default=str) + "\n")
                f.flush()
            n += 1
            v = row["verdict"]
            tag = f"{v['posting_status']}/{v['fit']}" if v else f"ERROR {row['error']}"
            print(f"[{n}/{len(jobs)}] {row['case_id']} {row['model']} {row['prompt_version']} -> {tag}", file=sys.stderr)
    return n


# ---- report -----------------------------------------------------------------


def _pred(row: dict[str, Any], field: str) -> str:
    v = row.get("verdict")
    return v[field] if v else M.FAILED


def _pred_apply(row: dict[str, Any]) -> str:
    """'yes'/'no' from worth_applying; older verdicts without it fall back to fit Strong/Good = yes."""
    v = row.get("verdict")
    if not v:
        return M.FAILED
    wa = v.get("worth_applying")
    if wa is None:
        wa = v["fit"] in ("Strong", "Good")
    return "yes" if wa else "no"


def _fmt(p: float, lo: float, hi: float, pct: bool = True) -> str:
    if p != p:
        return "n/a"
    if pct:
        return f"{100 * p:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"
    return f"{p:.2f} [{lo:.2f}, {hi:.2f}]"


def summarize(rows: list[dict[str, Any]], cases: list[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    """Group rows by configuration; score repeat 0 for headline numbers, all repeats for consistency."""
    truth = {c["id"]: c for c in cases}
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["case_id"] in truth:
            groups.setdefault((r["model"], r["prompt_version"], r["effort"]), []).append(r)

    out = {}
    for cfg, rs in sorted(groups.items()):
        by_case: dict[str, list[dict]] = {}
        for r in sorted(rs, key=lambda r: r["repeat"]):
            by_case.setdefault(r["case_id"], []).append(r)
        ids = sorted(by_case)
        first = [by_case[i][0] for i in ids]
        ys = [truth[i]["label_status"] for i in ids]
        ps = [_pred(r, "posting_status") for r in first]
        all_s = [[_pred(r, "posting_status") for r in by_case[i]] for i in ids]
        # Fit is scored only on cases that have a fit label (null = page gave no evidence).
        fit_ids = [i for i in ids if truth[i]["label_fit"] is not None]
        yf = [truth[i]["label_fit"] for i in fit_ids]
        pf = [_pred(by_case[i][0], "fit") for i in fit_ids]
        all_f = [[_pred(r, "fit") for r in by_case[i]] for i in fit_ids]
        # Worth-applying is scored on cases where the candidate gave their own yes/no.
        apply_ids = [i for i in ids if truth[i].get("label_apply") is not None]
        ya = ["yes" if truth[i]["label_apply"] else "no" for i in apply_ids]
        pa = [_pred_apply(by_case[i][0]) for i in apply_ids]
        all_a = [[_pred_apply(r) for r in by_case[i]] for i in apply_ids]
        # Pool all repeats for a steadier estimate on a small set.
        ya_all = [y for i, y in zip(apply_ids, ya) for _ in by_case[i]]
        pa_all = [p for ps_ in all_a for p in ps_]
        n_runs = len(rs)
        out[cfg] = {
            "apply_ids": apply_ids,
            "apply_correct": [a == b for a, b in zip(ya, pa)],
            "apply_acc": M.bootstrap_ci(ya, pa, M.accuracy),
            "apply_acc_all_repeats": M.accuracy(ya_all, pa_all) if ya_all else float("nan"),
            "apply_native": any(r["verdict"] and r["verdict"].get("worth_applying") is not None for r in rs),
            "consistency_apply": M.agreement_rate(all_a) if all_a else float("nan"),
            "ids": ids,
            "fit_ids": fit_ids,
            "n_cases": len(ids),
            "n_runs": n_runs,
            "status_correct": [a == b for a, b in zip(ys, ps)],
            "fit_correct": [a == b for a, b in zip(yf, pf)],
            "status_acc": M.bootstrap_ci(ys, ps, M.accuracy),
            "fit_acc": M.bootstrap_ci(yf, pf, M.accuracy),
            "fit_within1": M.bootstrap_ci(yf, pf, M.within_one),
            "fit_kappa": M.bootstrap_ci(yf, pf, M.quadratic_kappa),
            "closed": M.closed_detection(ys, ps),
            "status_conf": M.confusion(ys, ps, ("open", "closed")),
            "fit_conf": M.confusion(yf, pf, FIT_LABELS),
            "consistency_status": M.agreement_rate(all_s),
            "consistency_fit": M.agreement_rate(all_f),
            "fail_rate": sum(r["verdict"] is None for r in rs) / n_runs,
            "mean_in_tokens": sum(r["input_tokens"] for r in rs) / n_runs,
            "mean_out_tokens": sum(r["output_tokens"] for r in rs) / n_runs,
            "mean_turns": sum(r["turns"] for r in rs) / n_runs,
            "mean_latency": sum(r["latency_s"] for r in rs) / n_runs,
        }
    return out


def render_report(rows: list[dict[str, Any]], cases: list[dict[str, Any]]) -> str:
    S = summarize(rows, cases)
    L: list[str] = []
    L.append("# Evaluation report\n")
    L.append(f"{len(cases)} labelled cases ({sum(c['label_fit'] is not None for c in cases)} with a fit label). Intervals are 95% bootstrap intervals over cases. "
             "Headline scores use the first run of each case; consistency uses all repeats.\n")

    L.append("## Headline scores\n")
    L.append("| Model | Prompt | Effort | Open/closed accuracy | Fit exact | Fit within one level | Fit kappa (quadratic) | No-verdict rate |")
    L.append("|---|---|---|---|---|---|---|---|")
    for (m, p, e), s in S.items():
        L.append(
            f"| {m} | {p} | {e} | {_fmt(*s['status_acc'])} | {_fmt(*s['fit_acc'])} | "
            f"{_fmt(*s['fit_within1'])} | {_fmt(*s['fit_kappa'], pct=False)} | {100 * s['fail_rate']:.0f}% |"
        )

    n_apply = sum(c.get("label_apply") is not None for c in cases)
    if n_apply:
        yes = sum(c.get("label_apply") is True for c in cases)
        L.append("\n## Worth applying (candidate's own yes/no)\n")
        L.append(f"{n_apply} jobs carry the candidate's own answer to \"is this worth applying to?\" ({yes} yes). "
                 f"Always answering yes scores {100 * yes / n_apply:.0f}%. Configurations marked *derived* predate the "
                 "worth_applying field, so their answer is taken as fit Strong/Good = yes.\n")
        L.append("| Model | Prompt | Effort | Accuracy (first run) | Accuracy (all repeats) | Consistency | Source |")
        L.append("|---|---|---|---|---|---|---|")
        for (m, p, e), s_ in S.items():
            L.append(f"| {m} | {p} | {e} | {_fmt(*s_['apply_acc'])} | {100 * s_['apply_acc_all_repeats']:.0f}% | "
                     f"{100 * s_['consistency_apply']:.0f}% | {'native' if s_['apply_native'] else 'derived'} |")

    L.append("\n## Closed-job detection\n")
    L.append("A *missed closed* job wastes the user's time; a *false closed* throws away a real opening.\n")
    L.append("| Model | Prompt | Effort | Recall on closed | Precision on closed | Missed closed | False closed |")
    L.append("|---|---|---|---|---|---|---|")
    for (m, p, e), s in S.items():
        c = s["closed"]
        rc = "n/a" if c["recall_closed"] != c["recall_closed"] else f"{100 * c['recall_closed']:.0f}%"
        pc = "n/a" if c["precision_closed"] != c["precision_closed"] else f"{100 * c['precision_closed']:.0f}%"
        L.append(f"| {m} | {p} | {e} | {rc} (of {c['n_closed']}) | {pc} | {c['missed_closed']} | {c['false_closed']} |")

    L.append("\n## Run-to-run consistency and cost\n")
    L.append("| Model | Prompt | Effort | Runs | Same status every repeat | Same fit every repeat | Mean turns | Mean input tokens | Mean output tokens | Mean seconds |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for (m, p, e), s in S.items():
        cs = "n/a" if s["consistency_status"] != s["consistency_status"] else f"{100 * s['consistency_status']:.0f}%"
        cf = "n/a" if s["consistency_fit"] != s["consistency_fit"] else f"{100 * s['consistency_fit']:.0f}%"
        L.append(
            f"| {m} | {p} | {e} | {s['n_runs']} | {cs} | {cf} | {s['mean_turns']:.1f} | "
            f"{s['mean_in_tokens']:.0f} | {s['mean_out_tokens']:.0f} | {s['mean_latency']:.1f} |"
        )

    cfgs = list(S)
    if len(cfgs) > 1:
        L.append("\n## Paired comparisons (B minus A, same cases)\n")
        L.append("`p(not better)` is the share of bootstrap resamples where B does not beat A.\n")
        L.append("| A | B | Fit accuracy change | p(not better) | Status accuracy change | p(not better) | Cases that differ (fit) |")
        L.append("|---|---|---|---|---|---|---|")
        for a, b in combinations(cfgs, 2):
            sa, sb = S[a], S[b]
            common = sorted(set(sa["ids"]) & set(sb["ids"]))
            ia = {i: k for k, i in enumerate(sa["ids"])}
            ib = {i: k for k, i in enumerate(sb["ids"])}
            fcommon = sorted(set(sa["fit_ids"]) & set(sb["fit_ids"]))
            ja = {i: k for k, i in enumerate(sa["fit_ids"])}
            jb = {i: k for k, i in enumerate(sb["fit_ids"])}
            fa = [sa["fit_correct"][ja[i]] for i in fcommon]
            fb = [sb["fit_correct"][jb[i]] for i in fcommon]
            ta = [sa["status_correct"][ia[i]] for i in common]
            tb = [sb["status_correct"][ib[i]] for i in common]
            df = M.paired_bootstrap_diff(fa, fb)
            dt = M.paired_bootstrap_diff(ta, tb)
            L.append(
                f"| {' / '.join(a)} | {' / '.join(b)} | {100 * df['diff']:+.0f} pts [{100 * df['low']:+.0f}, {100 * df['high']:+.0f}] | "
                f"{df['p_not_better']:.2f} | {100 * dt['diff']:+.0f} pts [{100 * dt['low']:+.0f}, {100 * dt['high']:+.0f}] | "
                f"{dt['p_not_better']:.2f} | {df['n_discordant']} |"
            )

    L.append("\n## Confusion matrices (rows = label, columns = agent)\n")
    for (m, p, e), s in S.items():
        L.append(f"**{m} / {p} / {e}**\n")
        for name, conf in (("Fit", s["fit_conf"]), ("Status", s["status_conf"])):
            cols = list(next(iter(conf.values())).keys())
            L.append(f"{name}:\n")
            L.append("| label \\ agent | " + " | ".join(cols) + " |")
            L.append("|---" * (len(cols) + 1) + "|")
            for t, row in conf.items():
                L.append(f"| {t} | " + " | ".join(str(row[c]) for c in cols) + " |")
            L.append("")
    return "\n".join(L) + "\n"


# ---- CLI --------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jobfit-eval")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the agent over a test set")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--models", nargs="+", default=[DEFAULT_MODEL])
    r.add_argument("--prompts", nargs="+", default=["v2_rubric"])
    r.add_argument("--efforts", nargs="+", default=["medium"])
    r.add_argument("--repeats", type=int, default=1)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--limit", type=int, default=None, help="only the first N cases (for a cheap smoke test)")

    rep = sub.add_parser("report", help="write a markdown report from a results file")
    rep.add_argument("results", type=Path)
    rep.add_argument("--data", type=Path, required=True)

    a = ap.parse_args(argv)
    if a.cmd == "run":
        run_eval(a.data, a.out, a.models, a.prompts, a.efforts, a.repeats, a.workers, limit=a.limit)
    else:
        rows = [json.loads(x) for x in a.results.read_text(encoding="utf-8").splitlines() if x.strip()]
        sys.stdout.write(render_report(rows, load_cases(a.data)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
