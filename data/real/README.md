# Real test set (36 Swiss job postings, pages saved 15 Dec 2026)

**The data itself is not in this repository.** It comes from one person's real job search, so the job-ad copies, the candidate profile and the personal labels stay on the candidate's machine (this folder is git-ignored except for this file). The results in the main README were computed from it.

What the folder holds locally, in the same format as `data/demo/`:

- `profiles/candidate.txt`: the candidate's skills profile (no name or contact details) and a short career-direction section.
- `snapshots/`: condensed copies of each job page as it looked on 15 Dec 2026 (job text, final URL, HTTP status).
- `cases.jsonl`: one case per job with `label_status` (page checked that day), `label_fit` (tracker rating, `null` when the page is gone) and `label_apply` (the candidate's own yes/no; 13 labelled before prompts v3-v5 were written, 14 after, as a held-out check).

Composition: 28 open and 8 closed postings; 27 open jobs carry a worth-applying label.

Closed postings show up in several ways on purpose: a 404 page (Lever), a "this job has been filled" page with HTTP 410, "no longer available" pages, a French-language "no longer offered" page reached by a redirect, and a silent redirect to a lab homepage. One case is a job-board copy rather than the employer's own page.

To reproduce the method on your own search, build the same three pieces for your jobs and run `jobfit-eval run --data data/real ...`.
