# Demo test set (synthetic)

Six made-up job postings (fictional companies on the reserved `.example` domain) and a fictional candidate profile. It exists so the whole pipeline can be run and tested end to end. It is **not** the real evaluation set and its scores mean nothing statistically.

Each case covers one failure mode the agent must handle: an open good match, an open poor match, a "no longer accepting applications" banner, a redirect to a search page, a job-board copy whose employer page says the job is filled, and a past application deadline.

Note on demo-04: the page is gone, so it has no fit label (`null`) and only counts towards the open/closed score.
