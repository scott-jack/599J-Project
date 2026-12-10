# Research notes

The working record of the project, kept as it was written (dates are 2026, US Pacific). For how to reproduce the
paper, read the top-level [README](../README.md); these notes explain how we got there and what did not work.

| Path | Content |
| --- | --- |
| [`research_plan.md`](research_plan.md) | The original research plan (Dec 1) |
| [`plans/`](plans/) | One plan per experiment block, with the run list and the reasoning. The paper's runs come from [`2026-12-07_validation.md`](plans/2026-12-07_validation.md) and [`2026-12-08_reputation.md`](plans/2026-12-08_reputation.md) |
| [`results/`](results/) | Dated write-ups with figures, GIFs and probe outputs, from the first pilot to the seed sweep that fixed the main setting. Index: [`results/README.md`](results/README.md) |
| [`paper_summary_cleanup.md`](paper_summary_cleanup.md) | Summary of the seven-agent results before the final validation runs (Dec 6) |
| [`branches/`](branches/) | Write-ups and scripts from other team branches |
| [`RUNBOOK.md`](RUNBOOK.md) | Run-directory contents, every condition name (including exploratory ones) and every logged metric |
| [`RUNPOD.md`](RUNPOD.md) | How we used RunPod: pod setup, costs, what went wrong |
| [`HANDOFF.md`](HANDOFF.md) | Working rules for the coding assistant that ran experiments |

Plans and write-ups before Dec 7 use names that changed later: "A3" with a clock input is not the paper's A3
(paper A3 = code `A3-t`, no clock), and "apples" before Dec 4 evening are sometimes reward units (7 per apple).
