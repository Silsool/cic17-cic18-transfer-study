---
title: "Repository becomes the postdoc's main repo"
date: 2026-12-07
description: "Notes, 2018 sampling script, schema check against a colleague's mapping, log and site set up"
---

## Done

- Wrote `NOTES.md` (study map, results so far, methodology risks, plan) and `CLAUDE.md`.
- Added `scripts/sample_flows.py`, the script that drew the 500k CIC2018 sample: stratified by
  (capture day, label), at least 500 rows per stratum, rest proportional.
- Compared the 2017/2018 alignment with a colleague's 2018 → canonical mapping.
- Set up this log, `figures/` and the Quarto site.

## Result

- The 2018 sample over-represents rare (day, label) strata, so raw 2018 metrics describe the sample,
  not the 2018 population. Stratum weights from `stratum_counts.csv` fix this.
- Column alignment matches the colleague's: both improved releases share names. Differences are only in
  feature choice (Protocol kept here, ICMP type/code excluded here).
- Postdoc runs 1 Oct 2026 – 30 Sep 2027; target exploitable results by end of February 2027.

## Next

- Read the per-band and per-label coverage tables (`coverage_performance.csv`, `coverage_per_label.csv`).
- Compute stratum-weighted 2018 metrics.
