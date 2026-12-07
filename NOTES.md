# Working notes: CIC2017 → CIC2018 transfer and coverage

Shared context for anyone (human or AI assistant) picking up this study. Read this first, then
[docs/ANALYSIS_ROADMAP.md](docs/ANALYSIS_ROADMAP.md) and [docs/TRANSFER_FINDINGS.md](docs/TRANSFER_FINDINGS.md).
Last reviewed: 2026-12-07, against commit `d4ac93f`.

## 1. Research question

Broad goal: characterize network-traffic datasets used to train NIDS, in particular **how much two datasets
overlap** and whether that overlap predicts model transfer.

Current probe: train binary detectors on 80% of improved CIC-IDS2017, evaluate on the held-out 20% and on a
500k-row sample of improved CSE-CIC-IDS2018. Hypothesis: performance stays near in-distribution level where
2018 points fall in regions covered by 2017 training data, and collapses outside them.

## 2. What exists

| Path | Role | Status |
| --- | --- | --- |
| `notebooks/dataset_compatibility.ipynb` | Keep shared column names, cast 2018 to 2017 types, write `data/compatible/*.parquet`. | Done |
| `notebooks/dataset_comparison.ipynb` | Feature audits, distributions, pooled-year PCA, per-label variance. | Exploratory, done |
| `notebooks/dataset_clustering.ipynb` | Pooled-year HDBSCAN (all traffic, benign only, DoS Hulk/GoldenEye), sensitivity checks. | Exploratory, parked |
| `notebooks/binary_classification_baseline.ipynb` | **Main path.** Frozen stratified 80/20 split, train-only preprocessing, LogReg + RF, full predictions. | Executed, review in progress |
| `notebooks/coverage_and_transfer_analysis.ipynb` | **Main path.** Train-fitted PCA, 5-NN coverage distance, bands, performance by band. | Executed, not yet reviewed |
| `src/nids_transfer/binary_transfer_utils.py` | `BinaryStudy` (splits, preprocessing, memmapped matrices, feature hashes, models, predictions, metrics) and coverage functions (`fit_coverage`, `coverage_reference`, `select_coverage_queries`, `assess_coverage`, `coverage_reports`). | |
| `src/nids_transfer/dataset_clustering_utils.py` | DuckDB helpers, column-role lists (`METADATA`, `CATEGORICAL`), `Moments`, `FlowStudy`, HDBSCAN experiment code. | |
| `src/nids_transfer/models.py` | LogReg / RF constructors extracted from the colleague's `ml_models.py`. Neural models not ported. | |
| `src/nids_transfer/paths.py` | Resolves `NIDS_DATA_DIR` / `NIDS_ARTIFACT_DIR`, with a fallback to the original local layout. | |
| `tests/test_study.py` | Synthetic-data tests, run in GitHub Actions. | |

Data and artifacts are **not** in the repo (`data/`, `artifacts/` are git-ignored). Result CSVs cited below live
in the local `binary_baseline_results/` directory.

### Pipeline in one paragraph

Rows with any non-finite numeric value are dropped. Target is `BENIGN = 0`, every other label (including
`* - Attempted`) `= 1`. Features: all numeric columns except IDs, IPs, timestamps, labels, ports and ICMP codes;
negatives set to missing, `log1p`, standardized with 2017-train statistics, missing imputed to the train mean;
protocol one-hot with the train vocabulary. LogReg (SAGA, 150 iterations) and RF (100 trees, depth ≤ 20,
200k bootstrap rows per tree), threshold 0.5. Coverage: PCA on continuous (non-flag, non-protocol) train
features to 95% variance, unwhitened; KD-tree over unique training PCA locations; coverage distance = mean
distance to 5 nearest unique training sites; bands from 2017-train self-distances (q90 = "supported" cut,
q99 = "low support" cut), calibrated on 3,000 train rows; 15,000 uniform queries per evaluation split plus
per-label top-ups to 300.

## 3. Results so far (local run, 2026-11-20)

Rows: 1,679,976 train, 419,995 held-out 2017, 500,000 2018.

| Model | 2017 attack recall | 2018 attack recall | 2017 benign FPR | 2018 benign FPR |
| --- | ---: | ---: | ---: | ---: |
| LogReg | 95.84% | 23.69% | 1.82% | 5.49% |
| RF | 99.85% | 23.12% | 0.031% | 0.161% |

| Coverage band (15k uniform queries) | Supported | Intermediate | Low support |
| --- | ---: | ---: | ---: |
| Held-out 2017 | 89.33% | 9.48% | 1.19% |
| 2018 | 33.80% | 26.95% | 39.25% |

- About 20.5% of held-out 2017 rows have a prepared-feature hash identical to a training row; 0.58% of 2018 rows do.
  Dropping these leaves the gap intact (recall ~92.6% vs ~21.9% LogReg, ~99.7% vs ~21.3% RF).
- **Not yet read:** per-label recall, AUC/AP on 2018, and `coverage_performance.csv` (performance by band).
  So the central hypothesis (good performance inside supported regions) has **not been tested yet**, even
  though the numbers to test it are already computed.

## 4. Methodology risks

Already noted in the repo docs: random-row split leakage, hashes are candidates not proven duplicates, label
agreement of duplicates unaudited, attack names may not be equivalent across years, Wilson CIs ignore flow
correlation, coverage ≠ causation, protocol/flags excluded from coverage. Additional points:

1. **Dataset provenance and 2018 sampling.** The `* - Attempted` labels and `Attempted Category` column indicate
   the corrected releases by Engelen et al. (2017: WTMC 2021; 2018: "Error Prevalence in NIDS datasets", CNS
   2022), which regenerated flows with a fixed CICFlowMeter. Record the exact release and download date.
   The 500k 2018 sample comes from [`scripts/sample_flows.py`](scripts/sample_flows.py): stratified by
   (capture day, raw label), each stratum gets `min(500, count)` rows, the remainder is allocated
   proportionally, seed 2018. It writes `stratum_counts.csv` (original vs sampled count per stratum) and adds
   a `capture_day` column. Consequences:
   - Rare (day, label) strata are **oversampled**, so the sample's attack mix and benign share differ from
     the full 2018 population. Raw sample metrics (the 23% recall, 5.5%/0.16% FPR) describe the sample, not
     2018. Weight each row by `original_count / sampled_count` of its stratum to estimate population metrics,
     and report both.
   - Every 2018 day and label is present, which helps per-label analysis.
   - `capture_day` enables per-day reporting and grouped analysis on the 2018 side. Check whether it
     survives the compatibility step (it is not a 2017 column, so the shared-column intersection drops it;
     re-join it by source row number if needed).
   - The script reads every column as string; the compatibility notebook casts to 2017 types and stops on
     failed casts.
2. **Feature semantics across years.** The compatibility notebook matches column *names* only. If both years
   came from the same fixed extractor this is mostly fine; if not (e.g. original 2018 CSVs), definitions,
   timeouts and units can differ. Even with one extractor, the testbeds differ (2017: small on-premise LAN;
   2018: AWS, many more hosts, other OSes), so host-dependent features (initial window sizes, header
   lengths, IATs) shift for benign traffic too. Per-feature drift checks on **benign only** would separate
   environment shift from attack shift.
   - *Checked 2026-12-07 against a colleague's harmonization config* (`mapping_cic18_improved_to_canonical.json`,
     not in this repo). It maps improved-2018 column names to the original CSE-CIC-IDS2018 short names. The
     improved 2017 and 2018 releases use the same long names (`Total Fwd Packet`, `FWD Init Win Bytes`, ...),
     so this repo's exact-name intersection is equivalent for this pair. Differences in feature *choice*:
     the colleague drops `Protocol` (with IPs, ports, Flow ID, timestamp, id) while this study one-hot encodes
     it; the colleague keeps `ICMP Code`/`ICMP Type` as numeric features while this study excludes them. Both
     exclude labels and `Attempted Category`. To confirm: the compatibility notebook's "Dropped from 2017/2018"
     printout should list nothing beyond metadata.
3. **Composition drives the headline number.** 2018 recall is a weighted average over a different attack mix,
   with labels absent from 2017 (e.g. LOIC-UDP/HOIC DDoS, differently named brute-force/web attacks). One large
   class can dominate the 23%. Report per-label recall, recall restricted to labels shared by name, and a
   2017-mix–reweighted 2018 recall.
4. **Attempted labels.** Treating `- Attempted` as attack is a policy choice. These flows often carry no attack
   payload and resemble benign traffic, so they depress recall and their share probably differs between
   years. Report recall with and without them.
5. **Threshold vs ranking.** A fixed 0.5 threshold mixes calibration shift with loss of separability. Check
   2018 ROC-AUC/AP (already computed) before concluding the models "can't detect" 2018 attacks.
6. **kNN coverage design.**
   - *Label-blind.* A 2018 attack sitting among 2017 benign points counts as "supported". That is overlap with
     **conflicting labels** (concept shift), not a coverage gap, and it is probably where interesting errors
     live. Add class-aware coverage: distance to the k nearest training attacks vs benign, and the label
     purity of the k neighbours.
   - *Calibration asymmetry.* Calibration removes each train point's own site, while a test point that exactly
     matches a training site keeps a zero-distance neighbour. With 20.5% exact matches in held-out 2017 vs
     0.58% in 2018, this flatters held-out 2017 coverage.
   - *Geometry.* Unwhitened Euclidean distance after 95%-variance PCA is dominated by high-variance
     directions; low-variance but discriminative directions, flags and protocol are invisible. Classifiers
     see features the coverage metric does not.
   - *Global threshold.* One q90/q99 cut-off ignores varying local density. A relative measure (distance
     divided by the neighbours' own kNN distance, LOF-like) is a useful sensitivity check.
   - *Arbitrary k and quantiles.* k = 5, q90/q99 and 3,000 calibration rows are untested choices. Vary them
     with predictions frozen (already planned in the roadmap).
7. **Negative sentinels.** Values like `Init Win bytes = -1` encode "no value seen", which is informative.
   Mapping them to missing then to the mean erases that signal and can create hash collisions.
8. **Held-out 2017 is not a clean in-distribution reference.** Random-row splits across bursts of near-
   identical flows make 2017 test performance optimistic, which inflates the apparent gap. A grouped split
   (by time window within each day, or by source/destination host pair) would give a more honest baseline.
9. **Don't tune on 2018.** Already a working rule in the repo; keep it for coverage thresholds too.

## 5. Open questions

- Inside the **supported** band, is 2018 recall/FPR close to held-out 2017? (Main hypothesis, answerable now
  from `coverage_performance.csv`.)
- Does the coverage–error relation hold **within** individual shared labels, or only through composition?
- How many 2018 errors sit in supported regions where 2017 neighbours carry the opposite label?
- How much of the gap is benign-environment shift vs attack shift?
- Is the gap symmetric (train 2018 → test 2017)?
- Does the coverage conclusion survive another overlap measure (domain classifier, RF proximity)?

## 6. Proposed plan

**Phase A – Read what is already computed (no new runs).**
1. Per-label recall/FPR and 2018 AUC/AP from `*_overall.csv` / `*_per_label.csv`.
2. `coverage_performance.csv`: recall/FPR per band, held-out 2017 vs 2018, `all` vs `no_training_hash_match`.
3. `coverage_per_label.csv` for shared labels with enough rows.
4. Write the bounded conclusion in `docs/TRANSFER_FINDINGS.md`.

**Phase B – Cheap robustness, predictions frozen.**
5. Stratum-weighted 2018 metrics (from `stratum_counts.csv`); recall with/without `- Attempted`;
   shared-label-only and 2017-mix–reweighted recall.
6. Coverage sensitivity: k ∈ {1, 5, 20}, PCs at 90/95/99%, whitened vs unwhitened, local-density ratio.
7. Class-aware coverage: neighbour label purity and per-class distances, which splits errors into
   "uncovered" vs "covered but conflicting".

**Phase C – Second view of overlap.**
8. Domain classifier (2017 vs 2018, benign and per shared label) to get a propensity-style overlap score;
   compare it with kNN coverage.
9. Per-feature drift (e.g. Wasserstein/KS) on benign only, to name which features move between testbeds.

**Phase D – Stronger evaluation design (before any paper claim).**
10. Grouped/temporal 2017 split to replace the random-row split.
11. Duplicate audit with label agreement (parked sidequest in the roadmap).
12. Reverse direction (2018 → 2017), ideally on a documented, stratified 2018 sample.

Possible paper framing: a coverage/overlap characterization that decomposes the transfer gap into
(a) composition, (b) uncovered regions, (c) covered but label-conflicting regions, (d) residual model error.

## 7. Working conventions

- Do not change frozen artifacts; new settings go to a new artifact (or coverage) directory.
- Notebooks run top to bottom in a fresh kernel; logic lives in `src/nids_transfer/`.
- `python -m unittest discover -s tests -v` must pass.
- Record new questions in the roadmap's parked table, not as new experiments.
