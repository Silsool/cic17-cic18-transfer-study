---
title: "Feature and dataset analysis"
description: "Side project: auditing NIDS dataset features for a given use case"
---

# Feature and dataset analysis

## Goal

Build a **dataset audit** that runs before any model is trained or any overlap is measured, and decides which features and rows are usable for a given purpose. Its output is a short report per dataset, which is exactly the "structured, reproducible quality report" the position asks for.

It comes before the overlap work because every distance, kNN and diversity number depends on the representation it produces. It also gives a first set of scripts that others can reuse before training a NIDS.

Two principles run through it:

- **Use-dependent.** The same feature can be essential, useless or harmful depending on the detector. The audit takes a use case as input instead of producing one universal cleaned dataset.
- **Flag, don't silently fix.** Rows and features are flagged with a reason; dropping them is a separate, explicit choice.

## Feature roles depend on the use

A feature's role is set by the detector it feeds, so the audit starts from a use-case profile. First draft for the CIC-style flow features:

| Feature group | Flow-by-flow classifier | Time-window / aggregated detector | Graph model (GNN) | Cross-dataset comparison |
| --- | --- | --- | --- | --- |
| Timestamp | Drop: leaks capture schedule | Needed to build windows, not a feature | Needed for temporal edges | Drop: dates differ by construction |
| Src/Dst IP | Drop: memorizes testbed hosts | Grouping key only | Node identity | Drop: testbeds share no addresses |
| Src port | Drop: mostly ephemeral noise | Drop | Usually drop | Drop |
| Dst port | Debatable: service identity vs shortcut | Grouping key or categorical | Edge attribute | Categorical, grouped into services |
| Protocol, ICMP type/code | Categorical (one-hot) | Categorical | Edge attribute | Categorical |
| Flow ID, id | Drop | Drop | Drop | Drop |
| Volumes, lengths, counts | Keep (log scale) | Aggregate | Edge attributes | Keep (log scale) |
| Timings (IAT, duration, active/idle) | Keep, but environment-sensitive | Keep | Edge attributes | Keep, check benign drift first |
| Flag counts | Keep | Aggregate | Edge attributes | Keep as counts or presence |
| Window sizes, header lengths | Keep, but host-OS dependent | Keep | Edge attributes | Suspect: testbed fingerprint |

Open point: "leakage" has two meanings worth separating in the report. One is *identity leakage* (IPs, timestamps: the model learns the testbed). The other is *label-construction leakage*: a feature tied to how labels were assigned, e.g. labels assigned by time window and attacker IP.

## Cleaning and redundancy

Treat each feature as **two parts, "is it zero" and "how large when positive"**, before computing any correlation. Your instinct about common zeros is right: shared zeros inflate correlations and hide the relation between positive values.

1. **Constants and near-constants.** Drop features constant within the use case, but report "constant in one dataset, varying in the other", which is itself a comparative finding. Bulk-rate features are usually all zero in CICFlowMeter output.
2. **Zero-pattern matrix.** For every pair of features, P(x\_j = 0 | x\_i = 0) and the reverse. Blocks of features that are always zero together (payload features when there is no payload) form one "structural" group.
3. **Correlation on co-positive rows.** Spearman correlation computed only where both values are positive, alongside the zero-pattern matrix. Mutual information as a check for non-monotonic links.
4. **Deterministic redundancy.** Exact or near-exact functions of other features. Known CICFlowMeter suspects to verify on the data: subflow counts equal to totals, segment size averages equal to length means, variance equal to std squared, average packet size versus packet length mean.
5. **Feature clusters.** Hierarchical clustering of features on 1 − |correlation|, cut at a stated threshold. Keep one representative per cluster, chosen by a rule (fewest missing values, most interpretable), and record the cluster in the report.

The two-part view also gives a cleaner representation for distances: a presence indicator plus a log value, instead of log1p over a spike at zero.

## Distances on mixed features

No single metric is right. The defensible approach is a **block-weighted distance with explicit weights**, compared against Gower as a baseline, with conclusions checked for robustness across both.

| Option | How it handles mixed types | Weakness for flow data |
| --- | --- | --- |
| Gower | Range-normalized numeric + 0/1 mismatch for categorical, averaged | Range set by outliers; heavy tails squash most flows together |
| Block-weighted (current clustering code) | log + standardize numeric, one-hot categorical, each block scaled to a chosen share of the distance | Weights are a modeling choice; must be stated and varied |
| Cosine | Compares direction only, ignores magnitude | Many all-zero blocks; loses volume, which matters for DoS |
| Whitened PCA / Mahalanobis | Removes correlation, equalizes directions | Inflates noise directions; numeric only |
| FAMD (PCA for mixed data) | PCA on numeric + MCA on categorical in one space | Linear; same tail problems as PCA |
| Learned (random-forest proximity, classifier embedding) | Implicit | Depends on labels and model; not a property of the data alone |

For categorical data in PCA, FAMD is the standard answer. The simpler alternative is the current one: PCA on numeric features only, with protocol and ports compared separately as exact matches. Redundancy removal (section above) should happen first, otherwise duplicated features silently get double weight in any of these.

## kNN, intrinsic dimension and under-representation

The useful dimension is the **intrinsic** one (how many directions the data really varies along), not the feature count. It is usually far smaller, and it differs per class.

- **Estimate it per class and per dataset** with TwoNN (Facco et al., 2017) or the MLE estimator (Levina and Bickel, 2004). Both need only nearest-neighbour distances, after deduplication.
- **Choosing k.** k should exceed the intrinsic dimension for local estimates to be stable, and stay well below the smallest class size. In practice: pick a small range (e.g. 5 to 30), and report only conclusions that hold across it.
- **Distance concentration.** In high dimension, nearest and farthest neighbours end up at similar distances. Report the relative contrast ((farthest − nearest) / nearest) so readers can see whether kNN distances still discriminate.
- **An operational test for "under-represented".** A count alone can't say it; it depends on dimension and spread. Subsample each class at 10%, 20%, ... 100% and watch the median kNN distance (or detection recall). If it is still falling at 100%, the class is under-sampled for its own complexity. If it has flattened, more of the same data would not help, and the issue is diversity, not count.

This test gives the objective criterion you were after, and it is comparative in your sense: the same curve can be drawn for a target dataset's points against the training set.

## Diversity per attack category

For each category, find the features with almost no spread, then decide whether that narrowness belongs to the attack or to how the dataset was made.

- **Per-feature spread within a category:** number of distinct values, entropy of the binned values, and the share of rows on the single most common value. Compare each to the same feature in benign traffic.
- **Intrinsic trait (expected):** the attack tool fixes the value. A flood tool sending identical requests gives near-constant packet sizes. This is a real signature, and a detector may rely on it legitimately.
- **Dataset artifact (a quality problem):** the narrowness comes from one tool run, one target host, one network path or one day. Then timings, window sizes or TTL-like features are narrow for reasons unrelated to the attack.
- **How to tell them apart:**
  - Compare the same label across datasets (2017 vs 2018) and across days or targets within one dataset. A trait that is narrow everywhere, at the same value, is intrinsic. A trait narrow in each capture but at different values is an artifact.
  - Ask which features *should* vary given the attack's mechanism. That is domain reasoning, best written down per category.

This gives a per-category table for the report: "narrow and intrinsic", "narrow and suspect", "diverse". The suspect ones are where a detector trained on this dataset is likely to fail elsewhere.

## Duplicates with conflicting labels

After features are removed, distinct raw flows can become identical. Duplicates have to be found **in the representation the model actually sees**, and found again after every feature change.

- **Find them:** hash the prepared rows per use case (the current study already does this for the classifier features). Group identical rows and count labels per group.
- **Same label:** inflates training weight and leaks across random splits. Report the duplicate rate, and offer deduplication or grouped splits as an option.
- **Different labels:** flag every group. Then sort the conflicts into likely explanations:
  - *Credible overlap:* the attack flow really is benign-looking at flow level. Typical cases are TCP handshakes with no payload, failed or "Attempted" connections, and single requests from a brute-force run. These are expected and should be reported as a property of the attack, not removed.
  - *Representation collapse:* the raw flows differed, but in fields this use case dropped. Re-check the raw rows; if they differ in a dropped field, the conflict is the price of that choice.
  - *Labeling error:* raw flows identical too, and the attack label comes from a time-window or IP rule. Cross-check against the Engelen et al. corrections, which documented this for CIC2017/2018.
- **Evaluation consequence:** a detector cannot separate truly identical points. Report the share of attack rows in conflict groups as a ceiling on achievable recall, and compute performance with and without them.

This section is also the first piece of the labeling-accuracy dimension in the position.

## The audit and preprocessing scripts

One small package, `audit`, driven by a use-case profile (a YAML file listing feature roles), producing a report plus a cleaned feature list. Build it in this order, so each step is usable on its own:

| Step | Module | Output | Reuses |
| --- | --- | --- | --- |
| 1 | `profile`: use-case feature roles | Feature list with role and reason per feature | Column-role lists in the current code |
| 2 | `structure`: constants, zero patterns, co-positive correlation | Constant list, zero-pattern matrix, correlation heatmap | Comparison notebook's constant audit |
| 3 | `redundancy`: deterministic relations, feature clusters | Clusters and the representative kept for each | New |
| 4 | `duplicates`: hashing in the use-case representation | Duplicate rate, conflict groups with label counts | Feature hashing in the baseline code |
| 5 | `dimension`: intrinsic dimension, kNN contrast, subsampling curves | Per-class dimension and sufficiency verdicts | KD-tree code in the coverage module |
| 6 | `diversity`: per-category spread, cross-capture comparison | "Intrinsic / suspect / diverse" table | New |
| 7 | `report`: one Quarto page per dataset and profile | The quality report | Quarto site already in the repo |

Steps 1 to 4 are a few days each and directly fix the current probe's representation. Steps 5 and 6 are research questions in their own right. Step 7 makes it presentable from the start.

It fits the main plan's **Representation** phase (January to February), and it is a strong candidate for the "exploitable results" gate: a reproducible audit of CIC2017 and CIC2018 is a result on its own.
