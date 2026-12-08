# KC1 Rough Set Feature Reduction: Methodology and First Results

Stage covered: finalize discretization and reduct method, then run the full experiment once.
Every number below was **computed by us** from the file in `data/kc1.arff` unless it is marked otherwise.
Code is in `src/`, raw outputs in `results/`. Status labels: **Proposed** = recommended for the group to lock; **Open** = still undecided.

---

## 1. Dataset file (computed)

| Item | Value |
|---|---|
| Source used | PROMISE `kc1.arff` (header: "PROMISE Software Engineering Repository", donor Tim Menzies, Dec 2 2004). Downloaded from a GitHub mirror, `github.com/ApoorvaKrisna/NASA-promise-dataset-repository` (the official uottawa PROMISE site was not reachable from this environment). |
| SHA-256 | `82fa208e6fc2c3b96072401c11c077897f713d8d93f7ad4cda89b8e4636bb5c0` |
| Rows × columns | 2,109 × 22 (21 metrics + `defects`) |
| Feature names | exactly the 21 names in the master spec, same order |
| Missing values | 0 |
| Class counts | 1,783 non-defective / 326 defective (15.46% defective) |

To do before the proposal: compare this file's SHA-256 with a copy the group downloads from the official PROMISE / OpenML source, so the report can cite the official location.

## 2. Data-quality audit (computed, `src/audit.py`)

| Check | Result |
|---|---|
| Exact duplicate rows (extra copies) | 897 (only 1,212 distinct rows) |
| Distinct 21-metric vectors | 1,192 |
| Metric vectors shared by 2+ modules | 177 vectors, covering 1,094 rows |
| **Conflicting vectors** (same 21 metrics, different label) | **20 vectors, 253 rows** (25 of them defective) |
| Positive region on the raw, undiscretized data | 1,856 rows, so γ_C(D) = 0.880 |
| Largest identical group | 112 modules with the same metric vector, all non-defective |
| Negative values | none |
| `loc < lOCode` | 1 row |
| `n ≠ total_Op + total_Opnd` | 2 rows |
| Modules with `n = 0` | 55 |
| Suspicious first data row | `1.1,1.4,1.4,1.4,1.3,…,false`: non-integer values in count metrics (e.g. loc = 1.1), so it looks like a placeholder row. It is kept in the 2,109 rows. Removing it is a group decision. |
| Mirror cross-check | The mirror's `kc1.csv` has identical values to `kc1.arff` (checked 2026-09-30). |

The 253 conflicting rows mean that even with all 21 exact metric values, 12% of modules cannot be classified with certainty. This is the rough set boundary region on the raw data, and it caps every dependency degree below at 0.88.

Redundancy is real: several pairs have Spearman |ρ| ≥ 0.99, including `n`–`v` (1.00), `e`–`t` (1.00), `v(g)`–`branchCount` (0.997) and `n`–`total_Op` (0.992). The full list is in `results/audit.json`.

## 3. Methodology decisions

### 3.1 Discretization. Proposed: equal-frequency, 3 bins per metric
Rough sets need categories, so each metric is cut into Low / Medium / High, with each bin holding about a third of the training modules. When many values tie (for example `lOComment` is 0 in 77% of modules), repeated cut points are merged, so that metric gets fewer bins.

Why this choice:
* It is unsupervised and simple, so the reduct step is the only place that looks at the defect label. That keeps the Rough Set contribution clean.
* Equal-width bins are a bad fit because every metric is heavily right-skewed (skew 1.1 to 8.8). Almost all modules would land in the first bin.
* Three bins match the Low / Medium / High examples used in the course.

Sensitivity checks, fixed in advance and all reported below: equal-frequency with 5 bins, and supervised MDLP (Fayyad & Irani entropy/MDL discretization).

### 3.2 Reduct algorithm. Proposed: QuickReduct with backward pruning, on the positive region
* Dependency γ_R(D) = |POS_R(D)| / |U|, using Pawlak's positive region.
* **Forward step (QuickReduct):** start empty and repeatedly add the metric that raises γ most, until γ(R) = γ(C).
* **Backward step:** try removing each chosen metric. Drop it if γ stays equal to γ(C). This guarantees a true reduct, meaning no metric can be removed, rather than a super-reduct.
* **Core:** a metric is in the core if removing it alone from C lowers γ(C).
* **Verification:** on the whole dataset with EF3 we also ran an exhaustive search over all 2²¹ subsets. It confirmed the greedy result (section 4).

Secondary variant, the approximate reduct (α = 0.9): the same algorithm, but it stops once γ(R) ≥ 0.9·γ(C). This trades up to 10% of the positive region for fewer metrics. α was fixed at 0.9 before any classifier result was seen.

### 3.3 Classifier and evaluation. Proposed
* **Decision Tree** (scikit-learn defaults, `random_state=42`), identical in both arms.
* The tree is trained on the **original numeric values** of the selected metrics. Discretization is only used to compute the reduct, so the only difference between the arms is which columns the tree can see.
* **Stratified 10-fold CV, repeated 5 times** (50 splits, seeds fixed).
* **No leakage:** in every split, the cut points and the reduct are computed on the training fold only.
* **No resampling or class weights** in this first run, as the spec says.
* **Metrics:** Accuracy, Precision, Recall, F1, MCC and ROC-AUC, with defective as the positive class, plus PR-AUC. Results are mean ± sd over 50 splits. Paired differences use the Wilcoxon signed-rank test. The p-values are indicative only, because repeated-CV splits are not independent.
* **Control (added):** a random subset of metrics of the same size as the reduct in each fold. This tests whether the rough set choice beats simply dropping the same number of metrics.

## 4. Rough set results on the whole dataset (descriptive only, not used for evaluation)

| | EF3 (primary) | EF5 | MDLP |
|---|---|---|---|
| Information granules under all 21 metrics | 408 | 757 | 420 |
| γ_C(D) | 0.322 | 0.713 | 0.297 |
| Defective class: lower / upper approximation (of 326) | 79 / 1,508 | 168 / 773 | 108 / 1,590 |
| Core size (removal test) | 16 | 15 | 18 |
| Strict reduct size (QuickReduct) | **17** | 18 | 19 |
| Approximate reduct size (α = 0.9) | 12 | 11 | 14 |

**EF3 exhaustive check** (`results/reduct_whole_data_exhaustive.json`, 332 s): there are exactly **2 reducts**, both with 17 metrics. They differ only in `e` versus `t` (in Halstead's definitions t = e/18). The **core**, which is the intersection of the two, has 16 metrics:
`loc, ev(g), iv(g), l, d, i, b, lOCode, lOComment, lOBlank, locCodeAndComment, uniq_Op, uniq_Opnd, total_Op, total_Opnd, branchCount`.
The metrics removed are `v(g)`, `n`, `v`, and one of `e`/`t`. Each is closely tied to a metric that is kept: `v(g)` to `branchCount`, `n` to `total_Op + total_Opnd`, `v` to `n` and the unique counts, and `t` to `e`. QuickReduct found the first of the two reducts.

**What this means:** the strict classical reduct removes only 4 of 21 metrics (19%). The positive region is made of many small granules, and almost every metric is needed to keep some of them pure. With EF3, the first metric picked gives γ = 0 because every single metric alone gives 0, so the tie is broken by column order. That is a known weakness of QuickReduct and worth one sentence in the report.

## 5. Main experiment: full vs reduced, Decision Tree, 5×10 stratified CV (computed, `src/experiment.py`)

| Feature set | # metrics (mean) | Accuracy | Precision | Recall | F1 | MCC | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| Full KC1 | 21 | 0.823 ± 0.023 | 0.421 ± 0.080 | 0.381 ± 0.091 | 0.397 ± 0.078 | 0.296 ± 0.088 | 0.617 ± 0.048 | 0.266 ± 0.051 |
| **RS reduct, EF3 strict (primary)** | 16.9 | 0.820 ± 0.026 | 0.407 ± 0.094 | 0.364 ± 0.100 | 0.381 ± 0.092 | 0.279 ± 0.103 | 0.608 ± 0.057 | 0.259 ± 0.057 |
| Random, same size | 16.9 | 0.825 ± 0.021 | 0.428 ± 0.077 | 0.379 ± 0.084 | 0.399 ± 0.074 | 0.300 ± 0.083 | 0.608 ± 0.046 | 0.268 ± 0.047 |
| RS approx. reduct, EF3 α = 0.9 | 12.3 | 0.824 ± 0.024 | 0.426 ± 0.084 | 0.383 ± 0.081 | 0.402 ± 0.077 | 0.301 ± 0.090 | 0.617 ± 0.048 | 0.268 ± 0.051 |
| Random, same size | 12.3 | 0.824 ± 0.023 | 0.421 ± 0.088 | 0.362 ± 0.087 | 0.386 ± 0.081 | 0.287 ± 0.092 | 0.593 ± 0.061 | 0.264 ± 0.051 |
| RS reduct, EF5 strict | 18.1 | 0.825 | 0.427 | 0.387 | 0.402 | 0.303 | 0.620 | 0.268 |
| RS approx. reduct, EF5 α = 0.9 | 10.6 | 0.823 | 0.422 | 0.394 | 0.405 | 0.303 | 0.624 | 0.271 |
| RS reduct, MDLP strict | 18.5 | 0.826 | 0.431 | 0.392 | 0.407 | 0.308 | 0.624 | 0.274 |
| RS approx. reduct, MDLP α = 0.9 | 13.6 | 0.820 | 0.414 | 0.389 | 0.398 | 0.295 | 0.620 | 0.267 |

Standard deviations for every row are in `results/cv_summary.csv`, per-split values in `results/cv_per_fold.csv`, and pooled confusion counts in `results/cv_pooled_confusion.csv`.

Paired tests against Full (`results/cv_tests.json`):
* **EF3 strict:** every metric is slightly lower (MCC −0.017, recall −0.017), but no difference is significant (all p > 0.09).
* **EF3 α = 0.9:** differences are at most 0.005 on every metric, with all p > 0.77.
* **Random subset with 12 metrics:** ROC-AUC is significantly lower than Full (−0.024, p = 0.004). The rough set subset of the same size shows no drop (+0.0002, p = 0.90).
* The reduct varies across folds. For EF3 strict there were 9 distinct reducts across the 50 folds, with sizes 16 to 18. Per-metric selection rates are in `results/reduct_stability.json`.

## 6. Interpretation (computed facts versus our reading)

* **Computed:** the strict classical reduct shrinks KC1 from 21 to about 17 metrics (19–20%), and the Decision Tree shows no statistically detectable performance change. Across all settings, differences between the arms are at most about 0.02 and much smaller than the fold-to-fold spread.
* **Computed:** at the strict-reduct size, a random subset does just as well. So at that size the result says little about whether rough sets pick *better* metrics. KC1's metrics are redundant enough that dropping 4 costs the tree little either way.
* **Computed:** at about 12 metrics (α = 0.9), the rough set subset keeps ROC-AUC, while random subsets of the same size lose some. This is the clearest evidence so far that the rough set choice matters.
* **Our reading:** this sits between Scenario 1 (fewer metrics, same performance) and Scenario 3 (a trade-off). The honest answer to the research question so far is: **yes, with modest reduction under classical reducts, and larger reduction if a small, explicit loss of positive region is accepted (approximate reducts).**
* **Absolute performance is low for every feature set** (MCC ≈ 0.3, recall ≈ 0.38). That is a property of KC1 plus an untuned tree, not of the reduction.

## 7. Caveats to state in the report

1. **Duplicates inflate CV:** 897 extra duplicate rows mean the same module vector can appear in both training and test folds. This affects both arms equally but makes absolute scores optimistic. An optional secondary analysis on de-duplicated data is **Open**.
2. **Discretization sensitivity:** reduct size ranges from 17 to 19 (strict) and 11 to 14 (α = 0.9) across EF3, EF5 and MDLP. This is reported, not hidden.
3. **Wilcoxon p-values over repeated CV** are optimistic, because splits share data. Treat them as indicative.
4. **Mirror source:** the file came from a GitHub mirror (see section 1).

## 8. What the group needs to decide (Open)

| Decision | Our recommendation |
|---|---|
| Lock EF3 + strict QuickReduct as the primary method? | Yes. It is the simplest method and closest to the lectures, and it was verified exhaustively. |
| Report the α = 0.9 approximate reduct as a second result? | Yes, as a clearly labelled extension. It is where the meaningful reduction happens. |
| Keep the random-subset control? | Yes. It is cheap, and it is the fairest test of whether the rough set choice adds anything. |
| Class weights (`class_weight="balanced"`) as a secondary run? | Optional. It would raise recall for both arms, and it is not needed to answer the research question. |
| De-duplicated secondary analysis? | Optional. Only do it if there is time after the proposal. |
| Literature and official source citations | **Verified:** Chouchoulas, A. & Shen, Q. (2001). Rough set-aided keyword reduction for text categorization. *Applied Artificial Intelligence*, 15(9), 843–873. doi:10.1080/088395101753210773 (checked against the PDF, QuickReduct on pp. 851–852). **DOI confirmed, full text not read:** Pawlak, Z. (1982). Rough sets. *Int. J. Computer and Information Sciences*, 11(5), 341–356. doi:10.1007/BF01001956. Its details are also confirmed by reference [11] of the next paper. **Verified against PDF (free reading substitute):** Pawlak, Z., Grzymala-Busse, J., Slowinski, R., & Ziarko, W. (1995). Rough sets. *Communications of the ACM*, 38(11), 88–95 (November 1995; page 88 of the PDF misprints "June 1995, No. 6", all other pages say November, No. 11). doi:10.1145/219717.219791. Others still to verify: Candidates to verify before citing: Pawlak (1982, *Int. J. Computer and Information Sciences*) for rough sets; Chouchoulas & Shen (2001) for QuickReduct; Fayyad & Irani (1993, IJCAI) for MDLP; Shepperd et al. (2013, *IEEE TSE*) and Gray et al. (2011) for NASA data-quality problems. **Not yet checked; do not cite until the group has confirmed each one.** |

Figures (class distribution, feature-count vs MCC, confusion matrices, ROC curves) are not produced yet. They come next, once the method is locked.

## 9. Reproduce

```bash
cd kc1_rough_set/src
pip install pandas numpy scikit-learn scipy
python3 audit.py                      # section 2
python3 reduct_whole_data.py          # section 4 (add --exhaustive for the 2^21 search, about 6 min)
python3 experiment.py                 # sections 5 and 6, about 35 s
```
