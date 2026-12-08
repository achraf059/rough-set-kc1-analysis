# How to run the KC1 Rough Set project

## 1. One-time setup
1. Install Python 3 (python.org). On Windows, tick "Add Python to PATH".
2. Open a terminal (Windows: "Command Prompt") and run:
   ```
   pip install pandas numpy scikit-learn scipy
   ```
3. Unzip this folder, then in the terminal go into its `src` folder:
   ```
   cd path/to/kc1_rough_set/src
   ```

## 2. Run the three programs in this order

| # | Command | Takes | What it does | Output (in `results/`) |
|---|---|---|---|---|
| 1 | `python audit.py` | seconds | Checks the dataset: rows, missing values, class counts, duplicates, conflicting modules, strange values, related metrics | `audit.json`, `audit_feature_summary.csv`, `audit_spearman_corr.csv`, `audit_largest_identical_groups.csv` |
| 2 | `python reduct_whole_data.py` | seconds | Rough Set analysis on all 2,109 modules: granules, dependency (gamma), lower/upper approximation, core, reduct | `reduct_whole_data.json` |
| 2b | `python reduct_whole_data.py --exhaustive` | about 6 min | Same analysis, plus tries all 2,097,152 metric combinations to prove the reduct is the smallest | `reduct_whole_data_exhaustive.json` |
| 3 | `python experiment.py` | about 35 s | The main experiment: a Decision Tree with all 21 metrics vs. with the reduct, in 50 fair tests | `cv_summary.csv`, `cv_per_fold.csv`, `cv_tests.json`, `reduct_stability.json`, `cv_pooled_confusion.csv` |

On Mac/Linux, type `python3` instead of `python`.

## 3. The helper files (you do not run these directly)
* `load_data.py` reads `data/kc1.arff` and checks that the 21 metric names are exactly right.
* `rough_set.py` holds all the Rough Set code:
  * `EqualFrequencyDiscretizer` turns numbers into Low/Medium/High
  * `DecisionTable.granules` groups identical modules (indiscernibility)
  * `DecisionTable.gamma` is the dependency degree (share of modules classified with certainty)
  * `DecisionTable.approximations` gives the lower and upper approximation and the boundary
  * `core_by_removal` finds the core
  * `quick_reduct` is QuickReduct plus a backward pruning step
  * `all_reducts` is the exhaustive search
  * `MDLPDiscretizer` is an alternative discretization, used only as a sensitivity check

## 4. How to check you got the same results
In `results/cv_summary.csv`, the `FULL` row should show MCC mean **0.2959**, and the `EF3_a1.0` row (our Rough Set reduct) should show MCC mean **0.2789**. The results are fixed by random seeds, so every computer should give the same numbers (tiny differences can appear with very different scikit-learn versions).

In `results/audit.json` you should see `"rows": 2109`, class counts `1783 / 326`, and `"conflicting_feature_vector_groups": 20`.
