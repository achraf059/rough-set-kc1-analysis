"""Main experiment: Decision Tree on the full 21 metrics vs. on the rough-set reduct.

Leakage rule: inside every fold, the discretization cut points AND the reduct are computed
from the training fold only. The decision tree is trained on the ORIGINAL numeric values of the
selected metrics (discretization is only used by the rough set step), so the only thing that
differs between the two arms is which columns the tree may use.
Protocol: stratified 10-fold CV repeated 5 times (seeds 0-4) = 50 train/test splits.
"""
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             matthews_corrcoef, roc_auc_score, average_precision_score, confusion_matrix)
from load_data import load_kc1, FEATURES, TARGET
from rough_set import EqualFrequencyDiscretizer, MDLPDiscretizer, DecisionTable, quick_reduct

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
METRICS = ["accuracy", "precision", "recall", "f1", "mcc", "roc_auc", "pr_auc"]
DISC = {"EF3": lambda Xtr, ytr: EqualFrequencyDiscretizer(3).fit(Xtr),
        "EF5": lambda Xtr, ytr: EqualFrequencyDiscretizer(5).fit(Xtr),
        "MDLP": lambda Xtr, ytr: MDLPDiscretizer().fit(Xtr, ytr)}
# primary setting first; the others are pre-declared sensitivity checks, all reported
SETTINGS = [("EF3", 1.0), ("EF3", 0.9), ("EF5", 1.0), ("EF5", 0.9), ("MDLP", 1.0), ("MDLP", 0.9)]


def scores(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "mcc": matthews_corrcoef(y, pred),
            "roc_auc": roc_auc_score(y, prob), "pr_auc": average_precision_score(y, prob),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def fit_eval(Xtr, ytr, Xte, yte, cols):
    clf = DecisionTreeClassifier(random_state=42)  # default settings, identical for both arms
    clf.fit(Xtr[cols], ytr)
    return scores(yte, clf.predict(Xte[cols]), clf.predict_proba(Xte[cols])[:, 1])


def main():
    df = load_kc1()
    X, y = df[FEATURES], df[TARGET].to_numpy()
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=0)
    rows, reducts = [], {s: [] for s in SETTINGS}
    rng = np.random.default_rng(123)
    for fold, (tr, te) in enumerate(cv.split(X, y)):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
        rows.append({"fold": fold, "setting": "FULL", "n_features": 21, **fit_eval(Xtr, ytr, Xte, yte, FEATURES)})
        disc_cache = {}
        for name, alpha in SETTINGS:
            if name not in disc_cache:
                d = DISC[name](Xtr, ytr)
                disc_cache[name] = DecisionTable(d.transform(Xtr), ytr)
            R, _ = quick_reduct(disc_cache[name], alpha=alpha)
            reducts[(name, alpha)].append(R)
            rows.append({"fold": fold, "setting": f"{name}_a{alpha}", "n_features": len(R),
                         **fit_eval(Xtr, ytr, Xte, yte, R)})
            if name == "EF3":  # control: random metrics, same count as the reduct in this fold
                Rr = list(rng.choice(FEATURES, size=len(R), replace=False))
                rows.append({"fold": fold, "setting": f"RANDOM_same_size_as_EF3_a{alpha}",
                             "n_features": len(Rr), **fit_eval(Xtr, ytr, Xte, yte, Rr)})
        print("fold", fold, "done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "cv_per_fold.csv", index=False)

    summary = res.groupby("setting", sort=False)[["n_features"] + METRICS].agg(["mean", "std"]).round(4)
    summary.to_csv(OUT / "cv_summary.csv")
    full = res[res.setting == "FULL"].set_index("fold")
    tests, stab = {}, {}
    keys = [f"{n}_a{a}" for n, a in SETTINGS] + [f"RANDOM_same_size_as_EF3_a{a}" for a in (1.0, 0.9)]
    for key in keys:
        red = res[res.setting == key].set_index("fold")
        tests[key] = {}
        for m in METRICS:
            diff = red[m] - full[m]
            p = wilcoxon(red[m], full[m]).pvalue if (diff != 0).any() else 1.0
            tests[key][m] = {"mean_diff_reduced_minus_full": round(diff.mean(), 4),
                             "folds_reduced_better": int((diff > 0).sum()), "folds_equal": int((diff == 0).sum()),
                             "wilcoxon_p": round(float(p), 4)}
    for (name, alpha), Rs in reducts.items():
        key = f"{name}_a{alpha}"
        cnt = Counter(a for R in Rs for a in R)
        stab[key] = {"size_min": min(map(len, Rs)), "size_max": max(map(len, Rs)),
                     "n_distinct_reducts": len({tuple(sorted(R)) for R in Rs}),
                     "selection_frequency_pct": {a: round(100 * cnt[a] / len(Rs)) for a in FEATURES},
                     "most_common_reduct": list(Counter(tuple(R) for R in Rs).most_common(1)[0][0])}
    pooled = res.groupby("setting", sort=False)[["tp", "fp", "tn", "fn"]].sum()
    pooled.to_csv(OUT / "cv_pooled_confusion.csv")
    (OUT / "cv_tests.json").write_text(json.dumps(tests, indent=2))
    (OUT / "reduct_stability.json").write_text(json.dumps(stab, indent=2))
    print(summary.to_string())
    for k in keys:
        print(k, {m: (v["mean_diff_reduced_minus_full"], v["wilcoxon_p"]) for m, v in tests[k].items()})
    print(pooled)


if __name__ == "__main__":
    main()
