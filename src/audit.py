"""Step 1: programmatic audit of the PROMISE KC1 file. Writes results/audit.json and audit tables."""
import hashlib, json
import numpy as np
import pandas as pd
from load_data import load_kc1, DATA, FEATURES, TARGET
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)

df = load_kc1()
X, y = df[FEATURES], df[TARGET]
a = {}
a["file_sha256"] = hashlib.sha256(DATA.read_bytes()).hexdigest()
a["rows"], a["columns"] = df.shape
a["missing_values"] = int(df.isna().sum().sum())
a["class_counts"] = {"non_defective(0)": int((y == 0).sum()), "defective(1)": int((y == 1).sum())}
a["class_pct_defective"] = round(100 * y.mean(), 2)

a["exact_duplicate_rows_extra_copies"] = int(df.duplicated().sum())
a["rows_in_exact_duplicate_groups"] = int(df.duplicated(keep=False).sum())
a["distinct_rows"] = int(len(df.drop_duplicates()))

g = df.groupby(FEATURES, sort=False)[TARGET].agg(["size", "nunique", "sum"])
a["distinct_feature_vectors"] = int(len(g))
a["feature_vector_groups_with_2plus_rows"] = int((g["size"] > 1).sum())
a["rows_sharing_a_feature_vector"] = int(g.loc[g["size"] > 1, "size"].sum())
conf = g[g["nunique"] > 1]
a["conflicting_feature_vector_groups"] = int(len(conf))
a["rows_in_conflicting_groups"] = int(conf["size"].sum())
a["defective_rows_in_conflicting_groups"] = int(conf["sum"].sum())
# raw-data positive region: rows whose exact feature vector has a single label
a["raw_positive_region_rows"] = int(len(df) - conf["size"].sum())
a["raw_dependency_gamma"] = round(a["raw_positive_region_rows"] / len(df), 4)
top = g.sort_values("size", ascending=False).head(10).reset_index()
top.to_csv(OUT / "audit_largest_identical_groups.csv", index=False)

desc = X.describe().T
desc["n_unique"] = X.nunique()
desc["pct_zero"] = (X == 0).mean() * 100
desc["negative_values"] = (X < 0).sum()
desc["skew"] = X.skew()
desc.round(3).to_csv(OUT / "audit_feature_summary.csv")

# unusual values
unusual = {}
unusual["negative_values_total"] = int((X < 0).sum().sum())
unusual["loc_lt_lOCode_rows"] = int((df["loc"] < df["lOCode"]).sum())
unusual["n_ne_totalOp_plus_totalOpnd"] = int((df["n"] != df["total_Op"] + df["total_Opnd"]).sum())
unusual["branchCount_ne_2vg_minus_1_rows"] = int((df["branchCount"] != 2 * df["v(g)"] - 1).sum())
unusual["zero_length_n_rows"] = int((df["n"] == 0).sum())
a["unusual_checks"] = unusual

corr = X.corr(method="spearman")
corr.round(3).to_csv(OUT / "audit_spearman_corr.csv")
pairs = []
for i, c1 in enumerate(FEATURES):
    for c2 in FEATURES[i + 1:]:
        if abs(corr.loc[c1, c2]) >= 0.95:
            pairs.append((c1, c2, round(float(corr.loc[c1, c2]), 3)))
a["spearman_pairs_abs_ge_0.95"] = sorted(pairs, key=lambda p: -abs(p[2]))
(OUT / "audit.json").write_text(json.dumps(a, indent=2))
print(json.dumps(a, indent=2))
print(desc.round(2)[["min", "50%", "max", "n_unique", "pct_zero", "skew"]])
print(top)
