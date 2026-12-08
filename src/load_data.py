"""Load the PROMISE KC1 ARFF file (2,109-instance version) into a DataFrame."""
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "kc1.arff"
FEATURES = ["loc", "v(g)", "ev(g)", "iv(g)", "n", "v", "l", "d", "i", "e", "b", "t",
            "lOCode", "lOComment", "lOBlank", "locCodeAndComment", "uniq_Op",
            "uniq_Opnd", "total_Op", "total_Opnd", "branchCount"]
TARGET = "defects"


def read_arff(path=DATA):
    names, rows, in_data = [], [], False
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        low = s.lower()
        if low.startswith("@attribute"):
            names.append(s.split()[1])
        elif low.startswith("@data"):
            in_data = True
        elif in_data:
            rows.append([v.strip() for v in s.split(",")])
    return pd.DataFrame(rows, columns=names)


def load_kc1(path=DATA):
    df = read_arff(path)
    assert list(df.columns) == FEATURES + [TARGET], f"unexpected columns: {list(df.columns)}"
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c])
    df[TARGET] = df[TARGET].map({"true": 1, "false": 0})
    assert df[TARGET].notna().all()
    return df
