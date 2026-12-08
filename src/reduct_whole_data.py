"""Descriptive rough set analysis on the WHOLE dataset (for the report's Rough Set section only;
never used to pick features for evaluation). Writes results/reduct_whole_data.json."""
import json, sys, time
from pathlib import Path
from load_data import load_kc1, FEATURES, TARGET
from rough_set import (EqualFrequencyDiscretizer, MDLPDiscretizer, DecisionTable,
                       quick_reduct, core_by_removal, all_reducts)

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
df = load_kc1()
X, y = df[FEATURES], df[TARGET]
settings = {"EF3": lambda: EqualFrequencyDiscretizer(3).fit_transform(X),
            "EF5": lambda: EqualFrequencyDiscretizer(5).fit_transform(X),
            "MDLP": lambda: MDLPDiscretizer().fit_transform(X, y)}
exhaustive = "--exhaustive" in sys.argv
res = {}
for name, make in settings.items():
    Xd = make()
    dt = DecisionTable(Xd, y)
    R, info = quick_reduct(dt)
    Ra, info_a = quick_reduct(dt, alpha=0.9)
    r = {"bins_per_metric": {c: int(Xd[c].nunique()) for c in FEATURES},
         "n_granules_full": int(dt.granules(FEATURES).max() + 1),
         "gamma_full": round(float(info["gamma_full"]), 4),
         "defective_class_approximation_full": dt.approximations(FEATURES, 1),
         "core_by_removal": core_by_removal(dt),
         "quickreduct_strict": R, "quickreduct_strict_size": len(R),
         "quickreduct_strict_trace": [(a, round(float(g), 4)) for a, g in info["forward_trace"]],
         "quickreduct_alpha0.9": Ra, "quickreduct_alpha0.9_size": len(Ra),
         "quickreduct_alpha0.9_gamma": round(float(dt.gamma(Ra)), 4)}
    if exhaustive and name == "EF3":
        t = time.time()
        reds = all_reducts(dt)
        sizes = [len(s) for s in reds]
        core = sorted(set.intersection(*map(set, reds)), key=FEATURES.index)
        r["exhaustive"] = {"n_reducts": len(reds), "min_size": min(sizes), "max_size": max(sizes),
                           "minimal_reducts": [s for s in reds if len(s) == min(sizes)],
                           "core_as_intersection": core, "seconds": round(time.time() - t)}
    res[name] = r
    print(name, json.dumps({k: v for k, v in r.items() if k != "bins_per_metric"}, default=str)[:1500])
(OUT / ("reduct_whole_data" + ("_exhaustive" if exhaustive else "") + ".json")).write_text(json.dumps(res, indent=2, default=int))
