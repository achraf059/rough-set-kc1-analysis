"""Classical (Pawlak) rough set tools for a discretized decision table.

Objects = software modules, condition attributes = discretized metrics,
decision = defects. Everything here is written out by hand so it can be explained.
"""
import numpy as np
import pandas as pd


class EqualFrequencyDiscretizer:
    """Equal-frequency (quantile) binning. Cut points are learned from the data passed to fit()
    only, so inside cross-validation they come from the training fold alone.
    Repeated quantiles (heavy ties, e.g. many zeros) are merged, so a metric may get fewer bins."""

    def __init__(self, n_bins=3):
        self.n_bins = n_bins

    def fit(self, X: pd.DataFrame):
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.cuts_ = {c: np.unique(np.quantile(X[c].to_numpy(), qs)) for c in X.columns}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # bin index = number of cut points strictly below the value (value == cut goes to the lower bin)
        return pd.DataFrame({c: np.searchsorted(self.cuts_[c], X[c].to_numpy(), side="left")
                             for c in X.columns}, index=X.index)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class DecisionTable:
    """Fast indiscernibility computations on integer-coded condition attributes."""

    def __init__(self, Xd: pd.DataFrame, y):
        self.attrs = list(Xd.columns)
        self.codes = Xd.to_numpy().astype(np.int64)
        self.y = np.asarray(y).astype(np.int64)
        self.radix = self.codes.max(axis=0) + 1
        self.n = len(self.y)

    def granules(self, subset):
        """Label every object with the id of its equivalence class under IND(subset)."""
        if len(subset) == 0:
            return np.zeros(self.n, dtype=np.int64)
        idx = [self.attrs.index(a) for a in subset]
        key = np.zeros(self.n, dtype=np.int64)
        for j in idx:  # mixed-radix number: unique per combination of bin values
            key = key * self.radix[j] + self.codes[:, j]
        return np.unique(key, return_inverse=True)[1]

    def positive_region_mask(self, subset):
        """True for objects whose whole equivalence class has a single decision value."""
        g = self.granules(subset)
        size = np.bincount(g)
        pos = np.bincount(g, weights=self.y)
        pure = (pos == 0) | (pos == size)
        return pure[g]

    def gamma(self, subset):
        """Dependency degree gamma_subset(D) = |POS_subset(D)| / |U|."""
        return self.positive_region_mask(subset).mean()

    def approximations(self, subset, target_value=1):
        """Lower/upper approximation and boundary of the class {defects == target_value}."""
        g = self.granules(subset)
        size = np.bincount(g)
        hit = np.bincount(g, weights=(self.y == target_value))
        lower = (hit == size)[g]
        upper = (hit > 0)[g]
        return {"lower": int(lower.sum()), "upper": int(upper.sum()),
                "boundary": int((upper & ~lower).sum()),
                "target_size": int((self.y == target_value).sum()),
                "accuracy_of_approximation": float(lower.sum() / upper.sum()) if upper.sum() else float("nan")}


def core_by_removal(dt: DecisionTable, tol=1e-12):
    """Core = attributes whose single removal lowers gamma_C(D).
    For positive-region reducts this equals the intersection of all reducts."""
    full = dt.gamma(dt.attrs)
    return [a for a in dt.attrs if dt.gamma([b for b in dt.attrs if b != a]) < full - tol]


def quick_reduct(dt: DecisionTable, alpha=1.0, tol=1e-12):
    """QuickReduct (Chouchoulas & Shen): greedy forward selection on the dependency degree,
    stopping when gamma(R) == gamma(C). Followed by a backward pass that drops any attribute
    whose removal keeps gamma(R) == gamma(C), which guarantees the result is a true reduct
    (no attribute can be removed), not just a super-reduct.
    Ties are broken by the fixed attribute order, so the result is deterministic.
    alpha < 1 gives an approximate reduct: the target becomes alpha * gamma(C), i.e. we accept
    losing up to (1 - alpha) of the positive region in exchange for fewer attributes."""
    target = alpha * dt.gamma(dt.attrs)
    R, trace = [], []
    while dt.gamma(R) < target - tol:
        best, best_g = None, -1.0
        for a in dt.attrs:
            if a in R:
                continue
            g = dt.gamma(R + [a])
            if g > best_g + tol:
                best, best_g = a, g
        R.append(best)
        trace.append((best, best_g))
    removed = []
    for a in list(R):
        rest = [b for b in R if b != a]
        if dt.gamma(rest) >= target - tol:
            R = rest
            removed.append(a)
    return R, {"gamma_full": dt.gamma(dt.attrs), "alpha": alpha, "forward_trace": trace, "backward_removed": removed}


def all_reducts(dt: DecisionTable, tol=1e-12):
    """Exhaustive search over all 2^|C| subsets (feasible for 21 attributes).
    A subset is a reduct iff gamma(S) == gamma(C) and removing any single attribute lowers it."""
    m = len(dt.attrs)
    target = dt.gamma(dt.attrs)
    ok = np.zeros(1 << m, dtype=bool)
    # gamma is monotone, so a subset can only reach the target if it is not below it; evaluate all
    for mask in range(1 << m):
        subset = [dt.attrs[j] for j in range(m) if mask >> j & 1]
        ok[mask] = dt.gamma(subset) >= target - tol
    reducts = []
    for mask in np.flatnonzero(ok):
        if all(not ok[mask & ~(1 << j)] for j in range(m) if mask >> j & 1):
            reducts.append([dt.attrs[j] for j in range(m) if mask >> j & 1])
    return reducts


def _entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return -(p * np.log2(p)).sum()


class MDLPDiscretizer:
    """Supervised entropy-based discretization with the MDL stopping rule
    (Fayyad & Irani, 1993). Cut points are chosen where they best separate defective from
    non-defective modules; a metric that never passes the MDL test gets a single bin
    (i.e. it carries no usable class information after discretization)."""

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y).astype(int)
        self.cuts_ = {c: np.array(sorted(self._cuts(X[c].to_numpy(dtype=float), y))) for c in X.columns}
        return self

    def transform(self, X):
        return pd.DataFrame({c: np.searchsorted(self.cuts_[c], X[c].to_numpy(), side="left")
                             for c in X.columns}, index=X.index)

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

    def _cuts(self, x, y):
        order = np.argsort(x, kind="mergesort")
        x, y = x[order], y[order]
        out = []
        self._split(x, y, out)
        return out

    def _split(self, x, y, out):
        n = len(y)
        if n < 2:
            return
        tot = np.bincount(y, minlength=2)
        ent = _entropy(tot)
        cum = np.cumsum(np.eye(2, dtype=int)[y], axis=0)  # class counts of the left part
        best = None
        for i in np.flatnonzero(x[1:] != x[:-1]):  # candidate boundary between i and i+1
            left, right = cum[i], tot - cum[i]
            nl = i + 1
            e = (nl * _entropy(left) + (n - nl) * _entropy(right)) / n
            if best is None or e < best[0]:
                best = (e, i, left, right)
        if best is None:
            return
        e, i, left, right = best
        gain = ent - e
        k, k1, k2 = (tot > 0).sum(), (left > 0).sum(), (right > 0).sum()
        delta = np.log2(3 ** k - 2) - (k * ent - k1 * _entropy(left) - k2 * _entropy(right))
        if gain <= (np.log2(n - 1) + delta) / n:
            return
        out.append((x[i] + x[i + 1]) / 2)
        self._split(x[: i + 1], y[: i + 1], out)
        self._split(x[i + 1:], y[i + 1:], out)
