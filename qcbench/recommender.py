"""Recommender (RQ5): given a circuit, which pipeline should compile it?

The grid gives, for every circuit and candidate pipeline, the value of each
target measure after mapping (estimated fidelity, two-qubit count, ...) and
the noisy grid gives the noisy fidelity. Recommending is picking the
pipeline whose value is best; a recommender is judged by its REGRET: the
target value it gives up against the best pipeline for that circuit (0 =
picked a winner). Accuracy counts a pick as right when its regret is within
a tolerance, so ties between pipelines do not count against anyone.

Recommenders, from dumbest to most fitted:

    Constant(p)        always pipeline p ("always Qiskit L3" is the plan's
                       baseline; "always P4" is the strongest constant)
    BestOnTraining     the single pipeline with the lowest mean regret on the
                       training circuits
    HandRule           the rule read off the grid by eye: small circuits
                       (total gates <= 60) to greedy Pauli, the rest to P4
    SizeRule           the same shape of rule, but the threshold and the two
                       pipelines are fitted on the training circuits
    Tree               DecisionTreeClassifier on the circuit features
                       (qcbench.features), label = the circuit's best pipeline
    RegretTree         DecisionTreeRegressor predicting every candidate's
                       regret from the features; recommend the argmin

Everything is evaluated leave-one-family-out (sklearn LeaveOneGroupOut
with family as the group), so a recommender only gets credit for carrying
over to a kind of circuit it has not seen. The family table (family ->
winning pipeline) cannot be tested that way, so it is tested
leave-one-circuit-out within the family: predict a circuit from the other
sizes of its family.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

from qcbench.config import SEED
from qcbench.features import FEATURES

CANDIDATES = ["p0_baseline", "p1_gatelevel", "p2_zx", "p2_zx_teleport_raw", "p3_pauli", "p4_mixed",
              "ref_qiskit", "ref_tket"]


@dataclass(frozen=True)
class Target:
    name: str
    column: str
    higher_is_better: bool
    relative: bool      # regret as a fraction of the best value (counts) or absolute (fidelities)
    tol: float          # a pick within tol of the best counts as a hit
    source: str = "grid"  # "grid" (results.csv) or "noisy" (noisy.csv, mean over informative inputs)


TARGETS = {
    "est_fidelity": Target("est_fidelity", "map_est_fidelity", True, False, 0.005),
    "noisy_fidelity": Target("noisy_fidelity", "noisy_fidelity", True, False, 0.005, "noisy"),
    "two_qubit_gates": Target("two_qubit_gates", "map_two_qubit_gates", False, True, 0.02),
    "total_gates": Target("total_gates", "map_total_gates", False, True, 0.02),
    "depth": Target("depth", "map_depth", False, True, 0.02),
    "t_count": Target("t_count", "map_t_count", False, True, 0.02),
}


# --- values and regret -------------------------------------------------------

def value_table(grid: pd.DataFrame, target: Target, noisy: pd.DataFrame | None = None,
                candidates=CANDIDATES, max_floor: float = 0.5) -> pd.DataFrame:
    """circuits x candidates table of the target's value. Circuits missing a
    candidate are dropped (the caller prints them if it cares)."""
    if target.source == "noisy":
        if noisy is None:
            raise ValueError("noisy targets need the noisy grid")
        d = noisy[(noisy.status == "ok") & noisy.pipeline.isin(candidates) & (noisy.uniform_fidelity <= max_floor)]
        t = d.groupby(["name", "pipeline"])[target.column].mean().unstack()
    else:
        d = grid[(grid.status == "ok") & grid.pipeline.isin(candidates)]
        t = d.pivot(index="name", columns="pipeline", values=target.column)
    t = t.reindex(columns=[c for c in candidates if c in t.columns])
    return t.dropna(axis=0, how="any").astype(float)


def regret_table(values: pd.DataFrame, target: Target) -> pd.DataFrame:
    best = values.max(axis=1) if target.higher_is_better else values.min(axis=1)
    if target.higher_is_better:
        r = values.rsub(best, axis=0)
    else:
        r = values.sub(best, axis=0)
    if target.relative:
        r = r.div(np.maximum(best, 1.0), axis=0)
    return r.clip(lower=0.0)


def winners(regret: pd.DataFrame, tol: float) -> pd.Series:
    """Per circuit, the list of pipelines within tol of the best."""
    return regret.apply(lambda row: [c for c in regret.columns if row[c] <= tol], axis=1)


# --- recommenders ------------------------------------------------------------

class Constant:
    def __init__(self, pipeline: str):
        self.pipeline = pipeline
        self.name = f"always {pipeline}"

    def fit(self, X, R):
        return self

    def predict(self, X) -> list[str]:
        return [self.pipeline] * len(X)

    def describe(self) -> str:
        return self.name


class BestOnTraining(Constant):
    name = "best single pipeline (fitted)"

    def __init__(self):
        self.pipeline = None

    def fit(self, X, R: pd.DataFrame):
        self.pipeline = R.mean().idxmin()
        return self

    def describe(self) -> str:
        return f"always {self.pipeline}"


class HandRule:
    """Read off the FakeGuadalupeV2 grid (PLAN.md, 9 Nov): greedy Pauli wins
    the small circuits, P4 the rest. Fixed, so leave-one-family-out tests
    only whether the rule transfers, not whether it was fitted fairly."""
    name = "hand rule: gates <= 60 -> P3 else P4"

    def __init__(self, threshold: float = 60, small: str = "p3_pauli", large: str = "p4_mixed"):
        self.threshold, self.small, self.large = threshold, small, large

    def fit(self, X, R):
        return self

    def predict(self, X: pd.DataFrame) -> list[str]:
        return [self.small if g <= self.threshold else self.large for g in X.total_gates]

    def describe(self) -> str:
        return f"total_gates <= {self.threshold:g} -> {self.small}, else {self.large}"


class SizeRule(HandRule):
    """HandRule with the threshold and both pipelines chosen on the training
    circuits: the honest version of the hand rule."""
    name = "size rule (fitted)"

    def __init__(self, feature: str = "total_gates"):
        self.feature = feature
        self.threshold = self.small = self.large = None

    def fit(self, X: pd.DataFrame, R: pd.DataFrame):
        x = X[self.feature].to_numpy(float)
        cuts = sorted(set(x))
        best = (np.inf, None)
        for i in range(len(cuts)):
            thr = cuts[i] if i == len(cuts) - 1 else (cuts[i] + cuts[i + 1]) / 2
            lo, hi = x <= thr, x > thr
            small = R[lo].mean().idxmin() if lo.any() else None
            large = R[hi].mean().idxmin() if hi.any() else None
            cost = (R[lo][small].sum() if lo.any() else 0) + (R[hi][large].sum() if hi.any() else 0)
            if cost < best[0] - 1e-12:
                best = (cost, (thr, small or large, large or small))
        self.threshold, self.small, self.large = best[1]
        return self

    def predict(self, X: pd.DataFrame) -> list[str]:
        return [self.small if g <= self.threshold else self.large for g in X[self.feature]]

    def describe(self) -> str:
        return f"{self.feature} <= {self.threshold:g} -> {self.small}, else {self.large}"


class Tree:
    """The plan's DecisionTreeClassifier: label = the circuit's best pipeline.
    Ties at the top are broken towards the pipeline with the lowest mean
    regret over the training circuits, so the labels are not noisy where
    several pipelines tie."""
    name = "decision tree (classifier)"

    def __init__(self, max_depth: int = 3, min_samples_leaf: int = 2, features=FEATURES):
        self.features = list(features)
        self.model = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                            random_state=SEED)

    @staticmethod
    def labels(R: pd.DataFrame, tol: float = 1e-9) -> list[str]:
        order = list(R.mean().sort_values().index)  # preference among ties
        out = []
        for _, row in R.iterrows():
            tied = [c for c in order if row[c] <= row.min() + tol]
            out.append(tied[0])
        return out

    def fit(self, X: pd.DataFrame, R: pd.DataFrame):
        self.model.fit(X[self.features].to_numpy(float), self.labels(R))
        return self

    def predict(self, X: pd.DataFrame) -> list[str]:
        return [str(p) for p in self.model.predict(X[self.features].to_numpy(float))]

    def describe(self) -> str:
        return export_text(self.model, feature_names=self.features, show_weights=False).rstrip()


class RegretTree(Tree):
    """Multi-output regression tree: predict every candidate's regret, pick
    the smallest. Uses how much each pipeline loses, not just who wins."""
    name = "decision tree (regret)"

    def __init__(self, max_depth: int = 3, min_samples_leaf: int = 2, features=FEATURES):
        self.features = list(features)
        self.model = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                           random_state=SEED)
        self.columns = None

    def fit(self, X: pd.DataFrame, R: pd.DataFrame):
        self.columns = list(R.columns)
        self.model.fit(X[self.features].to_numpy(float), R.to_numpy(float))
        return self

    def predict(self, X: pd.DataFrame) -> list[str]:
        pred = self.model.predict(X[self.features].to_numpy(float))
        return [self.columns[i] for i in np.argmin(pred, axis=1)]

    def describe(self) -> str:
        txt = export_text(self.model, feature_names=self.features, decimals=3)
        return txt.rstrip() + "  (leaf values: predicted regret per " + ", ".join(self.columns) + ")"


def default_methods() -> list:
    return [Constant("ref_qiskit"), Constant("p4_mixed"), BestOnTraining(), HandRule(), SizeRule(),
            Tree(), RegretTree()]


# --- evaluation --------------------------------------------------------------

def evaluate(method_factory, X: pd.DataFrame, R: pd.DataFrame, groups: pd.Series, tol: float) -> pd.DataFrame:
    """Leave-one-family-out. method_factory() returns a fresh recommender.
    Returns one row per circuit: held-out family, chosen pipeline, regret, hit."""
    X = X.loc[R.index]
    g = groups.loc[R.index].to_numpy()
    rows = []
    for tr, te in LeaveOneGroupOut().split(X, groups=g):
        m = method_factory().fit(X.iloc[tr], R.iloc[tr])
        picks = m.predict(X.iloc[te])
        for i, p in zip(te, picks):
            name = R.index[i]
            r = float(R.loc[name, p])
            rows.append({"name": name, "family": g[i], "chosen": p, "regret": r, "hit": r <= tol})
    return pd.DataFrame(rows).set_index("name")


def family_table_eval(R: pd.DataFrame, groups: pd.Series, tol: float) -> pd.DataFrame:
    """Leave-one-circuit-out within family: recommend the pipeline with the
    lowest mean regret on the OTHER circuits of the same family."""
    g = groups.loc[R.index]
    rows = []
    for name in R.index:
        others = R[(g == g[name]).to_numpy() & (R.index != name)]
        p = others.mean().idxmin() if len(others) else R.loc[name].idxmin()
        r = float(R.loc[name, p])
        rows.append({"name": name, "family": g[name], "chosen": p, "regret": r, "hit": r <= tol})
    return pd.DataFrame(rows).set_index("name")


def summarise(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """methods x (accuracy, mean regret, max regret, n)."""
    out = {}
    for k, d in results.items():
        out[k] = {"accuracy": d.hit.mean(), "mean regret": d.regret.mean(), "max regret": d.regret.max(),
                  "n": len(d)}
    return pd.DataFrame(out).T


def per_family(results: dict[str, pd.DataFrame], what: str = "regret") -> pd.DataFrame:
    """methods x families of mean regret (or accuracy with what='hit')."""
    return pd.DataFrame({k: d.groupby("family")[what].mean() for k, d in results.items()}).T


def family_winners(R: pd.DataFrame, groups: pd.Series, tol: float) -> pd.DataFrame:
    """The win matrix's cells for one target: per family, the pipeline with
    the lowest mean regret, its mean regret, and the share of the family's
    circuits on which it is within tol of the best."""
    g = groups.loc[R.index]
    rows = {}
    for fam, d in R.groupby(g.to_numpy()):
        p = d.mean().idxmin()
        rows[fam] = {"winner": p, "mean regret": d[p].mean(), "share within tol": (d[p] <= tol).mean(),
                     "n": len(d)}
    return pd.DataFrame(rows).T
