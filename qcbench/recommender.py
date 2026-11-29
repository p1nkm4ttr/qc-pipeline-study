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
from qcbench.noisy import informative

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

def current_rows(df: pd.DataFrame, hashes: dict[str, str] | None = None, dropped: dict | None = None) -> pd.DataFrame:
    """Drop rows made from another revision of a benchmark circuit than the
    reference: `hashes` (circuit -> hash of the CURRENT benchmark file, what
    the scripts pass) or, without it, the first p0_baseline row's hash in the
    frame. Stale rows a scoped resume left behind must not enter a comparison
    (same rule as scripts/summarise.py ratios()). `dropped` collects
    {circuit: reason} for circuits that lost rows."""
    if "circuit_hash" not in df.columns:
        return df
    if hashes is not None:
        unknown = ~df.name.isin(hashes)
        if unknown.any():
            if dropped is not None:
                for name, k in df[unknown].groupby("name").size().items():
                    dropped[name] = f"{k} rows for a circuit that is not in the current benchmark set"
            df = df[~unknown]
        ref = df.name.map(hashes)
    else:
        base = df[df.pipeline == "p0_baseline"].drop_duplicates("name").set_index("name").circuit_hash.astype(str)
        ref = df.name.map(base)
    own = df.circuit_hash.astype(str)
    ok = ref.isna() | (own.str.len() == 0) | (ref.str.len() == 0) | (own == ref)
    if dropped is not None and not ok.all():
        for name, k in df[~ok].groupby("name").size().items():
            dropped[name] = f"{k} rows from an older benchmark file"
    return df[ok]


def value_table(grid: pd.DataFrame, target: Target, noisy: pd.DataFrame | None = None,
                candidates=CANDIDATES, max_floor: float = 0.5, dropped: dict | None = None,
                hashes: dict[str, str] | None = None) -> pd.DataFrame:
    """circuits x candidates table of the target's value. Circuits missing a
    candidate are dropped (the caller prints them if it cares); a candidate
    with NO rows at all is an error, since the comparison is defined over all
    of them. For the noisy target a circuit also needs, on every input it is
    scored on, the SAME simulation method for every candidate (an exact row
    against a sampled one is partly a measurement difference) and the same
    set of informative inputs for every candidate (a pipeline with only its
    |0> row left would be scored on a different question). Which rows are
    informative is qcbench.noisy.informative: the floor rule, and Trotter
    on the Neel input instead of |0>. `dropped`, if
    given, collects {circuit: reason} for the caller to print; `hashes`
    (circuit -> current benchmark hash) is the reference for stale rows."""
    if target.source == "noisy":
        if noisy is None:
            raise ValueError("noisy targets need the noisy grid")
        d = noisy[(noisy.status == "ok") & noisy.pipeline.isin(candidates)]
        missing = sorted(set(candidates) - set(d.pipeline))
        if missing:
            raise ValueError(f"no ok noisy rows for candidate(s) {missing}; the comparison needs all of {list(candidates)}")
        d = current_rows(d, hashes, dropped)
        had_rows = set(d.name)
        d = informative(d, max_floor)
        if dropped is not None:
            for name in sorted(had_rows - set(d.name)):
                dropped.setdefault(name, "no informative input (every row above the floor, or on an eigenstate input)")
        keep = []
        for name, g in d.groupby("name"):
            inputs = set.intersection(*(set(gp.input_state) for _, gp in g.groupby("pipeline")))
            g = g[g.input_state.isin(inputs)]
            if not inputs:
                if dropped is not None:
                    dropped[name] = "no input informative for every candidate"
                continue
            if "method" in g.columns and (g.groupby("input_state").method.nunique() > 1).any():
                if dropped is not None:
                    dropped[name] = "mixed simulation methods: " + ", ".join(sorted(g.method.unique()))
                continue
            keep.append(g)
        d = pd.concat(keep) if keep else d.iloc[0:0]
        t = d.groupby(["name", "pipeline"])[target.column].mean().unstack()
    else:
        d = grid[(grid.status == "ok") & grid.pipeline.isin(candidates)]
        missing = sorted(set(candidates) - set(d.pipeline))
        if missing:
            raise ValueError(f"no ok grid rows for candidate(s) {missing}; the comparison needs all of {list(candidates)}")
        d = current_rows(d, hashes, dropped)
        t = d.pivot(index="name", columns="pipeline", values=target.column)
    t = t.reindex(columns=list(candidates))
    if dropped is not None:
        for name in t.index[t.isna().any(axis=1)]:
            dropped.setdefault(name, "missing candidate rows: " + ", ".join(t.columns[t.loc[name].isna()]))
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
    lowest mean regret on the OTHER circuits of the same family. A circuit
    that is alone in its family is predicted from all other circuits instead
    (never from its own row, which would be a perfect leak)."""
    g = groups.loc[R.index]
    rows = []
    for name in R.index:
        others = R[(g == g[name]).to_numpy() & (R.index != name)]
        if not len(others):
            others = R[R.index != name]
        p = others.mean().idxmin()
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
    the lowest mean regret, its mean regret, the share of the family's
    circuits on which it is within tol of the best, and 'n tied', the number
    of candidates whose mean regret is within tol of the lowest. When every
    candidate ties (T count on QAOA: nobody has a T gate to remove) the
    winner is 'tie', not whichever column idxmin happens to return first."""
    g = groups.loc[R.index]
    rows = {}
    for fam, d in R.groupby(g.to_numpy()):
        means = d.mean()
        p = means.idxmin()
        tied = int((means <= means.min() + tol).sum())
        rows[fam] = {"winner": "tie" if tied == len(means) else p, "mean regret": d[p].mean(),
                     "share within tol": (d[p] <= tol).mean(), "n": len(d), "n tied": tied}
    return pd.DataFrame(rows).T
