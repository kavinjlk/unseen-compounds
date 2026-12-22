"""Compare two cross-validation questions on artificial adsorption curves."""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, LeaveOneGroupOut
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


@dataclass(frozen=True)
class Panel:
    inputs: np.ndarray
    uptake: np.ndarray
    compound: np.ndarray


def simulate(seed=71, size=12, levels=25):
    """Invent a dimensionless saturation curve for each artificial compound."""
    if size < 4 or levels < 3:
        raise ValueError("Need at least four compounds and three concentrations")
    rng = np.random.default_rng(seed)
    # These features are abstract coordinates, not molecular measurements.
    a, b = rng.uniform(-1, 1, (2, size))
    capacity = 1.4 + 0.35 * a + rng.uniform(-0.38, 0.38, size)
    affinity = np.exp(1.1 * b)
    log_c = np.linspace(-3, 3, levels)
    index = np.repeat(np.arange(size), levels)
    x = np.column_stack((np.tile(log_c, size), a[index], b[index]))
    kc = affinity[index] * np.exp(x[:, 0])
    truth = capacity[index] * kc / (1 + kc)
    observed = truth * rng.lognormal(0, 0.035, len(index))
    return Panel(x, observed, index)


class Candidate(NamedTuple):
    title: str
    estimator: object
    options: dict


def candidates(seed):
    """Two alternatives per learner. GridSearchCV clones each pipeline."""
    return [
        Candidate("Random forest", RandomForestRegressor(
            n_estimators=32, random_state=seed), {"min_samples_leaf": [1, 4]}),
        Candidate("Boosted trees", GradientBoostingRegressor(
            n_estimators=45, random_state=seed), {"max_depth": [2, 3]}),
        Candidate("Support vector", SVR(epsilon=0.025), {"C": [0.5, 5.0]}),
        Candidate("Neural net", MLPRegressor(
            solver="lbfgs", activation="tanh", hidden_layer_sizes=(10,),
            random_state=seed, max_iter=800), {"alpha": [0.04, 0.4]}),
    ]


def partitions(panel, seed, by_compound):
    """The two experiments have equal outer training sizes on a balanced panel."""
    groups, counts = np.unique(panel.compound, return_counts=True)
    if len(groups) < 4 or len(np.unique(counts)) != 1:
        raise ValueError("A balanced panel of at least four compounds is required")
    scheme = (LeaveOneGroupOut() if by_compound else
              KFold(n_splits=len(groups), shuffle=True, random_state=seed))
    for learn, check in scheme.split(panel.inputs, groups=panel.compound if by_compound else None):
        familiar = np.isin(panel.compound[check], panel.compound[learn])
        if (by_compound and familiar.any()) or (not by_compound and not familiar.all()):
            raise ValueError("The fold violates the requested compound coverage")
        yield learn, check


def tune_once(panel, learn, check, candidate):
    """All feature scaling and hyperparameter selection happen within training."""
    regressor = make_pipeline(StandardScaler(), candidate.estimator)
    options = {f"{regressor.steps[-1][0]}__{key}": vals
               for key, vals in candidate.options.items()}
    search = GridSearchCV(regressor, options, scoring="neg_mean_absolute_error",
                          cv=GroupKFold(3), error_score="raise")
    search.fit(panel.inputs[learn], panel.uptake[learn], groups=panel.compound[learn])
    chosen = next(iter(search.best_params_.values()))
    return search.predict(panel.inputs[check]), chosen


def evaluate(panel, seed, learners):
    """Return paired out-of-fold predictions and fold-level tuning choices."""
    forecasts, decisions = {}, []
    for by_compound, label in [(False, "rows"), (True, "compounds")]:
        splits = list(partitions(panel, seed, by_compound))
        for learner in learners:
            output = np.full(panel.uptake.shape, np.nan)
            for fold, (learn, check) in enumerate(splits, start=1):
                if np.isfinite(output[check]).any():
                    raise ValueError("Duplicate test predictions")
                output[check], choice = tune_once(panel, learn, check, learner)
                decisions.append((learner.title, label, fold, next(iter(learner.options)), choice))
            if not np.isfinite(output).all():
                raise ValueError("Incomplete predictions")
            forecasts[learner.title, label] = output
    return forecasts, decisions
