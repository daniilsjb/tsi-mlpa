"""The evaluation protocol: cross-validation, scoring, and paired tests between models."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_predict, cross_validate

from tcap.config import MODELS_DIR
from tcap.dataset import TARGET

# The cached predictions and timings of the evaluated models.
EVALUATION_DIR = MODELS_DIR / "evaluation"

# The display formats of the columns of `paired_tests`.
TEST_FORMAT = {
    "classes": "{:.0f}",
    "median_difference": "{:.3f}",
    "candidate_wins": "{:.1%}",
    "reference_wins": "{:.1%}",
    "weighted_mean_gain": "{:+.3f}",
    "p_value": "{:.2g}",
    "p_holm": "{:.2g}",
    "weighted_mean": "{:.3f}",
}


def within_class_rho(predictions: pd.Series, mutants: pd.DataFrame) -> pd.Series:
    """Spearman's rho between the predicted and the true TCAP in every class that can be ranked."""
    rho = {}

    for key, rows in mutants.groupby(["projectId", "className"]).indices.items():
        y_true = mutants[TARGET].iloc[rows]
        y_pred = predictions.iloc[rows]

        # Classes with a single mutant or a constant TCAP cannot be ranked.
        if y_true.nunique() < 2:
            continue

        # A constant prediction ranks nothing, so its rho is undefined.
        if y_pred.nunique() < 2:
            rho[key] = np.nan
            continue

        rho[key] = spearmanr(y_pred, y_true).statistic

    return pd.Series(rho).rename_axis(["projectId", "className"])


def project_medians(class_rho: pd.Series) -> pd.Series:
    """The median rho of every project, together with the median of medians."""
    medians = class_rho.groupby("projectId").median()
    medians["Median"] = medians.median()
    return medians


def weighted_mean(class_rho: pd.Series, class_sizes: pd.Series) -> float:
    """The mean rho over the classes where it is defined, weighted by their numbers of mutants."""
    defined = class_rho.dropna()
    return np.average(defined, weights=class_sizes.loc[defined.index])


def grouped_folds(mutants: pd.DataFrame) -> pd.Series:
    """The fold of every mutant: the classes of each project split into 10 folds, or one per class if fewer."""
    folds = pd.Series(0, index=mutants.index, name="fold")

    for rows in mutants.groupby("projectId").indices.values():
        classes = mutants["className"].iloc[rows]
        splitter = GroupKFold(n_splits=min(10, classes.nunique()))

        for fold, (_, test) in enumerate(splitter.split(rows, groups=classes)):
            folds.iloc[rows[test]] = fold

    return folds


def evaluate(name: str, pipeline, features: pd.DataFrame, mutants: pd.DataFrame, groups: pd.Series) -> pd.Series:
    """Held-out predictions of a pipeline, holding out each group of a project in turn, cached under `name`."""
    path = EVALUATION_DIR / f"{name}.parquet"

    if not path.exists():
        predictions = pd.Series(np.nan, index=mutants.index)

        for rows in mutants.groupby("projectId").indices.values():
            predictions.iloc[rows] = cross_val_predict(
                pipeline,
                features.iloc[rows],
                mutants[TARGET].iloc[rows],
                groups=groups.iloc[rows],
                cv=LeaveOneGroupOut(),
                n_jobs=-1,
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_frame("prediction").to_parquet(path)

    return pd.read_parquet(path)["prediction"]


def measure_cost(name: str, pipeline, features: pd.DataFrame, mutants: pd.DataFrame, groups: pd.Series) -> pd.Series:
    """The fit and predict times of a pipeline, summed over all models of one evaluation, cached under `name`."""
    path = EVALUATION_DIR / f"{name}-costs.parquet"

    if not path.exists():
        times = []

        for rows in mutants.groupby("projectId").indices.values():
            result = cross_validate(
                pipeline,
                features.iloc[rows],
                mutants[TARGET].iloc[rows],
                groups=groups.iloc[rows],
                cv=LeaveOneGroupOut(),
                n_jobs=-1,
            )

            measurement = pd.DataFrame({
                "fit_seconds": result["fit_time"],
                "predict_seconds": result["score_time"],
            })

            times.append(measurement)

        path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(times).to_parquet(path)

    costs = pd.read_parquet(path)
    return costs[["fit_seconds", "predict_seconds"]].sum()


def summary(predictions: pd.Series, mutants: pd.DataFrame, class_sizes: pd.Series) -> pd.Series:
    """The median of the project medians, the weighted mean rho, RMSE, MAE, and R-squared of held-out predictions."""
    class_rho = within_class_rho(predictions, mutants)
    errors = predictions - mutants[TARGET]
    deviations = mutants[TARGET] - mutants[TARGET].mean()

    return pd.Series({
        "median_of_medians": project_medians(class_rho)["Median"],
        "weighted_mean": weighted_mean(class_rho, class_sizes),
        "rmse": np.sqrt((errors**2).mean()),
        "mae": errors.abs().mean(),
        "r2": 1 - (errors**2).sum() / (deviations**2).sum(),
    })


def paired_test(candidate: pd.Series, reference: pd.Series, class_sizes: pd.Series) -> pd.Series:
    """Paired Wilcoxon signed-rank test on the per-class rho of two models, over the classes where both are defined."""
    pairs = pd.DataFrame({"candidate": candidate, "reference": reference}).dropna()
    difference = pairs["candidate"] - pairs["reference"]
    weights = class_sizes.loc[pairs.index]

    return pd.Series({
        "classes": len(pairs),
        "median_difference": difference.median(),
        "candidate_wins": (difference > 0).mean(),
        "reference_wins": (difference < 0).mean(),
        "weighted_mean_gain": np.average(difference, weights=weights),
        "p_value": wilcoxon(pairs["candidate"], pairs["reference"]).pvalue,
    })


def holm(p_values: pd.Series) -> pd.Series:
    """Holm-adjusted p-values for a family of tests."""
    ordered = p_values.sort_values()
    factors = np.arange(len(ordered), 0, -1)
    adjusted = (ordered * factors).cummax().clip(upper=1)
    return adjusted.reindex(p_values.index)


def verdict(tests: pd.DataFrame) -> pd.Series:
    """For each test, "better" or "worse" if significant and both wins and weighted mean agree, else "no difference"."""
    significant = tests["p_holm"] < 0.05

    more_wins = tests["candidate_wins"] > tests["reference_wins"]
    fewer_wins = tests["candidate_wins"] < tests["reference_wins"]
    better = significant & more_wins & (tests["weighted_mean_gain"] > 0)
    worse = significant & fewer_wins & (tests["weighted_mean_gain"] < 0)

    return pd.Series(np.select([better, worse], ["better", "worse"], "no difference"), index=tests.index)


def paired_tests(pairs: dict[str, tuple[pd.Series, pd.Series]], class_sizes: pd.Series) -> pd.DataFrame:
    """Paired tests of each candidate against its reference as one family, with Holm-adjusted p-values and verdicts."""
    tests = {name: paired_test(candidate, reference, class_sizes) for name, (candidate, reference) in pairs.items()}
    tests = pd.DataFrame(tests).T

    tests["p_holm"] = holm(tests["p_value"])
    tests["verdict"] = verdict(tests)
    return tests
