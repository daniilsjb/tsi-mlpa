# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Model Comparison

# %% [markdown]
# The extended feature set, **F2**, holds 48 static features: the 24 of Kaufman et al. (2022) with two bugs fixed, and 24 new ones. This notebook compares five learning algorithms on F2 against the baseline, ridge regression on the paper's features (**F0**). It answers four questions:
#
# 1. Which algorithms rank mutants better than the baseline, and which is the least suitable?
# 2. Does the gain come from the new features, from the algorithm, or from both?
# 3. How does the best model compare with the authors' model, project by project?
# 4. Which features does the best model rely on?

# %% [markdown]
# ## Setup

# %%
from itertools import product

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline

from tcap.config import PROCESSED_DATA_DIR, SEED
from tcap.dataset import KAUFMAN_FEATURES, TARGET, load_covered_mutants, load_shipped_predictions
from tcap.evaluation import (
    EVALUATION_DIR,
    TEST_FORMAT,
    evaluate,
    grouped_folds,
    measure_cost,
    paired_tests,
    project_medians,
    summary,
    weighted_mean,
    within_class_rho,
)
from tcap.features import F2_FEATURES, NEW_FEATURE_FAMILIES
from tcap.pipelines import CATEGORICAL_FEATURES, baseline_pipeline, native_preprocessor, one_hot_preprocessor
from tcap.plots import set_style

set_style()

# %% [markdown]
# All models share the folds of the evaluation protocol from `3.0-db-baseline-and-protocol`. F2 comes from `data/processed/features-f2.parquet`, written by `4.0-db-feature-engineering`.

# %%
mutants = load_covered_mutants()
class_sizes = mutants.groupby(["projectId", "className"]).size()
folds = grouped_folds(mutants)

features_f0 = mutants[KAUFMAN_FEATURES]
features_f2 = pd.read_parquet(PROCESSED_DATA_DIR / "features-f2.parquet")
FEATURE_TABLES = {"F0": features_f0, "F2": features_f2}

# %% [markdown]
# The baseline is ridge regression with the authors' preprocessing on F0.

# %%
baseline_predictions = evaluate("ridge-f0-cv", baseline_pipeline(), features_f0, mutants, folds)
baseline_rho = within_class_rho(baseline_predictions, mutants)
baseline_cost = measure_cost("ridge-f0-cv", baseline_pipeline(), features_f0, mutants, folds)

print(f"Baseline weighted mean: {weighted_mean(baseline_rho, class_sizes):.3f}")
print(f"Baseline median of medians: {project_medians(baseline_rho)['Median']:.3f}")

# %% [markdown]
# ## 1. The candidates

# %% [markdown]
# The candidates are five supervised regression algorithms:
#
# | Algorithm        | Family         | Encoding | Why it is a candidate                              |
# | ---------------- | -------------- | -------- | -------------------------------------------------- |
# | Ridge regression | Linear         | One-hot  | The authors' model; cheap, but no interactions     |
# | Random forest    | Bagged trees   | One-hot  | Deep trees capture interactions                    |
# | LightGBM         | Boosted trees  | Native   | Fast, with native categorical splits               |
# | CatBoost         | Boosted trees  | Native   | Built for many categories, but slow                |
# | k-NN             | Instance-based | One-hot  | Expected to be least suitable: weak distances      |
#
# `tcap.pipelines` defines the two encodings, both fit inside each training fold. **One-hot** merges categories with fewer than 10 training mutants into one column and standardizes numeric features, optionally after a log transform of the counts. **Native** passes categories to the model as pandas categoricals, with rare ones merged the same way, and numeric features unchanged.
#
# `candidates` collects every configuration of every grid as an unfitted pipeline.

# %%
ALGORITHMS = {
    "ridge": "Ridge regression",
    "forest": "Random forest",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "knn": "k-NN",
}

candidates = {}

# %% [markdown]
# **Ridge regression** varies the penalty $\alpha$ and the log transform. Like LightGBM, it also runs on F0, to separate the effect of the features from that of the algorithm.

# %%
for feature_set, features in FEATURE_TABLES.items():
    for alpha, log_counts in product([0.1, 1, 10, 100, 1000], [False, True]):
        configuration = f"a{alpha:g}-log{int(log_counts)}"
        model = Ridge(alpha=alpha)
        pipeline = make_pipeline(one_hot_preprocessor(features.columns, log_counts), model)
        candidates[("ridge", feature_set, configuration)] = pipeline

# %% [markdown]
# **Random forest** uses 200 trees and varies the minimum leaf size and the share of features per split.

# %%
for leaf, share in product([1, 5, 20, 50], [0.1, 0.3]):
    configuration = f"leaf{leaf}-f{share:g}"
    model = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=leaf,
        max_features=share,
        random_state=SEED,
        n_jobs=1,
    )
    pipeline = make_pipeline(one_hot_preprocessor(F2_FEATURES), model)
    candidates[("forest", "F2", configuration)] = pipeline

# %% [markdown]
# **LightGBM** uses a learning rate of 0.05 and varies the number of trees, the leaves per tree, and the minimum mutants per leaf.

# %%
for feature_set, features in FEATURE_TABLES.items():
    for trees, leaves, child in product([200, 500, 1000], [15, 63, 255], [20, 100]):
        configuration = f"t{trees}-l{leaves}-c{child}"
        model = LGBMRegressor(
            n_estimators=trees,
            num_leaves=leaves,
            min_child_samples=child,
            learning_rate=0.05,
            random_state=SEED,
            n_jobs=1,
            verbose=-1,
        )
        pipeline = make_pipeline(native_preprocessor(features.columns), model)
        candidates[("lightgbm", feature_set, configuration)] = pipeline

# %% [markdown]
# **CatBoost** uses a learning rate of 0.05 and varies the tree depth and the number of iterations. Its categorical columns are passed as a tuple, as scikit-learn cannot clone it with a list.

# %%
F2_CATEGORICAL = tuple(column for column in F2_FEATURES if column in CATEGORICAL_FEATURES)

for depth, iterations in product([4, 6, 8, 10], [500, 1000]):
    configuration = f"d{depth}-i{iterations}"
    model = CatBoostRegressor(
        depth=depth,
        iterations=iterations,
        learning_rate=0.05,
        cat_features=F2_CATEGORICAL,
        random_seed=SEED,
        thread_count=1,
        verbose=0,
        allow_writing_files=False,
    )
    pipeline = make_pipeline(native_preprocessor(F2_FEATURES), model)
    candidates[("catboost", "F2", configuration)] = pipeline

# %% [markdown]
# **k-NN** varies the number of neighbors and whether they are weighted by distance.

# %%
for k, weights in product([10, 50, 200], ["uniform", "distance"]):
    configuration = f"k{k}-{weights}"
    model = KNeighborsRegressor(n_neighbors=k, weights=weights, n_jobs=1)
    pipeline = make_pipeline(one_hot_preprocessor(F2_FEATURES), model)
    candidates[("knn", "F2", configuration)] = pipeline

# %% [markdown]
# ## 2. Tuning

# %% [markdown]
# Every configuration is evaluated, with a cache file named after the algorithm, configuration, and feature set.

# %%
cache_names = {}
tuning_predictions = {}
tuning_rho = {}
for key, pipeline in candidates.items():
    algorithm, feature_set, configuration = key
    cache_names[key] = f"{algorithm}-{configuration}-{feature_set.lower()}-cv"
    tuning_predictions[key] = evaluate(cache_names[key], pipeline, FEATURE_TABLES[feature_set], mutants, folds)
    tuning_rho[key] = within_class_rho(tuning_predictions[key], mutants)

tuning_rho = pd.DataFrame(tuning_rho).rename_axis(columns=["algorithm", "features", "configuration"])

# %% [markdown]
# Within each algorithm and feature set, we choose the configuration with the best weighted mean.

# %%
tuning = pd.DataFrame({
    "weighted_mean": tuning_rho.apply(weighted_mean, class_sizes=class_sizes),
    "median_of_medians": tuning_rho.groupby("projectId").median().median(),
}).sort_index()
chosen = tuning.groupby(["algorithm", "features"])["weighted_mean"].idxmax()

# %% [markdown]
# The table shows the chosen configuration of each grid and how much the configurations differ.

# %%
grid_summary = tuning.groupby(["algorithm", "features"]).agg(
    configurations=("weighted_mean", "size"),
    weighted_mean_best=("weighted_mean", "max"),
    weighted_mean_worst=("weighted_mean", "min"),
    median_of_medians_best=("median_of_medians", "max"),
    median_of_medians_worst=("median_of_medians", "min"),
)
grid_summary.insert(1, "chosen", [configuration for _, _, configuration in chosen])
grid_summary.insert(4, "median_of_medians_chosen", tuning.loc[chosen.to_list(), "median_of_medians"].to_numpy())
grid_summary.loc[list(ALGORITHMS)].rename(index=ALGORITHMS, level="algorithm")

# %% [markdown]
# Within a grid, the weighted mean varies by 0.012 to 0.052, and the median of medians by 0.040 to 0.074. The metrics often disagree: the chosen LightGBM on F2 has a median of medians of 0.260, while the grid's best reaches 0.274. Several chosen values lie at the edge of their grids, so wider grids might gain a little.

# %% [markdown]
# ## 3. Which algorithms beat the baseline?

# %% [markdown]
# From here on, only the chosen configurations are used.

# %%
chosen_rho = tuning_rho[chosen.to_list()]
chosen_rho.columns = chosen.index

# %% [markdown]
# Each algorithm on F2 is tested against the baseline, with the Holm correction over the 5 tests.

# %%
f2_pairs = {}
for algorithm, label in ALGORITHMS.items():
    f2_pairs[label] = (chosen_rho[(algorithm, "F2")], baseline_rho)

f2_tests = paired_tests(f2_pairs, class_sizes)
f2_tests.style.format(TEST_FORMAT)

# %% [markdown]
# **Four of the five algorithms beat the baseline.** LightGBM wins 72% of the classes and loses 25% (weighted mean +0.072, $p < 10^{-50}$). k-NN wins more classes than it loses (58% against 40%), but its weighted mean is 0.014 lower, so it is not better.
#
# The table adds the errors and costs. `won` is the share of classes won against the baseline, and the costs are summed over the 89 models of one cross-validation run (10 folds in 8 projects, 9 in Csv).

# %%
comparison = {}
for algorithm, label in ALGORITHMS.items():
    key = chosen[(algorithm, "F2")]
    scores = summary(tuning_predictions[key], mutants, class_sizes)
    cost = measure_cost(cache_names[key], candidates[key], features_f2, mutants, folds)
    comparison[label] = pd.concat([scores, cost])

comparison["Baseline (F0)"] = pd.concat([summary(baseline_predictions, mutants, class_sizes), baseline_cost])

comparison = pd.DataFrame(comparison).T
comparison["won"] = f2_tests["candidate_wins"]
comparison["fit_minutes"] = comparison["fit_seconds"] / 60

comparison_format = {
    "median_of_medians": "{:.3f}",
    "weighted_mean": "{:.3f}",
    "won": "{:.0%}",
    "rmse": "{:.3f}",
    "mae": "{:.3f}",
    "r2": "{:.3f}",
    "fit_minutes": "{:.1f}",
    "predict_seconds": "{:.0f}",
}
comparison[list(comparison_format)].style.format(comparison_format, na_rep="")

# %% [markdown]
# **LightGBM is the most accurate, and far cheaper than the other tree ensembles.** It reaches a weighted mean of 0.334 against the baseline's 0.262, and trains in 4.7 minutes, against 408 for CatBoost, the runner-up at 0.324. k-NN takes 1,184 seconds to predict, 56 times longer than LightGBM. The errors are large for every model (MAE 0.330 to 0.363, $R^2$ at most 0.093), so the models rank mutants better than they estimate TCAP.
#
# **The error metrics rank the models differently.** LightGBM has the lowest MAE, but the random forest and CatBoost have a lower RMSE and a higher $R^2$. These metrics pool all mutants, so they also reward knowing which classes have a higher TCAP. The cell below predicts each mutant by the true mean TCAP of its class, which orders no mutants within a class.

# %%
class_means = mutants.groupby(["projectId", "className"])[TARGET].transform("mean")
errors = class_means - mutants[TARGET]
deviations = mutants[TARGET] - mutants[TARGET].mean()

rmse = np.sqrt((errors**2).mean())
mae = errors.abs().mean()
r2 = 1 - (errors**2).sum() / (deviations**2).sum()

print(f"Class means: RMSE {rmse:.3f}, MAE {mae:.3f}, R-squared {r2:.3f}")

# %% [markdown]
# Class means alone reach an $R^2$ of 0.238 and beat every model on all three error metrics, yet they cannot rank a single class. The error metrics are therefore reported but do not decide between models.
#
# The figure shows the per-class $\rho$ of each model, without outliers, with the weighted mean as a diamond.

# %%
boxplot_rho = pd.DataFrame({"Baseline": baseline_rho})
for algorithm, label in ALGORITHMS.items():
    boxplot_rho[label] = chosen_rho[(algorithm, "F2")]

boxplot_weighted = boxplot_rho.apply(weighted_mean, class_sizes=class_sizes)
positions = range(len(boxplot_weighted))

fig, ax = plt.subplots(figsize=(3.5, 2.4))
sns.boxplot(data=boxplot_rho, orient="h", showfliers=False, width=0.55, color=plt.cm.Blues(0.25), linewidth=0.8, ax=ax)
ax.scatter(boxplot_weighted, positions, marker="D", s=16, color=plt.cm.Blues(0.95), zorder=3, label="Weighted mean")
ax.axvline(0, color="0.6", linewidth=0.8, linestyle=":")
ax.set_xlabel(r"Within-class Spearman's $\rho$")
ax.legend(frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1)
plt.show()

# %% [markdown]
# $\rho$ varies widely between classes, and the tree ensembles shift the whole box to the right. The diamonds lie left of the medians, so the models rank large classes worse than small ones; k-NN's median class beats the baseline's, but its weighted mean is the lowest.
#
# **k-NN is rejected** as the least suitable algorithm: it does not beat the baseline and is by far the slowest to predict.

# %% [markdown]
# ## 4. Features or algorithm?

# %% [markdown]
# Does the gain come from the new features, the algorithm, or both? The table crosses ridge regression and LightGBM with F0 and F2.

# %%
two_by_two = chosen_rho[[("ridge", "F0"), ("ridge", "F2"), ("lightgbm", "F0"), ("lightgbm", "F2")]]
two_by_two.apply(weighted_mean, class_sizes=class_sizes).unstack("features").rename(index=ALGORITHMS)

# %% [markdown]
# Each step is tested against tuned ridge regression on F0 with the Holm correction over the four tests. Tuned ridge regression is itself tested against the baseline: it differs by its tuned penalty and by the one-hot preprocessing of this notebook, with rare categories merged.

# %%
step_pairs = {
    "Tuning and preprocessing: ridge F0 vs baseline": (chosen_rho[("ridge", "F0")], baseline_rho),
    "New features: ridge, F2 vs F0": (chosen_rho[("ridge", "F2")], chosen_rho[("ridge", "F0")]),
    "New algorithm: LightGBM vs ridge, F0": (chosen_rho[("lightgbm", "F0")], chosen_rho[("ridge", "F0")]),
    "Both: LightGBM F2 vs ridge F0": (chosen_rho[("lightgbm", "F2")], chosen_rho[("ridge", "F0")]),
}

step_tests = paired_tests(step_pairs, class_sizes)
step_tests.style.format(TEST_FORMAT)

# %% [markdown]
# **Features and algorithm each help, and together far more.** The new features add 0.027 to ridge regression, and LightGBM adds 0.010 on F0, but together they gain 0.065, almost twice the sum: trees can combine the new features, a linear model cannot. **Tuning and the new preprocessing add nothing** ($p = 0.42$).

# %% [markdown]
# ## 5. The final model

# %% [markdown]
# LightGBM and CatBoost have the two best weighted means on F2, so they are tested against each other.

# %%
runner_up_pair = (chosen_rho[("lightgbm", "F2")], chosen_rho[("catboost", "F2")])
runner_up_test = paired_tests({"LightGBM vs CatBoost": runner_up_pair}, class_sizes)
runner_up_test.style.format(TEST_FORMAT)

# %% [markdown]
# **LightGBM is better than the runner-up**, if narrowly: it wins 49% of the classes against 39% (weighted mean +0.009, $p = 0.0001$). The final model is therefore LightGBM on F2.

# %%
FINAL = chosen[("lightgbm", "F2")]
final_predictions = tuning_predictions[FINAL]
final_rho = chosen_rho[("lightgbm", "F2")]

print(f"Final model: LightGBM on F2, configuration {FINAL[2]}")

# %% [markdown]
# The final model uses 200 trees of at most 255 leaves and at least 100 mutants per leaf.

# %% [markdown]
# The final configuration is the best of 18, chosen on the same folds that score it, so its score is slightly optimistic. If even the *worst* of the 18 beats the baseline, the gain cannot come from a lucky choice.

# %%
worst_configuration = tuning.loc[("lightgbm", "F2"), "weighted_mean"].idxmin()
worst_rho = tuning_rho[("lightgbm", "F2", worst_configuration)]

worst_label = f"Worst configuration ({worst_configuration}) vs baseline"
worst_test = paired_tests({worst_label: (worst_rho, baseline_rho)}, class_sizes)
worst_test.style.format(TEST_FORMAT)

# %% [markdown]
# **The gain does not depend on the configuration.** Even the worst one beats the baseline, winning 67% of the classes against 28% (weighted mean +0.056, $p < 10^{-42}$).

# %% [markdown]
# ## 6. The final model against the paper

# %% [markdown]
# The table compares the final model with the authors' shipped predictions (*Paper*) and the baseline, project by project.

# %%
shipped_predictions = load_shipped_predictions(mutants, "all_features")
paper_rho = within_class_rho(shipped_predictions, mutants)

versus_paper = pd.DataFrame({
    "Paper": project_medians(paper_rho),
    "Baseline": project_medians(baseline_rho),
    "Final model": project_medians(final_rho),
})
versus_paper["gain_over_paper"] = versus_paper["Final model"] - versus_paper["Paper"]
versus_paper["gain_over_baseline"] = versus_paper["Final model"] - versus_paper["Baseline"]
versus_paper.style.format("{:.3f}")

# %% [markdown]
# **The median of medians rises from 0.226 to 0.260.** The largest gains are in Chart (+0.177) and Collections (+0.188), while Cli, Codec, and Csv stay within 0.01 of the paper. The paired test compares the two class by class.

# %%
paper_test = paired_tests({"Final model vs paper": (final_rho, paper_rho)}, class_sizes)
paper_test.style.format(TEST_FORMAT)

# %% [markdown]
# The final model wins 71% of the classes against the paper's model ($p < 10^{-49}$).
#
# The median of medians rests on 9 project medians, and five projects have 50 classes or fewer. To measure its uncertainty, it is *bootstrapped*: the classes of each project are drawn with replacement, 1,000 times, with the same draws for all three models.

# %%
N_BOOTSTRAP = 1000

compared_rho = pd.DataFrame({"Paper": paper_rho, "Baseline": baseline_rho, "Final model": final_rho})
rng = np.random.default_rng(SEED)

bootstrap_medians = []
for _, project_rho in compared_rho.groupby("projectId"):
    n_classes = len(project_rho)
    draws = rng.integers(0, n_classes, size=(N_BOOTSTRAP, n_classes))

    # The drawn classes have the shape draw x class x model.
    drawn_rho = project_rho.to_numpy()[draws]
    bootstrap_medians.append(np.nanmedian(drawn_rho, axis=1))

bootstrap = pd.DataFrame(np.median(bootstrap_medians, axis=0), columns=compared_rho.columns)

# %% [markdown]
# The table shows the 95% interval of both gains, and the share of draws with a gain.

# %%
gains = pd.DataFrame({
    "Gain over paper": bootstrap["Final model"] - bootstrap["Paper"],
    "Gain over baseline": bootstrap["Final model"] - bootstrap["Baseline"],
})
observed = pd.Series({
    "Gain over paper": versus_paper.loc["Median", "gain_over_paper"],
    "Gain over baseline": versus_paper.loc["Median", "gain_over_baseline"],
})

pd.DataFrame({
    "observed": observed,
    "ci_low": gains.quantile(0.025),
    "ci_high": gains.quantile(0.975),
    "share_above_0": (gains > 0).mean(),
})

# %% [markdown]
# **The gain over the paper is not certain at the 95% level** (-0.001 to 0.084, with a gain in 97% of the draws), as the median of 9 projects moves with whichever project lies in the middle. The class-level test above is much stronger evidence.
#
# The table repeats the test against the baseline within each project, with the Holm correction over the 9 projects.

# %%
project_pairs = {}
for project in class_sizes.index.unique("projectId"):
    project_pairs[project] = (final_rho.loc[[project]], baseline_rho.loc[[project]])

project_tests = paired_tests(project_pairs, class_sizes)
project_tests.style.format(TEST_FORMAT)

# %% [markdown]
# **The gain is clear in five projects**: Chart, Collections, Gson, JxPath, and Lang (only just, $p = 0.049$). In Cli, Csv, and JacksonXml, with 8 to 27 classes each, the tests have little power and cannot tell the models apart. Codec has 47 classes, more than Gson, but shows no gain: the final model wins 43% of them and loses 49%. In Cli and Codec, the weighted mean is even lower than the baseline's (-0.051 and -0.057).

# %% [markdown]
# ## 7. What the model learned

# %% [markdown]
# *Permutation importance* shuffles a feature and measures how much the score drops. Many features are coarser views of others, so whole *families* of related features are shuffled together: six families of paper features, and the four new ones. **Check:** every feature of F2 belongs to exactly one family.

# %%
KAUFMAN_FEATURE_FAMILIES = {
    "Operator": ["mutationOperatorGroup", "mutationOperator"],
    "Node": [
        "nodeTypeBasic",
        "nodeTypeDetailed",
        "nodeContextBasic",
        "hasLiteralChild",
        "hasVariableChild",
        "hasOperatorChild",
    ],
    "Syntax tree path": ["astContextBasic", "astContextDetailed", "astStmtContextBasic", "astStmtContextDetailed"],
    "Parent": ["parentContextBasic", "parentContextDetailed", "parentStmtContextBasic", "parentStmtContextDetailed"],
    "Nesting": [
        "nestingTotal",
        "nestingLoop",
        "nestingIf",
        "maxNestingInSameMethod",
        "nestingRatioTotal",
        "nestingRatioLoop",
        "nestingRatioIf",
    ],
    "Position": ["lineRatio"],
}
IMPORTANCE_FAMILIES = KAUFMAN_FEATURE_FAMILIES | NEW_FEATURE_FAMILIES

family_columns = []
for columns in IMPORTANCE_FAMILIES.values():
    family_columns += columns
assert sorted(family_columns) == sorted(F2_FEATURES)

# %% [markdown]
# Shuffling needs the fitted models, so the 89 fold models of the final configuration are refit with `cross_validate`.

# %%
fold_models = []
for rows in mutants.groupby("projectId").indices.values():
    result = cross_validate(
        candidates[FINAL],
        features_f2.iloc[rows],
        mutants[TARGET].iloc[rows],
        groups=folds.iloc[rows],
        cv=LeaveOneGroupOut(),
        return_estimator=True,
        return_indices=True,
        n_jobs=-1,
    )
    for model, test in zip(result["estimator"], result["indices"]["test"], strict=True):
        fold_models.append((model, rows[test]))

# %% [markdown]
# **Check:** the refitted models give the cached held-out predictions of the final model.

# %%
held_out = pd.Series(np.nan, index=mutants.index)
for model, test in fold_models:
    held_out.iloc[test] = model.predict(features_f2.iloc[test])

print(f"Largest difference from the cached predictions: {(held_out - final_predictions).abs().max():.2g}")

# %% [markdown]
# The refitted models reproduce the predictions exactly. Each then predicts its held-out mutants with one family shuffled within each class, matching the metric, which only compares mutants within a class.


# %%
def shuffle_within_classes(
    features: pd.DataFrame, classes: np.ndarray, columns: list[str], rng: np.random.Generator
) -> pd.DataFrame:
    """Shuffle the given columns together, among the rows of each class."""
    order = np.arange(len(features))
    for class_name in np.unique(classes):
        rows = np.flatnonzero(classes == class_name)
        order[rows] = rng.permutation(rows)

    # Assign by position: the shuffled values must not realign to their original rows.
    shuffled = features.copy()
    shuffled[columns] = features[columns].iloc[order].set_axis(features.index)
    return shuffled


# %% [markdown]
# Each family is shuffled 5 times, and the 4,450 shuffled predictions are cached.

# %%
N_REPEATS = 5
IMPORTANCE_PATH = EVALUATION_DIR / "importance-final-model.parquet"

if not IMPORTANCE_PATH.exists():
    shuffled_predictions = {}
    for family in IMPORTANCE_FAMILIES:
        for repeat in range(N_REPEATS):
            shuffled_predictions[f"{family}|{repeat}"] = pd.Series(np.nan, index=mutants.index)

    for model_number, (model, test) in enumerate(fold_models):
        test_features = features_f2.iloc[test]
        test_classes = mutants["className"].to_numpy()[test]

        for family_number, (family, columns) in enumerate(IMPORTANCE_FAMILIES.items()):
            for repeat in range(N_REPEATS):
                rng = np.random.default_rng([SEED, model_number, family_number, repeat])
                shuffled = shuffle_within_classes(test_features, test_classes, columns, rng)
                shuffled_predictions[f"{family}|{repeat}"].iloc[test] = model.predict(shuffled)

    pd.DataFrame(shuffled_predictions).to_parquet(IMPORTANCE_PATH)

shuffled_predictions = pd.read_parquet(IMPORTANCE_PATH)

# %% [markdown]
# For every family and repeat, the cell computes the drop in each project score and in both metrics.

# %%
final_scores = project_medians(final_rho)
final_weighted_mean = weighted_mean(final_rho, class_sizes)

drops = {}
for column, predictions in shuffled_predictions.items():
    family, repeat = column.split("|")
    shuffled_rho = within_class_rho(predictions, mutants)

    drop = final_scores - project_medians(shuffled_rho)
    drop["weighted_mean"] = final_weighted_mean - weighted_mean(shuffled_rho, class_sizes)
    drops[(family, int(repeat))] = drop

drops = pd.DataFrame(drops).T.rename_axis(["family", "repeat"]).rename(columns={"Median": "median_of_medians"})

# %% [markdown]
# The table shows the mean, smallest, and largest drop over the 5 repeats.

# %%
family_drops = drops.groupby("family")[["median_of_medians", "weighted_mean"]]
importance_summary = family_drops.agg(["mean", "min", "max"])
importance_summary = importance_summary.sort_values(("weighted_mean", "mean"), ascending=False)
importance_summary

# %% [markdown]
# The figure shows the drop in the weighted mean, with error bars from the smallest to the largest drop.

# %%
family_order = importance_summary.index
family_bars = drops.reset_index()
family_bars["kind"] = np.where(family_bars["family"].isin(list(NEW_FEATURE_FAMILIES)), "New in F2", "Paper features")

fig, ax = plt.subplots(figsize=(3.5, 2.5))
sns.barplot(
    data=family_bars,
    x="weighted_mean",
    y="family",
    hue="kind",
    order=family_order,
    palette={"New in F2": plt.cm.Blues(0.85), "Paper features": "0.6"},
    errorbar=("pi", 100),
    capsize=0.3,
    err_kws={"linewidth": 0.8},
    dodge=False,
    ax=ax,
)
ax.axvline(0, color="0.3", linewidth=0.8)
ax.set_xlabel(r"Drop in the weighted mean $\rho$ when shuffled")
ax.set_ylabel("")
ax.legend(frameon=False, fontsize=7, loc="lower right")
plt.show()

# %% [markdown]
# **The mutation operator carries most of the model** (a drop of 0.188 in the weighted mean). **The enclosing method comes second, and it is new** (0.096), followed by the syntax tree path (0.031). The other families add about 0.01 or less, including the nesting and position columns changed by the bug fixes. Overlapping families share their credit, so the small differences should not be over-read.
#
# The table shows the mean drop of each project's median $\rho$.

# %%
project_importance = drops.groupby("family")[list(class_sizes.index.unique("projectId"))].mean().loc[family_order]
project_importance.style.format("{:.3f}").background_gradient(cmap="RdBu", vmin=-0.15, vmax=0.15, axis=None)

# %% [markdown]
# **The operator matters in every project, the enclosing method does not.** The method family matters most in Chart, Collections, and Gson, and not at all in Cli, Codec, and Csv, the three projects where the final model stays within 0.01 of the paper. In small projects, such as Cli and Csv, method names may recur too rarely in other classes to help. Codec is not small, so this does not explain its result.

# %% [markdown]
# ## Summary

# %% [markdown]
# - Four algorithms beat the baseline; LightGBM on F2 is best, with a weighted mean of 0.334 against 0.262.
# - k-NN does not beat the baseline (weighted mean 0.014 lower) and is the slowest to predict, so it is rejected.
# - Every model has an $R^2$ of at most 0.093, while class means alone reach 0.238 without ranking any class.
# - The new features and LightGBM together add 0.065, almost twice their separate gains (0.027 and 0.010).
# - LightGBM beats the runner-up, CatBoost ($p = 0.0001$), and trains in 4.7 minutes against 408.
# - Even the worst LightGBM configuration beats the baseline, winning 67% of the classes against 28%.
# - The final model wins 71% of the classes against the paper's model, and beats the baseline in 5 of 9 projects.
# - The 95% bootstrap interval of its gain in the median of medians over the paper's model is -0.001 to 0.084.
# - Shuffling the mutation operator drops the weighted mean by 0.188, and the new enclosing method family by 0.096.
