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
# # The Baseline and the Evaluation Protocol

# %% [markdown]
# Kaufman et al. (2022) predicted TCAP from 24 static features with ridge regression, and their artifact includes the held-out predictions of their models. This notebook rebuilds their model as the baseline and sets the protocol for evaluating every later model. It answers two questions:
#
# 1. Does a rebuild of the model of Kaufman et al. (2022) reproduce the predictions in their artifact?
# 2. How should every later model be trained, scored, and compared?

# %% [markdown]
# ## Setup

# %%
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.preprocessing import OneHotEncoder

from tcap.config import MODELS_DIR
from tcap.dataset import KAUFMAN_FEATURES, TARGET, load_covered_mutants, load_shipped_predictions
from tcap.evaluation import (
    TEST_FORMAT,
    evaluate,
    grouped_folds,
    measure_cost,
    paired_test,
    project_medians,
    summary,
    within_class_rho,
)
from tcap.pipelines import baseline_pipeline
from tcap.plots import set_style

set_style()

# %% [markdown]
# Only covered mutants are used, with the class sizes as weights for the weighted mean.

# %%
mutants = load_covered_mutants()
class_sizes = mutants.groupby(["projectId", "className"]).size()

# %% [markdown]
# ## 1. Baseline validation

# %% [markdown]
# The authors' final model is ridge regression (`alpha = 1.0`, solver `sparse_cg`) in the Project-Only setting: each class is held out once, and a model trains on the other classes of its project (*leave-one-class-out*). It uses one of two feature sets:
#
# - **All**, the 24 paper features: missing types become `"Unknown"`, `lineRatio` is mean-imputed, `lineRatio` and the nesting counts are standardized, the ratios and binary features are left unchanged, and the categorical features are one-hot encoded.
# - **Few**: only `mutationOperator` and `parentStmtContextDetailed`, one-hot encoded.
#
# The authors fit the preprocessing on all mutants, held-out class included. We keep this leak here, to match their predictions.
#
# **Check:** the shipped All predictions reach the median of medians that the paper reports, 0.226.

# %%
shipped_all = load_shipped_predictions(mutants, "all_features")

shipped_all_score = project_medians(within_class_rho(shipped_all, mutants))["Median"]

assert round(shipped_all_score, 3) == 0.226
print(f"Shipped All model, median of medians: {shipped_all_score:.3f}")

# %% [markdown]
# Ridge regression is deterministic, so a correct rebuild should give the same predictions. The Few model is rebuilt, as it needs only one-hot encoding, so any difference in data, labels, or splits would show in it. It is trained with leave-one-class-out and compared mutant by mutant. The predictions are cached in `models/reproduction/`.

# %%
REPRODUCTION_PATH = MODELS_DIR / "reproduction" / "ridge-few-loco.parquet"
REPRODUCTION_PATH.parent.mkdir(parents=True, exist_ok=True)

few_encoder = OneHotEncoder(handle_unknown="ignore")
few_design = few_encoder.fit_transform(mutants[["mutationOperator", "parentStmtContextDetailed"]]).astype(np.float32)

if not REPRODUCTION_PATH.exists():
    reproduced = pd.Series(np.nan, index=mutants.index)
    for rows in mutants.groupby("projectId").indices.values():
        reproduced.iloc[rows] = cross_val_predict(
            Ridge(alpha=1.0, solver="sparse_cg"),
            few_design[rows],
            mutants[TARGET].iloc[rows],
            groups=mutants["className"].iloc[rows],
            cv=LeaveOneGroupOut(),
            n_jobs=-1,
        )

    reproduced.to_frame("prediction").to_parquet(REPRODUCTION_PATH)

reproduced = pd.read_parquet(REPRODUCTION_PATH)["prediction"]

# %% [markdown]
# The table compares the median of medians of the rebuilt and the shipped Few predictions.

# %%
shipped_few = load_shipped_predictions(mutants, "few_features")

pd.DataFrame({
    "ours": project_medians(within_class_rho(reproduced, mutants)),
    "shipped": project_medians(within_class_rho(shipped_few, mutants)),
}).T

# %% [markdown]
# The project scores agree to within 0.001. **Check:** the predictions also agree mutant by mutant.

# %%
print(f"Mutants whose predictions differ by more than 0.01: {((reproduced - shipped_few).abs() > 0.01).sum()}")

# %% [markdown]
# **The rebuild reproduces the shipped predictions:** only 7 of 182,498 mutants differ by more than 0.01, so the data, labels, splits, and settings are the authors'.

# %% [markdown]
# ## 2. Evaluation protocol

# %% [markdown]
# All later models are trained and scored the same way, so that they can be compared class by class.

# %% [markdown]
# ### 2.1 Grouped cross-validation

# %% [markdown]
# Leave-one-class-out trains 1,084 models per configuration, too many for a model comparison. We use *grouped 10-fold cross-validation* within each project instead: the classes are split into 10 folds, so a class is never split and a model never sees the class it ranks. `grouped_folds` uses scikit-learn's `GroupKFold`, which balances the folds by mutants and is deterministic, so all models share the same folds.

# %%
folds = grouped_folds(mutants)
folds.groupby(mutants["projectId"]).nunique().rename("folds").to_frame().T

# %% [markdown]
# Csv has only 9 classes, so it gets 9 folds.

# %% [markdown]
# ### 2.2 Is 10-fold cross-validation a fair substitute?

# %% [markdown]
# Training on about 90% of a project's classes instead of all but one could lower the scores. The check trains the authors' All pipeline, rebuilt by `baseline_pipeline`, under both schemes. The pipeline below shows its preprocessing column by column, followed by the ridge regression.

# %%
baseline_pipeline()

# %% [markdown]
# `evaluate` returns the held-out predictions of a pipeline, holding out each group of a project in turn, and caches them in `models/evaluation/`. The whole pipeline is fit on the training rows only, which removes the authors' leak.

# %%
features_f0 = mutants[KAUFMAN_FEATURES]

baseline_predictions = evaluate("ridge-f0-cv", baseline_pipeline(), features_f0, mutants, folds)
loco_predictions = evaluate("ridge-f0-loco", baseline_pipeline(), features_f0, mutants, mutants["className"])

baseline_rho = within_class_rho(baseline_predictions, mutants)
loco_rho = within_class_rho(loco_predictions, mutants)

# %% [markdown]
# The table compares both schemes by `summary`, which adds the root mean squared error (RMSE), the mean absolute error (MAE), and $R^2$ to the two metrics, and by `measure_cost`, which times training and prediction on a single thread.

# %%
cv_cost = measure_cost("ridge-f0-cv", baseline_pipeline(), features_f0, mutants, folds)
loco_cost = measure_cost("ridge-f0-loco", baseline_pipeline(), features_f0, mutants, mutants["className"])

pd.DataFrame({
    "10-fold": pd.concat([summary(baseline_predictions, mutants, class_sizes), cv_cost]),
    "leave_one_class_out": pd.concat([summary(loco_predictions, mutants, class_sizes), loco_cost]),
}).T

# %% [markdown]
# **Both schemes give a median of medians of 0.219**, and the weighted mean (0.262 against 0.264) and errors agree. Grouped 10-fold needs 92 seconds instead of 2,802. The small gap to the paper's 0.226 was not traced to a cause: the rebuild also removes the authors' leak, and the artifact does not record their exact run.
#
# From here on, the **baseline** is ridge regression on F0 under grouped 10-fold (0.219).

# %% [markdown]
# ### 2.3 The significance test

# %% [markdown]
# Two models are compared class by class with the Wilcoxon signed-rank test on their per-class $\rho$, which does not assume normality. `paired_test` also reports the median difference, the share of classes each model wins, and the gain in the weighted mean. When several models are tested as one family, the Holm correction keeps the chance of any false claim at 5%.

# %%
protocol_test = paired_test(baseline_rho, loco_rho, class_sizes).rename("10-fold vs leave one class out")
protocol_test.to_frame().T.style.format(TEST_FORMAT)

# %% [markdown]
# The two schemes cannot be told apart ($p = 0.99$), and the median difference is zero. The test uses 986 of the 989 usable classes, as in 3 classes the model predicts the same value for every mutant.

# %% [markdown]
# ### 2.4 Tuning and the decision rule

# %% [markdown]
# Each algorithm is tuned on a small grid, and the configuration with the best weighted mean is used for all projects. The same folds choose the configuration and report its score, so that score may be slightly optimistic.
#
# A model is **better** than another only if the paired test is significant (after the Holm correction), it wins more classes than it loses, *and* its weighted mean is higher. Otherwise we claim no difference, and cost and simplicity decide. `paired_tests` runs a family of paired tests, applies the Holm correction within it, and gives the verdict of this rule for each test; `4.0-db-feature-engineering` and `5.0-db-model-comparison` apply it. The median of medians is reported for comparison with the paper only.

# %% [markdown]
# ## Summary

# %% [markdown]
# - The rebuilt Few model reproduces the shipped predictions: only 7 of 182,498 differ by more than 0.01.
# - Grouped 10-fold matches leave-one-class-out (0.219 under both, $p = 0.99$) in 92 seconds instead of 2,802.
# - The baseline, ridge regression on F0, reaches a median of medians of 0.219 and a weighted mean of 0.262.
# - Unlike the authors' model, the baseline fits its preprocessing on the training folds only.
# - A better model needs a significant Wilcoxon test (Holm), more class wins than losses, and a higher weighted mean.
