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
# # Feature Engineering

# %% [markdown]
# The baseline uses the 24 static features of Kaufman et al. (2022), called **F0**. This notebook looks for features that describe a mutant better. It answers three questions:
#
# 1. Can a single feature rank the mutants of a class, or does a model need several features together?
# 2. Which new static features could describe a mutant better than F0?
# 3. Do the fixes of the two bugs found in `2.0-db-data-quality`, or the name of a mutant's method, improve the baseline?

# %% [markdown]
# ## Setup

# %%
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from tcap.config import PROCESSED_DATA_DIR
from tcap.dataset import (
    DYNAMIC,
    KAUFMAN_FEATURES,
    STATIC_BINARY,
    STATIC_CATEGORICAL,
    STATIC_NUMERIC,
    TARGET,
    load_method_targets,
    load_mutants,
    load_mutation_log,
    load_shipped_predictions,
)
from tcap.evaluation import (
    TEST_FORMAT,
    evaluate,
    grouped_folds,
    paired_tests,
    project_medians,
    weighted_mean,
    within_class_rho,
)
from tcap.features import (
    METHOD_FEATURES,
    NESTING_FEATURES,
    NEW_FEATURE_FAMILIES,
    NEW_FEATURES,
    method_features,
    nesting_depths,
    tied_mutants,
)
from tcap.pipelines import MIN_CATEGORY_SIZE, NODE_TYPES, baseline_pipeline, paper_preprocessor
from tcap.plots import set_style

set_style()

# %% [markdown]
# Static features must not depend on which tests exist, so they are computed over all generated mutants (`mutants_all`) and then kept for the covered `mutants`.

# %%
mutants_all = load_mutants()
covered = mutants_all["isCovered"] == 1

mutants = mutants_all[covered].reset_index(drop=True)
class_sizes = mutants.groupby(["projectId", "className"]).size()

# %% [markdown]
# ## 1. Bivariate vs multivariate analysis

# %% [markdown]
# Can a single feature rank the mutants of a class, or does a model need several features together? The analysis uses F0 as shipped, with missing types as `"Unknown"` and `lineRatio` mean-imputed.

# %%
features_f0_imputed = mutants[KAUFMAN_FEATURES].copy()
features_f0_imputed[NODE_TYPES] = features_f0_imputed[NODE_TYPES].fillna("Unknown")
features_f0_imputed["lineRatio"] = features_f0_imputed["lineRatio"].fillna(features_f0_imputed["lineRatio"].mean())

# %% [markdown]
# ### 1.1 Numeric and binary features

# %% [markdown]
# A numeric or binary feature can be scored by its within-class $\rho$ with TCAP, as if it were a prediction. The table also shows the share of classes in which the feature varies.

# %%
raw_rho = {}
varies = {}

for feature in STATIC_BINARY + STATIC_NUMERIC:
    class_rho = within_class_rho(features_f0_imputed[feature], mutants)
    raw_rho[feature] = project_medians(class_rho)
    varies[feature] = class_rho.notna().mean()

raw_rho = pd.DataFrame(raw_rho).T.rename_axis(columns=None)
raw_rho.insert(0, "Varying classes", pd.Series(varies))
raw_rho.sort_values("Median").style.format("{:.3f}").format("{:.0%}", subset="Varying classes")

# %% [markdown]
# Every numeric and binary feature is a weak ranker, with a median $\rho$ between -0.06 and 0.07. Even the direction varies: `nestingTotal` scores 0.055 in Chart but -0.093 in Codec. Many features are often constant within a class: `nestingLoop` varies in only 41% of the classes.

# %% [markdown]
# ### 1.2 Single-feature predictors

# %% [markdown]
# Categorical features have no order, so to compare all 24 features on one scale, each mutant is predicted by the mean TCAP of its feature value in the other classes of its project. A class never contributes to its own prediction, and numeric values are treated as categories.


# %%
def single_feature_predictor(values: pd.Series, mutants: pd.DataFrame) -> pd.Series:
    """Mean TCAP of each mutant's feature value in the other classes of its project."""
    labels = mutants[TARGET]
    project = mutants["projectId"]
    class_name = mutants["className"]

    # The mean label of the same value in the other classes of the project.
    value_in_project = labels.groupby([project, values])
    value_in_class = labels.groupby([project, class_name, values])
    value_count = value_in_project.transform("size") - value_in_class.transform("size")
    value_total = value_in_project.transform("sum") - value_in_class.transform("sum")
    value_mean = value_total / value_count.where(value_count > 0)  # no other class has the value

    # The mean label of the other classes of the project, for values that no other class has.
    in_project = labels.groupby(project)
    in_class = labels.groupby([project, class_name])
    other_count = in_project.transform("size") - in_class.transform("size")
    other_total = in_project.transform("sum") - in_class.transform("sum")
    other_mean = other_total / other_count.where(other_count > 0)  # a project with a single class

    return value_mean.fillna(other_mean)


# %% [markdown]
# The table shows the six best paper features.

# %%
single_feature_scores = {}
for feature in KAUFMAN_FEATURES:
    predictions = single_feature_predictor(features_f0_imputed[feature], mutants)
    single_feature_scores[feature] = project_medians(within_class_rho(predictions, mutants))

single_feature_scores = pd.DataFrame(single_feature_scores).T
single_feature_scores.sort_values("Median", ascending=False).head(6)

# %% [markdown]
# For context, the authors' 24-feature model is scored from its shipped predictions.

# %%
shipped_predictions = load_shipped_predictions(mutants, "all_features")
paper_rho = within_class_rho(shipped_predictions, mutants)

print(f"Authors' model, median of medians: {project_medians(paper_rho)['Median']:.3f}")

# %% [markdown]
# The figure ranks all 24 features against the authors' model (dashed line).

# %%
feature_kind = pd.concat([
    pd.Series("Categorical", index=STATIC_CATEGORICAL),
    pd.Series("Binary", index=STATIC_BINARY),
    pd.Series("Numeric", index=STATIC_NUMERIC),
])

ranked = single_feature_scores["Median"].sort_values(ascending=False)
bars = pd.DataFrame({"median_rho": ranked, "kind": feature_kind[ranked.index]}).rename_axis("feature").reset_index()
authors_score = project_medians(paper_rho)["Median"]

fig, ax = plt.subplots(figsize=(6.3, 4.6))
sns.barplot(data=bars, x="median_rho", y="feature", hue="kind", dodge=False, ax=ax)
ax.axvline(authors_score, color="0.3", linestyle="--", linewidth=1)
ax.axvline(0, color="0.3", linewidth=0.8)
ax.set_xlabel(r"Median within-class Spearman's $\rho$ over projects")
ax.set_ylabel("")
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.93, 0))
plt.show()

# %% [markdown]
# The mutation operator alone reaches 0.211, close to the 0.226 of the authors' model, and far above the next best feature (0.123). The other 23 features add only 0.015 in a linear model, which adds up one effect per feature and cannot use features that matter in combination.

# %% [markdown]
# ### 1.3 Interactions

# %% [markdown]
# Two features *interact* if the effect of one depends on the value of the other. The heatmap checks the operator group against the statement that encloses the mutant (`parentStmtContextBasic`). Each cell holds the mean TCAP minus the class mean, so positive values mark more useful mutants than average.

# %%
class_mean = mutants.groupby(["projectId", "className"])[TARGET].transform("mean")
relative_tcap = mutants[TARGET] - class_mean
operator_group = mutants["mutationOperatorGroup"]
statement = mutants["parentStmtContextBasic"]

cell_means = relative_tcap.groupby([operator_group, statement]).mean().unstack()
cell_counts = pd.crosstab(operator_group, statement)
common_statements = statement.value_counts().head(8).index

operator_means = relative_tcap.groupby(operator_group).mean().sort_values()
interaction = cell_means.where(cell_counts >= 100).loc[operator_means.index, common_statements]
interaction.insert(0, "All statements", operator_means)

# %% [markdown]
# The first column covers all statements, the others the 8 most common ones. Blank cells have fewer than 100 mutants.

# %%
fig, ax = plt.subplots(figsize=(6.3, 3.4))

sns.heatmap(
    interaction,
    cmap="vlag",
    center=0,
    vmin=-0.15,
    vmax=0.15,
    annot=True,
    fmt="+.2f",
    annot_kws={"fontsize": 6.5},
    linewidths=1,
    linecolor="white",
    cbar_kws={"label": "Mean TCAP minus class mean"},
    ax=ax,
)

ax.axvline(1, color="0.3", linewidth=1.5)

ax.set_xlabel("Enclosing statement")
ax.set_ylabel("Operator group")

ax.tick_params(axis="x", rotation=35)
ax.tick_params(axis="y", rotation=0)

plt.setp(ax.get_xticklabels(), ha="right")
plt.show()

# %% [markdown]
# The effect of an operator depends on the statement: literal replacements (`LVR`) lie below their class mean in most statements, but 0.14 above it inside a `return`, where the changed value reaches the caller directly.
#
# **The model must therefore capture interactions.** A linear model on these features adds one effect per feature, so it cannot. Tree ensembles can, and new features that describe the code around a mutant more directly can help any model.

# %% [markdown]
# ## 2. Building the extended feature set

# %% [markdown]
# The extended feature set, **F2**, starts from **F1**, the paper features with both bugs fixed. It then adds four families of new features, each describing a different part of the code around a mutant: the path summary, sibling mutants, the enclosing method, and the changed source text. `tcap.features` lists the features of each family.

# %% [markdown]
# ### 2.1 Fixing the two bugs

# %% [markdown]
# The two bugs are fixed first. `load_method_targets` gives Major's target of every mutant, the fixed method key, and `nesting_depths` recounts the nesting depths by whole statement names, so that a do-while loop counts once.

# %%
fixed_all = mutants_all.drop(columns=DYNAMIC + [TARGET])
fixed_all["methodTarget"] = load_method_targets(mutants_all)
fixed_all[NESTING_FEATURES] = nesting_depths(fixed_all["astStmtContextBasic"])

# %% [markdown]
# The eight method-level columns are then recomputed per method, keyed by Major's target. F1 holds the 24 fixed paper features of the covered mutants.

# %%
fixed_all[METHOD_FEATURES] = method_features(fixed_all, ["projectId", "methodTarget"])
features_f1 = fixed_all.loc[covered, KAUFMAN_FEATURES].reset_index(drop=True)

changed = ~np.isclose(features_f1[STATIC_NUMERIC], mutants[STATIC_NUMERIC], rtol=0, atol=1e-9, equal_nan=True)
print(f"Covered mutants with at least one changed paper feature: {changed.any(axis=1).mean():.1%}")

# %% [markdown]
# Almost half of the mutants change, so F1 is a substantially different input. The 46.8% in `2.0-db-data-quality` is slightly higher, as it also counts the method-level columns outside F0.

# %% [markdown]
# ### 2.2 The mutation log

# %% [markdown]
# The new families also need Major's log, `mutants.log`, which describes every mutant in seven colon-separated fields. The last field is the change as source text, e.g., `parameter == null |==> parameter != null`. `load_mutation_log` reads the log and splits each change at its arrow into the original and the replacement text.
#
# **Check:** the log agrees with the main table, and every change has exactly one arrow.

# %%
mutation_log = load_mutation_log()
mutation_log = mutants_all[["projectId", "mutantId"]].merge(mutation_log, on=["projectId", "mutantId"], how="left")

assert (mutation_log["operatorGroup"] == mutants_all["mutationOperatorGroup"]).all()
assert (mutation_log["line"] == mutants_all["lineNumber"]).all()
assert (mutation_log["target"] == fixed_all["methodTarget"]).all()
assert mutation_log["change"].str.count(r" \|==> ").eq(1).all()

# %% [markdown]
# The first mutants of Csv show what the log adds.

# %%
example = mutants_all["projectId"].eq("Csv") & mutants_all["mutantId"].isin([1, 4, 5])
mutation_log.loc[example, ["mutantId", "operatorGroup", "fromOperator", "toOperator", "original", "replacement"]]

# %% [markdown]
# The log records the exact replacement, such as `<CLASS>` to `<EMPTY>` for a string replaced by the empty string, and the original source text. The new features are built from `static_inputs`: the fixed static columns, the target, and the log.

# %%
log_columns = mutation_log[["fromOperator", "toOperator", "original", "replacement"]]
static_inputs = pd.concat([fixed_all, log_columns], axis=1)
new_features = pd.DataFrame(index=static_inputs.index)

# %% [markdown]
# ### 2.3 The path summary

# %% [markdown]
# The syntax tree path runs from the parent of the mutated node up to the root, through any enclosing classes. The paper treats the whole path as one category with up to 7,357 values, so nothing learned about one path transfers to similar ones. The path summary breaks it into shared parts:
#
# | Feature                            | Meaning                                                                   | Motivation                         |
# | ---------------------------------- | ------------------------------------------------------------------------- | ---------------------------------- |
# | `astDepth`                         | Number of nodes on the path                                               | Deep code is reached by few tests  |
# | `inIfCondition`, `inLoopCondition` | The path passes through the condition of an `if` or a loop                | Changes control flow               |
# | `inReturn`                         | The path passes through a `return` statement                              | Visible to the caller              |
# | `inThrow`, `inCatch`               | The path passes through a `throw` statement or a `catch` block            | Error handling is often untested   |
# | `inNewClass`                       | The path passes through an object creation (`new`)                        | Often builds unchecked messages    |
# | `astPrefix2`                       | The first two nodes of the detailed path, e.g., `PARENTHESIZED;IF:COND`   | Between the parent and full path   |
#
# The flags describe the path, not only the innermost statement. A mutant in the body of an anonymous class passes through the `new` that creates it, and a deleted `return` statement is not inside a `return`, since the path starts at its parent.

# %%
node_names = static_inputs["astContextBasic"].str.split(";").explode()
edge_names = static_inputs["astContextDetailed"].str.split(";").explode()

new_features["astDepth"] = node_names.groupby(level=0).size()
new_features["inIfCondition"] = edge_names.eq("IF:COND").groupby(level=0).any().astype(int)
new_features["inLoopCondition"] = edge_names.str.endswith("LOOP:COND").groupby(level=0).any().astype(int)
new_features["inReturn"] = node_names.eq("RETURN").groupby(level=0).any().astype(int)
new_features["inThrow"] = node_names.eq("THROW").groupby(level=0).any().astype(int)
new_features["inCatch"] = node_names.eq("CATCH").groupby(level=0).any().astype(int)
new_features["inNewClass"] = node_names.eq("NEW_CLASS").groupby(level=0).any().astype(int)
new_features["astPrefix2"] = static_inputs["astContextDetailed"].str.split(";").str[:2].str.join(";")

# %% [markdown]
# ### 2.4 Sibling mutants

# %% [markdown]
# Mutants that change the same expression are detected by similar tests, so a mutant with many siblings is more likely to be subsumed. Siblings are known before any test runs:
#
# | Feature                    | Meaning                                                        |
# | -------------------------- | -------------------------------------------------------------- |
# | `mutantsOnLine`            | Number of mutants on the same line of the same method          |
# | `mutantsOnExpression`      | Number of mutants of the same original expression on that line |
# | `operatorsOnLine`          | Number of distinct operator groups applied to the line         |
# | `lineHasLiteral`           | The line has a literal replacement (`LVR`) mutant              |
# | `lineHasStatementDeletion` | The line has a statement deletion (`STD`) mutant               |

# %%
line_keys = [static_inputs["projectId"], static_inputs["methodTarget"], static_inputs["lineNumber"]]
expression_keys = line_keys + [static_inputs["original"]]
line_groups = static_inputs.groupby(line_keys)

is_literal = static_inputs["mutationOperatorGroup"].eq("LVR")
is_deletion = static_inputs["mutationOperatorGroup"].eq("STD")

new_features["mutantsOnLine"] = line_groups["mutantId"].transform("size")
new_features["mutantsOnExpression"] = static_inputs.groupby(expression_keys)["mutantId"].transform("size")
new_features["operatorsOnLine"] = line_groups["mutationOperatorGroup"].transform("nunique")
new_features["lineHasLiteral"] = is_literal.groupby(line_keys).transform("max").astype(int)
new_features["lineHasStatementDeletion"] = is_deletion.groupby(line_keys).transform("max").astype(int)

# %% [markdown]
# ### 2.5 The enclosing method

# %% [markdown]
# The method family describes what kind of method contains the mutant:
#
# | Feature                                    | Meaning                                                                                                                  | Motivation                          |
# | ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------ | ----------------------------------- |
# | `methodName`                               | The bare method name, such as `equals` or `<init>` (constructors), unlike the full signature in the shipped column       | Same name, same role                |
# | `methodKind`                               | Constructor, object method (`equals`, `hashCode`, `toString`, `clone`, `compareTo`), getter, setter, other, or no method | Covers rare names                   |
# | `numParameters`                            | Number of parameters                                                                                                     | Size of the input space             |
# | `numMutantsInSameMethod`, `methodLineSpan` | Number of mutants in the method, and the lines between its first and last mutant (fixed key)                             | Size of the method                  |
# | `singleLineMethod`                         | All mutants of the method are on one line                                                                                | Marks the undefined `lineRatio`     |
# | `inInnerClass`                             | The method belongs to an inner or anonymous class                                                                        | Callbacks are hard to reach         |
#
# The name and parameters come from the target, e.g., `org.apache.commons.csv.Assertions@notNull(java.lang.Object,java.lang.String)`, which has no `@` part for code outside methods. The parameters are counted by their commas, so a generic type such as `Map<K,V>` adds one too many; this is a known inaccuracy of `numParameters`.

# %%
target_parts = static_inputs["methodTarget"].str.extract(r"(?P<owner>[^@]*)(?:@(?P<name>[^(]*)\((?P<parameters>.*)\))?")
method_name = target_parts["name"]

parameter_list = target_parts["parameters"].fillna("")
parameter_count = parameter_list.str.count(",") + 1
parameter_count = parameter_count.where(parameter_list != "", 0)

# %% [markdown]
# A getter starts with `get`, `is`, or `has` and takes no parameters; a setter starts with `set` and takes one.

# %%
no_method = method_name.isna()
is_constructor = method_name.eq("<init>")
is_object_method = method_name.isin(["equals", "hashCode", "toString", "clone", "compareTo"])
is_getter = method_name.str.match(r"(get|is|has)[A-Z]", na=False) & parameter_count.eq(0)
is_setter = method_name.str.match(r"set[A-Z]", na=False) & parameter_count.eq(1)

new_features["methodName"] = method_name.fillna("(no method)")
new_features["methodKind"] = np.select(
    [no_method, is_constructor, is_object_method, is_getter, is_setter],
    ["no method", "constructor", "object method", "getter", "setter"],
    "other",
)
new_features["numParameters"] = parameter_count
new_features["numMutantsInSameMethod"] = static_inputs["numMutantsInSameMethod"]
new_features["methodLineSpan"] = static_inputs["maxLineNumberInSameMethod"] - static_inputs["minLineNumberInSameMethod"]
new_features["singleLineMethod"] = new_features["methodLineSpan"].eq(0).astype(int)
new_features["inInnerClass"] = target_parts["owner"].str.contains("$", regex=False).astype(int)

# %% [markdown]
# ### 2.6 The changed source text

# %% [markdown]
# The last family comes from the source text of each change:
#
# | Feature              | Meaning                                                                                                       | Motivation                           |
# | -------------------- | ------------------------------------------------------------------------------------------------------------- | ------------------------------------ |
# | `literalReplacement` | For literal replacements (`LVR`), the direction of the change, such as `POS:0` or `POS:NEG`; `none` otherwise | Breaks ties the operator cannot      |
# | `expressionLength`   | Length of the original expression in characters                                                               | More parts for tests to miss         |
# | `involvesNull`       | The original expression contains `null`                                                                       | Null checks guard rare paths         |
# | `involvesCall`       | The original expression contains a method call                                                                | Couples the mutant to other code     |

# %%
replacement_direction = static_inputs["fromOperator"] + ":" + static_inputs["toOperator"]

new_features["literalReplacement"] = np.where(is_literal, replacement_direction, "none")
new_features["expressionLength"] = static_inputs["original"].str.len()
new_features["involvesNull"] = static_inputs["original"].str.contains(r"\bnull\b").astype(int)
new_features["involvesCall"] = static_inputs["original"].str.contains(r"[A-Za-z_]\w*\s*\(").astype(int)

# %% [markdown]
# ### 2.7 The extended feature set

# %% [markdown]
# F2 joins F1 and the 24 new features for the covered mutants, and is saved to `data/processed/features-f2.parquet`.

# %%
covered_new_features = new_features.loc[covered, NEW_FEATURES].reset_index(drop=True)
features_f2 = pd.concat([features_f1, covered_new_features], axis=1)

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
features_f2.to_parquet(PROCESSED_DATA_DIR / "features-f2.parquet")

print(f"F2: {features_f2.shape[1]} features")

# %% [markdown]
# ## 3. How the new features relate to TCAP

# %% [markdown]
# Every new feature is scored with the single-feature predictor, to describe it rather than to select it. The table shows the six best.

# %%
new_single_scores = {}
for feature in NEW_FEATURES:
    predictions = single_feature_predictor(features_f2[feature], mutants)
    new_single_scores[feature] = project_medians(within_class_rho(predictions, mutants))

new_single_scores = pd.DataFrame(new_single_scores).T
new_single_scores.sort_values("Median", ascending=False).head(6)

# %% [markdown]
# The figure ranks all 24 new features against the mutation operator and the best numeric or binary feature of F0.

# %%
feature_family = pd.concat([pd.Series(family, index=columns) for family, columns in NEW_FEATURE_FAMILIES.items()])
ranked = new_single_scores["Median"].sort_values(ascending=False)
bars = pd.DataFrame({"median_rho": ranked, "family": feature_family[ranked.index]}).rename_axis("feature").reset_index()

operator_score = single_feature_scores.loc["mutationOperator", "Median"]
best_paper_numeric = single_feature_scores.loc[STATIC_BINARY + STATIC_NUMERIC, "Median"].max()
operator_label = f"mutationOperator ({operator_score:.3f})"
numeric_label = f"Best F0 numeric or binary ({best_paper_numeric:.3f})"

fig, ax = plt.subplots(figsize=(6.3, 4.8))
sns.barplot(data=bars, x="median_rho", y="feature", hue="family", dodge=False, ax=ax)
ax.axvline(operator_score, color="0.3", linestyle="--", linewidth=1, label=operator_label)
ax.axvline(best_paper_numeric, color="0.3", linestyle=":", linewidth=1, label=numeric_label)
ax.axvline(0, color="0.3", linewidth=0.8)
ax.set_xlabel(r"Median within-class Spearman's $\rho$ over projects")
ax.set_ylabel("")
ax.legend(frameon=False, loc="lower right")
plt.show()

# %% [markdown]
# Several new features beat every numeric or binary feature of F0 (0.074), led by `inThrow` (0.156) and `inNewClass` (0.134), but none comes close to the operator (0.211). Their value must lie in combination, so we keep even those near zero and let the models decide.
#
# The table compares the shares of tied mutants under F0 and F2.

# %%
pd.DataFrame({
    "F0": tied_mutants(mutants[KAUFMAN_FEATURES], mutants).mean(),
    "F2": tied_mutants(features_f2, mutants).mean(),
}).T.style.format("{:.1%}")

# %% [markdown]
# F2 breaks most of the ties: 10% of the mutants remain tied, against 32% with F0, and only 3% are in ties with different TCAP values, against 12%.

# %% [markdown]
# ## 4. Do the bug fixes or the method name help?

# %% [markdown]
# The baseline, ridge regression with the authors' preprocessing, is trained on F0, on F1, and on F1 plus the one-hot encoded method name. The fixed method key describes the size of a method, but not its role, such as `equals` or a constructor. Adding the name tests whether that role helps even a linear model.

# %%
name_encoder = OneHotEncoder(min_frequency=MIN_CATEGORY_SIZE, handle_unknown="infrequent_if_exist")
paper_plus_name = ColumnTransformer(
    [("paper", paper_preprocessor(), KAUFMAN_FEATURES), ("methodName", name_encoder, ["methodName"])],
    sparse_threshold=1.0,
)
name_pipeline = make_pipeline(paper_plus_name, Ridge(alpha=1.0, solver="sparse_cg"))

# %% [markdown]
# All three use the folds of the evaluation protocol from `3.0-db-baseline-and-protocol`.

# %%
folds = grouped_folds(mutants)
features_f1_name = features_f2[KAUFMAN_FEATURES + ["methodName"]]

baseline_predictions = evaluate("ridge-f0-cv", baseline_pipeline(), mutants[KAUFMAN_FEATURES], mutants, folds)
f1_predictions = evaluate("ridge-f1-cv", baseline_pipeline(), features_f1, mutants, folds)
f1_name_predictions = evaluate("ridge-f1-name-cv", name_pipeline, features_f1_name, mutants, folds)

baseline_rho = within_class_rho(baseline_predictions, mutants)
f1_rho = within_class_rho(f1_predictions, mutants)
f1_name_rho = within_class_rho(f1_name_predictions, mutants)

print(f"Baseline weighted mean: {weighted_mean(baseline_rho, class_sizes):.3f}")

# %% [markdown]
# Both models on F1 are tested against the baseline, with the Holm correction over the two tests.

# %%
fix_tests = paired_tests({"F1": (f1_rho, baseline_rho), "F1 + method name": (f1_name_rho, baseline_rho)}, class_sizes)
fix_tests.insert(0, "weighted_mean", [weighted_mean(f1_rho, class_sizes), weighted_mean(f1_name_rho, class_sizes)])
fix_tests.style.format(TEST_FORMAT)

# %% [markdown]
# **The fixes alone do not help.** F1 wins 53% of the classes against 37%, but its weighted mean falls from 0.262 to 0.256, so it is not better. **The method name helps clearly**: it wins 57% of the classes and raises the weighted mean to 0.281 ($p < 10^{-11}$).

# %% [markdown]
# ## Summary

# %% [markdown]
# - The mutation operator alone reaches a median $\rho$ of 0.211, close to the authors' 24-feature model (0.226).
# - Literal replacements lie 0.14 above their class mean inside a `return`, but below it in most statements.
# - F2 adds 24 new features to F1, the paper features with both bugs fixed.
# - The best new single feature, `inThrow`, reaches 0.156, against 0.074 for the best numeric or binary F0 feature.
# - F2 cuts the tied mutants from 32.2% to 10.3%, and those in ties with mixed labels from 12.4% to 3.3%.
# - For ridge regression, the bug fixes alone do not help (a weighted mean of 0.256 against 0.262).
# - The method name does help, raising the weighted mean to 0.281 ($p < 10^{-11}$).
