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
# # The Dataset and the Target

# %% [markdown]
# Mutation testing makes small artificial changes to a program, called *mutants*, and checks whether the tests detect them. Kaufman et al. (2022) published a dataset that labels each mutant with its *test completeness advancement probability* (TCAP). This notebook examines that dataset. It answers three questions:
#
# 1. What does the dataset contain, and which of its columns may serve as features?
# 2. Does the label follow the definition of TCAP, and what does its distribution look like?
# 3. How should predictions of TCAP be scored?

# %% [markdown]
# ## Setup

# %% [markdown]
# The authors' artifact ([10.6084/m9.figshare.19074428](https://doi.org/10.6084/m9.figshare.19074428)) must be extracted into `data/raw/kaufman2022/`.

# %%
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import matplotlib.pyplot as plt

from tcap.dataset import DYNAMIC, IDENTIFIERS, STATIC, TARGET, load_kill_map, load_mutants, load_targets
from tcap.plots import set_style

set_style()

# %% [markdown]
# ## 1. The dataset

# %% [markdown]
# The artifact covers 9 Java projects from the Defects4J benchmark. For each, the authors generated every mutant with the Major framework and ran all tests against it. A test *covers* a mutant if it executes the changed code, and *detects* (or *kills*) it if it then fails. The notebooks use these files from each project's folder:
#
# | File                     | Content                                                                                  |
# | ------------------------ | ---------------------------------------------------------------------------------------- |
# | `customized-mutants.csv` | One row per mutant: identifiers, static features, test outcomes, and the TCAP label      |
# | `killMap.csv`            | One row per detection: a test and the mutant it detects                                  |
# | `mutant_class.map`       | One row per mutant: its class, method, and line                                          |
# | `mutants.log`            | One line per mutant: its operator, location, and source code before and after the change |

# %% [markdown]
# ### 1.1 Loading the main table

# %% [markdown]
# `load_mutants` concatenates the main tables of all projects, without the large `testSignature` column, which no model uses.

# %%
mutants_all = load_mutants()

print(f"{mutants_all.shape[0]:,} mutants, {mutants_all.shape[1]} columns")

# %% [markdown]
# The first mutant of Csv, `parameter == null |==> parameter != null`, shows what a row holds.

# %%
mutants_all.query("projectId == 'Csv' and mutantId == 1").T

# %% [markdown]
# A row holds the mutant's location, its mutation (`ROR`, `EQUAL_TO:NOT_EQUAL_TO`), static features of the mutated code, the test outcomes (169 tests cover this mutant and 156 detect it), and the label `pKillsDom` (here 1.0).

# %% [markdown]
# ### 1.2 Keeping only covered mutants

# %% [markdown]
# An uncovered mutant is executed by no test, so its TCAP of 0 reflects missing tests rather than the mutant. As in the paper, we keep only covered mutants in `mutants`.

# %%
covered = mutants_all["isCovered"] == 1
mutants = mutants_all[covered].reset_index(drop=True)

print(f"{len(mutants):,} covered mutants in {mutants['className'].nunique():,} classes")
print(f"Uncovered mutants removed: {1 - len(mutants) / len(mutants_all):.1%}")
print(f"Mean TCAP of the covered mutants: {mutants[TARGET].mean():.2f}")

# %% [markdown]
# ### 1.3 Projects and classes

# %% [markdown]
# In the paper's *Project-Only* setting, a model ranks the mutants of one class at a time, trained on the other classes of the same project. Classes are thus the unit of evaluation.

# %%
projects = mutants.groupby("projectId").agg(
    classes=("className", "nunique"),
    mutants=("className", "size"),
    mean_tcap=(TARGET, "mean"),
)
projects["uncovered_share"] = 1 - mutants_all.groupby("projectId")["isCovered"].mean()
projects

# %% [markdown]
# The projects differ widely: 46% of Chart's mutants are uncovered against 2% of Cli's, and the mean TCAP ranges from 0.42 (Chart) to 0.74 (Lang).
#
# **Check:** the counts match Table 1 of Kaufman et al. (2022).

# %%
KAUFMAN_TABLE_1 = pd.DataFrame(
    {
        "classes": [446, 20, 50, 257, 9, 41, 29, 135, 97],
        "mutants": [65300, 2838, 24281, 19480, 1986, 8434, 3117, 18530, 38532],
    },
    index=["Chart", "Cli", "Codec", "Collections", "Csv", "Gson", "JacksonXml", "JxPath", "Lang"],
)

assert (projects["classes"] == KAUFMAN_TABLE_1["classes"]).all()
assert (projects["mutants"] == KAUFMAN_TABLE_1["mutants"]).all()

# %% [markdown]
# Class sizes are also skewed, as the table shows.

# %%
class_sizes = mutants.groupby(["projectId", "className"]).size()
class_sizes.groupby("projectId").agg(
    largest_to_median=lambda sizes: sizes.max() / sizes.median(),
    largest_tenth_share=lambda sizes: sizes.nlargest(round(0.1 * len(sizes))).sum() / sizes.sum(),
)

# %% [markdown]
# The largest class is 9 to 74 times the size of the median class, and the largest 10% of classes hold 38% to 66% of the mutants. A metric that weighs every class equally can thus hide a poor ranking of most mutants.

# %% [markdown]
# ### 1.4 Feature catalog

# %% [markdown]
# `tcap.dataset` sorts the 47 columns into five groups:
#
# - **Location** (7 columns): the project, class, method, and line, used for grouping only.
# - **Mutation** (2): the operator group (e.g., `ROR`) and the exact operator.
# - **Static features** (25): the type and kind of the mutated node, its path in the syntax tree, its children, its nesting depth, its relative line, and the size of its method.
# - **Test outcomes** (12): results of running the tests, such as `isKilled` and `isDominator`.
# - **Label** (1): `pKillsDom`, the TCAP.
#
# The paper's feature set, **F0**, holds the 2 mutation columns and 22 of the static features. It leaves out the 3 method-level columns `numMutantsInSameMethod`, `minLineNumberInSameMethod`, and `maxLineNumberInSameMethod`. **Check:** the groups cover every column exactly once.

# %%
assert sorted(IDENTIFIERS + STATIC + DYNAMIC + [TARGET]) == sorted(mutants.columns)

# %% [markdown]
# The table counts the distinct and missing values of the 27 candidate features: the mutation and the static columns (`STATIC`).

# %%
pd.DataFrame({
    "distinct_values": mutants[STATIC].nunique(),
    "missing": mutants[STATIC].isna().sum(),
    "missing_share": mutants[STATIC].isna().mean(),
})

# %% [markdown]
# The path features have thousands of distinct values, so rare categories must be merged before one-hot encoding. Only three features have missing values, at most 12.7% (`nodeTypeBasic`).

# %% [markdown]
# ### 1.5 The leakage boundary

# %% [markdown]
# The test outcomes are only known after running every test against every mutant, which is the cost that a model should avoid. As features, they would also leak the label. The table gives their Spearman correlation with TCAP, without the constant columns.

# %%
(
    mutants[[column for column in DYNAMIC if mutants[column].nunique() > 1]]
    .corrwith(mutants[TARGET], method="spearman")
    .rename("spearman_with_tcap")
    .sort_values(key=abs, ascending=False)
    .to_frame()
)

# %% [markdown]
# Several test outcomes almost determine the label, such as `expKilledDomNodes` (0.96) and `isKilled` (0.85). By definition, an undetected mutant has a TCAP of 0 and a dominator a TCAP of 1. **Check:** both hold.

# %%
undetected = mutants["isKilled"] == 0
dominators = mutants["isDominator"] == 1

assert (mutants.loc[undetected, TARGET] == 0).all()
assert (mutants.loc[dominators, TARGET] == 1).all()

print(f"Mutants whose TCAP follows from isKilled and isDominator alone: {(undetected | dominators).mean():.0%}")

# %% [markdown]
# These two binary columns alone fix 62% of the labels. We therefore use only the static columns as features.

# %% [markdown]
# ## 2. The target

# %% [markdown]
# Let $T(m)$ be the tests that detect mutant $m$. A detected mutant is a *dominator* if no other mutant of its class is detected by a strict, non-empty subset of its tests, and $D$ is the set of dominators. TCAP is the share of the tests that detect $m$ which also detect a dominator:
#
# $$\mathrm{TCAP}(m) = \frac{\left|\{\, t \in T(m) : t \in T(d) \text{ for some } d \in D \,\}\right|}{|T(m)|}, \qquad \mathrm{TCAP}(m) = 0 \text{ if } T(m) = \emptyset.$$
#
# A test suite that detects every dominator detects every detectable mutant of the class. A high TCAP therefore means that a test written to detect $m$ likely also detects a dominator, and so makes the test suite more complete. Ranking mutants by TCAP shows a developer the most useful ones first. Measuring it requires running every test, so it must be predicted from static features: a supervised regression problem.

# %% [markdown]
# ### 2.1 Rebuilding TCAP from the detection matrix

# %% [markdown]
# To check that `pKillsDom` follows the definition, TCAP is rebuilt from the raw test results, with the dominators determined per class as in the authors' labeling script. `load_kill_map` lists every detection with the class of its mutant.

# %%
kills = load_kill_map()
kills.head()

# %% [markdown]
# The class comes from Major's *target*, e.g., `StaticBucketMap$KeySet@remove(java.lang.Object)`, cut at the first `$` or `@`, so inner classes belong to their top-level class.

# %%
targets = load_targets()
targets.head()

# %% [markdown]
# Each class gets a detection matrix of its detected mutants and tests. Undetected mutants are not in the kill map, so their TCAP is 0.

# %%
class_results = []

for (project, _), class_kills in kills.groupby(["projectId", "className"]):
    detections = pd.crosstab(class_kills["mutantId"], class_kills["test"]) > 0
    detecting_tests = [frozenset(detections.columns[row]) for row in detections.to_numpy()]

    is_dominator = []
    for mutant_tests in detecting_tests:
        subsumed = any(other_tests < mutant_tests for other_tests in detecting_tests)
        is_dominator.append(not subsumed)

    dominator_tests = detections[is_dominator].any(axis=0)
    tcap = (detections & dominator_tests).sum(axis=1) / detections.sum(axis=1)

    class_result = pd.DataFrame({"mutantId": detections.index, "dominator": is_dominator, "tcap": tcap.to_numpy()})
    class_results.append(class_result.assign(projectId=project))

rebuilt = pd.concat(class_results, ignore_index=True)

# %% [markdown]
# **Check:** the rebuilt values match the label and the dominator flag of the main table.

# %%
check = mutants.merge(rebuilt, on=["projectId", "mutantId"], how="left").fillna({"tcap": 0.0, "dominator": False})

assert np.allclose(check["tcap"], check[TARGET], rtol=0, atol=1e-12)
assert (check["dominator"] == check["isDominator"].astype(bool)).all()

print(f"Largest absolute difference in TCAP: {(check['tcap'] - check[TARGET]).abs().max():.1e}")

# %% [markdown]
# Both match for all 182,498 covered mutants, up to rounding. Since the dominators are determined per class, TCAP is relative to the other mutants of a class, and only fully comparable within it.

# %% [markdown]
# ### 2.2 The shape of TCAP

# %% [markdown]
# Each covered mutant is *undetected*, a *dominator*, or *subsumed* (detected, but not a dominator). The table crosses these kinds with three ranges of TCAP, as shares of all covered mutants.

# %%
KINDS = ["Undetected", "Subsumed", "Dominator"]
TCAP_VALUES = ["TCAP = 0", "0 < TCAP < 1", "TCAP = 1"]

kind = np.select([undetected, dominators], ["Undetected", "Dominator"], "Subsumed")
mutant_kind = pd.Series(pd.Categorical(kind, categories=KINDS), name="kind")

value = np.select([mutants[TARGET] == 0, mutants[TARGET] == 1], ["TCAP = 0", "TCAP = 1"], "0 < TCAP < 1")
tcap_value = pd.Series(pd.Categorical(value, categories=TCAP_VALUES), name="tcap")

kinds = pd.crosstab(mutant_kind, tcap_value, normalize="all", margins=True, margins_name="All")
kinds.style.format("{:.1%}")

# %% [markdown]
# Only the subsumed mutants (38%) can lie strictly between 0 and 1. Even so, 11% of all mutants are subsumed yet score exactly 1. The histogram shows the 27% strictly between 0 and 1.

# %%
between = mutants.loc[tcap_value == "0 < TCAP < 1", TARGET]
fractions = [0, 1 / 3, 1 / 2, 2 / 3, 3 / 4, 1]

fig, ax = plt.subplots(figsize=(3.5, 2.2))
ax.hist(between, bins=40, range=(0, 1), color="C0", edgecolor="white", linewidth=0.4)
ax.set_xticks(fractions, ["0", "1/3", "1/2", "2/3", "3/4", "1"])
ax.set_xlabel("TCAP of the mutants between 0 and 1")
ax.set_ylabel("Mutants")
plt.show()

# %% [markdown]
# The values cluster at simple fractions, as TCAP is a ratio of small counts of tests. The label is bounded, nearly binary, and heavily tied, so error metrics such as RMSE say little about the order of the mutants.

# %% [markdown]
# ### 2.3 TCAP across projects

# %% [markdown]
# The figure splits each project's mutants into the three ranges of TCAP.

# %%
project_values = pd.crosstab(mutants["projectId"], tcap_value, normalize="index")
project_values = project_values.loc[projects["mean_tcap"].sort_values().index]

fig, ax = plt.subplots(figsize=(4.5, 2.6))
project_values.plot.barh(stacked=True, color=["C3", "C0", "C2"], width=0.75, edgecolor="white", ax=ax)
ax.set_xlim(0, 1)
ax.set_xlabel("Share of covered mutants")
ax.set_ylabel("")
ax.legend(frameon=False, ncols=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
plt.show()

# %% [markdown]
# Chart has 48% of its mutants at 0, while Lang has 61% at 1. Such differences support one model per project, as in the Project-Only setting.

# %% [markdown]
# ## 3. Scoring predictions

# %% [markdown]
# A model is useful if it puts the more useful mutants first, so it is scored by Spearman's rank correlation $\rho$ between the predicted and the true TCAP. This section decides over which mutants $\rho$ is computed, and how the scores are summarized.

# %% [markdown]
# ### 3.1 Between and within classes

# %% [markdown]
# A model must order the mutants within a class, but part of the variance of TCAP only separates one class from another. The variance splits into a part between and a part within classes:
#
# $$\sum_i (y_i - \bar{y})^2 = \underbrace{\sum_c n_c (\bar{y}_c - \bar{y})^2}_{\text{between classes}} + \underbrace{\sum_c \sum_{i \in c} (y_i - \bar{y}_c)^2}_{\text{within classes}},$$
#
# where $y_i$ is the TCAP of mutant $i$, $\bar{y}_c$ and $n_c$ are the mean TCAP and size of class $c$, and $\bar{y}$ is the overall mean. `between_share` computes the share between groups.


# %%
def between_share(values: pd.Series, groups) -> float:
    """Share of the variance of the values that is explained by the group means."""
    group_means = values.groupby(groups).transform("mean")
    within = ((values - group_means) ** 2).sum()
    total = ((values - values.mean()) ** 2).sum()
    return 1 - within / total


# %% [markdown]
# It is applied per project and over all projects.

# %%
variance_split = {}
variance_split["All projects"] = between_share(mutants[TARGET], [mutants["projectId"], mutants["className"]])

for project, group in mutants.groupby("projectId"):
    variance_split[project] = between_share(group[TARGET], group["className"])

pd.Series(variance_split, name="between_share").to_frame()

# %% [markdown]
# The class explains 24% of the variance overall (46% in Codec), so 76% lies within classes. Still, the between part can inflate a *pooled* $\rho$, computed over all mutants of a project at once. A predictor that gives every mutant the mean TCAP of its class ranks nothing within a class, yet scores as follows when $\rho$ is pooled over a project.

# %%
class_mean = mutants.groupby(["projectId", "className"])[TARGET].transform("mean")

pooled_rho = {}
for project, group in mutants.groupby("projectId"):
    pooled_rho[project] = spearmanr(class_mean[group.index], group[TARGET]).statistic

pooled_rho = pd.Series(pooled_rho, name="pooled_rho")
pooled_rho["Median"] = pooled_rho.median()
pooled_rho.to_frame().T

# %% [markdown]
# It reaches a median pooled $\rho$ of 0.30, more than the 0.226 that Kaufman et al. (2022) report for their model within classes. We therefore score rankings within each class.

# %% [markdown]
# ### 3.2 The evaluation metrics

# %% [markdown]
# Both metrics start from Spearman's $\rho$ between the predicted and the true TCAP within each class:
#
# - **Median of medians**, the paper's metric: the median $\rho$ per project, then the median over the 9 projects. It weighs every class equally.
# - **Weighted mean**: the mean $\rho$ over all classes, weighted by their sizes, so it describes the typical mutant.
#
# `tcap.evaluation` implements both (`within_class_rho`, `project_medians`, and `weighted_mean`). $\rho$ is undefined for a class with one mutant or a constant TCAP. As in the paper, such classes stay in training but are left out of the metrics. $\rho$ is also undefined if a model predicts the same value for every mutant of a class, which happens when they share all their feature values. Such a class is left out of that model's scores.

# %%
class_labels = mutants.groupby(["projectId", "className"])[TARGET]
single_mutant = class_labels.size() == 1
constant_label = (class_labels.nunique() == 1) & ~single_mutant
unusable = single_mutant | constant_label

unusable_classes = pd.DataFrame({
    "classes": class_sizes.groupby("projectId").size(),
    "single_mutant": single_mutant.groupby("projectId").sum(),
    "constant_label": constant_label.groupby("projectId").sum(),
    "unusable": unusable.groupby("projectId").sum(),
    "mutants_in_unusable": class_sizes.where(unusable, 0).groupby("projectId").sum(),
    "usable": (~unusable).groupby("projectId").sum(),
})

unusable_classes.loc["Total"] = unusable_classes.sum()
unusable_classes

# %% [markdown]
# The 95 unusable classes hold only 353 mutants, leaving 989 classes for evaluation. Csv keeps 8 and Cli 18, so their project scores will be noisy.

# %% [markdown]
# ## Summary

# %% [markdown]
# - The counts match Table 1 of Kaufman et al. (2022), and the rebuilt TCAP matches all 182,498 labels.
# - `isKilled` and `isDominator` alone fix 62% of the labels, so only the static columns serve as features.
# - TCAP is nearly binary (32.1% of the mutants at 0, 41.0% at 1), so models are scored by Spearman's $\rho$.
# - The class explains 24% of the variance of TCAP, and class means alone reach a median pooled $\rho$ of 0.30.
# - $\rho$ is therefore computed within each class, which is possible in 989 of the 1,084 classes.
# - The median of medians weighs every class equally, and the weighted mean weighs classes by their size.
