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
# # Data Quality

# %% [markdown]
# The static features of Kaufman et al. (2022) describe the source code around each mutant and were computed by the authors' own code. This notebook checks them for missing values, outliers, errors in that code, and mutants that the features cannot tell apart. It answers three questions:
#
# 1. Which data quality problems do the static features have?
# 2. What causes each problem?
# 3. How should each problem be treated?

# %% [markdown]
# ## Setup

# %%
import numpy as np
import pandas as pd

from tcap.dataset import KAUFMAN_FEATURES, load_method_targets, load_mutants
from tcap.features import METHOD_FEATURES, method_features, nesting_depths, tied_mutants
from tcap.plots import set_style

set_style()

# %% [markdown]
# Static features must not depend on which tests exist, so some are recomputed over all generated mutants (`mutants_all`), not only the covered ones (`mutants`).

# %%
mutants_all = load_mutants()
covered = mutants_all["isCovered"] == 1
mutants = mutants_all[covered].reset_index(drop=True)

# %% [markdown]
# ## 1. Missing values

# %% [markdown]
# Three static features have missing values, from two separate causes.

# %% [markdown]
# ### 1.1 Missing node types

# %% [markdown]
# The table shows which mutants lack a type, by the syntax tree node they mutate. **Check:** only statement deletions lack a type, and the detailed type is never missing alone.

# %%
basic_missing = mutants["nodeTypeBasic"].isna()
detailed_missing = mutants["nodeTypeDetailed"].isna()

assert (mutants.loc[basic_missing, "mutationOperatorGroup"] == "STD").all()
assert not (detailed_missing & ~basic_missing).any()

untyped_nodes = mutants.loc[basic_missing, "nodeContextBasic"].value_counts().rename("mutants without a type")
untyped_nodes.head(5).to_frame()

# %% [markdown]
# A statement deletion (`STD`) removes a whole statement, such as a method call or a `return`, so its node has no basic expression type. `nodeTypeDetailed` still records the type of the deleted expression for most of them, such as `VOID` for a call.
#
# **Treatment:** the constant category `"Unknown"`, as in the authors' pipeline.

# %% [markdown]
# ### 1.2 Undefined `lineRatio`

# %% [markdown]
# `lineRatio` is a mutant's relative position in its method, $(\text{line} - \text{first line}) / (\text{last line} - \text{first line})$, over the lines of the method's mutants. **Check:** it is missing exactly when the first and last line are the same.

# %%
single_line_method = mutants["minLineNumberInSameMethod"] == mutants["maxLineNumberInSameMethod"]
assert (single_line_method == mutants["lineRatio"].isna()).all()

print(f"Mutants whose method has all its mutants on one line: {single_line_method.sum():,}")
print(f"Share of the covered mutants: {single_line_method.mean():.1%}")

# %% [markdown]
# The formula then divides 0 by 0, so the value is undefined rather than unobserved.
#
# **Treatment:** mean imputation, as in the paper, for models that cannot handle missing values. LightGBM and CatBoost can, so they receive the values as missing.

# %% [markdown]
# ## 2. Outliers

# %% [markdown]
# Among the paper's numeric features, the ratios lie between 0 and 1 by construction, so only the nesting counts can have extreme values.

# %%
nesting_columns = ["nestingTotal", "nestingLoop", "nestingIf", "maxNestingInSameMethod"]
nesting_summary = mutants[nesting_columns].describe(percentiles=[0.5, 0.9, 0.99]).T
nesting_summary["skew"] = mutants[nesting_columns].skew()
nesting_summary.drop(columns="count")

# %% [markdown]
# The counts are strongly right-skewed: the 99th percentile of `nestingTotal` is 7, but the maximum is 37. The table lists the classes of the mutants nested in more than 10 `if` statements.

# %%
deep = mutants[mutants["nestingIf"] > 10]
deep_classes = deep.groupby(["projectId", "className"]).size().rename("mutants")
deep_classes.sort_values(ascending=False).head(5).to_frame()

# %% [markdown]
# They come from a few classes, mostly JxPath's generated `XPathParser` and Codec's phonetic encoders, which are long `else if` chains. Each `else if` nests in the previous `else`, so these values are real code.
#
# **Treatment:** keep all values; optionally, apply `log1p` to the counts for linear models.

# %% [markdown]
# ## 3. The method-key bug

# %% [markdown]
# Eight features describe the method that contains a mutant, such as its number of mutants and its maximum nesting depth. The authors' script groups the mutants by `projectId`, `bugId`, and `methodName`, without the class. `method_features` recomputes the eight features for any grouping key.
#
# **Check:** the authors' key reproduces every shipped value, up to rounding.

# %%
shipped_features = mutants[METHOD_FEATURES]
features_by_name = method_features(mutants_all, ["projectId", "bugId", "methodName"])

assert np.isclose(features_by_name[covered], shipped_features, rtol=0, atol=1e-9, equal_nan=True).all()

# %% [markdown]
# But a method name is not unique within a project.

# %%
methods_by_name = mutants_all.groupby(["projectId", "methodName"])
shared_names = pd.DataFrame({
    "classes": methods_by_name["className"].nunique(),
    "mutants": methods_by_name.size(),
})
shared_names = shared_names[shared_names["classes"] > 1]

print(f"Method names shared by more than one class: {len(shared_names):,} of {methods_by_name.ngroups:,}")

# %% [markdown]
# About one in five names is shared between classes. The table shows the most widely shared ones.

# %%
shared_names.sort_values("classes", ascending=False).head(5)

# %% [markdown]
# In Chart, the `equals(Object)` methods of 354 classes count as one method with 11,912 mutants. Code outside methods has no method name, so it forms one group per project.
#
# Major's target in `mutant_class.map`, e.g., `StaticBucketMap$KeySet@remove(java.lang.Object)`, names the class and the method signature, so we use it as the fixed key. `load_method_targets` gives the target of every mutant. The table shows the share of covered mutants whose values change.

# %%
method_targets = load_method_targets(mutants_all)
features_by_target = method_features(mutants_all.assign(methodTarget=method_targets), ["projectId", "methodTarget"])

changed = ~np.isclose(features_by_target[covered], shipped_features, rtol=0, atol=1e-9, equal_nan=True)
changed_share = pd.Series(changed.mean(axis=0), index=METHOD_FEATURES, name="share_changed")
changed_share["any"] = changed.any(axis=1).mean()
changed_share.to_frame()

# %% [markdown]
# With the fixed key, 46.8% of the covered mutants change in at least one of the eight columns, five of which are paper features.
#
# **Treatment:** the eight columns are recomputed with the fixed key in `4.0-db-feature-engineering`.

# %% [markdown]
# ## 4. The do-while double count

# %% [markdown]
# `astStmtContextBasic` lists the statements that enclose a mutant. The authors count nesting depths with the regular expression `IF|FOR|WHILE|DO` on this list, which also matches parts of names. The table lists the statement names.

# %%
statement_names = mutants["astStmtContextBasic"].str.split(";").explode()
statement_names.value_counts().rename("occurrences").to_frame()

# %% [markdown]
# `DO_WHILE_LOOP` matches twice, as `DO` and as `WHILE`. `nesting_depths` recounts the depths by whole statement names. **Check:** the shipped depths are too high by exactly the number of enclosing do-while loops.

# %%
recounted = nesting_depths(mutants["astStmtContextBasic"])
do_while_count = statement_names.eq("DO_WHILE_LOOP").groupby(level=0).sum()

assert (recounted["nestingIf"] == mutants["nestingIf"]).all()
assert (mutants["nestingLoop"] - recounted["nestingLoop"] == do_while_count).all()
assert (mutants["nestingTotal"] - recounted["nestingTotal"] == do_while_count).all()

wrong_depth = recounted["nestingLoop"] != mutants["nestingLoop"]

print(f"Mutants inside a do-while loop: {(do_while_count > 0).sum():,}")
print(f"Mutants with a wrong nestingLoop and nestingTotal: {wrong_depth.sum():,}")

# %% [markdown]
# `nestingLoop` and `nestingTotal` are wrong for 826 mutants. The method's maximum depth and the nesting ratios are computed from these depths, so they inherit the error.
#
# **Treatment:** the depths are recounted, and the method-level columns recomputed, in `4.0-db-feature-engineering`.

# %% [markdown]
# ## 5. Identical feature vectors

# %% [markdown]
# Two mutants of a class with the same feature vector get the same prediction, so no model can order them. `tied_mutants` flags such ties, and those that mix different TCAP values.

# %%
ties_f0 = tied_mutants(mutants[KAUFMAN_FEATURES], mutants)

print(f"Mutants that share their feature vector with another mutant of the same class: {ties_f0['tied'].mean():.1%}")
print(f"Mutants in ties with different TCAP values: {ties_f0['tied_with_mixed_labels'].mean():.1%}")

# %% [markdown]
# A third of the mutants are tied, and the 12% in ties with different labels limit how well any model on F0 can rank them. The table shows their most common operators.

# %%
tied_operators = mutants.loc[ties_f0["tied"], "mutationOperator"].value_counts().rename("mutants in ties")
tied_operators.head(5).to_frame()

# %% [markdown]
# More than half are literal replacements (`LVR`): `128` may become `0` in one mutant and `-128` in another, but the operator records both as `INT_LITERAL:INT_LITERAL`. Major's log records the actual replacement.
#
# **Treatment:** keep all tied mutants, as a deployed model must rank them too.

# %% [markdown]
# ## Summary

# %% [markdown]
# - Node types are missing only for statement deletions, and become `"Unknown"`.
# - `lineRatio` is undefined only for the 4,917 mutants (2.7%) of single-line methods, and is imputed where required.
# - The extreme nesting counts, up to 37, come from real `else if` chains, so all values are kept.
# - The authors' method key merges same-named methods across classes, which affects 46.8% of the covered mutants.
# - The do-while double count makes `nestingLoop` and `nestingTotal` wrong for 826 mutants.
# - On F0, 32.2% of the mutants are tied, and 12.4% are in ties with different labels, which no model can rank.
