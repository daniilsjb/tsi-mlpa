"""Feature engineering on the static features of the mutants."""

import pandas as pd

from tcap.dataset import KAUFMAN_FEATURES, TARGET

# The nesting depths of a mutant, counted from the statements that enclose it.
NESTING_FEATURES = ["nestingTotal", "nestingLoop", "nestingIf"]

# The statement names that count as loops in the nesting depths.
LOOP_STATEMENTS = ["FOR_LOOP", "ENHANCED_FOR_LOOP", "WHILE_LOOP", "DO_WHILE_LOOP"]

# The static features that depend on the method containing a mutant.
METHOD_FEATURES = [
    "numMutantsInSameMethod",
    "minLineNumberInSameMethod",
    "maxLineNumberInSameMethod",
    "maxNestingInSameMethod",
    "nestingRatioTotal",
    "nestingRatioLoop",
    "nestingRatioIf",
    "lineRatio",
]

# New features that summarize the path from the mutated node up to the root of the syntax tree.
PATH_FEATURES = [
    "astDepth",
    "inIfCondition",
    "inLoopCondition",
    "inReturn",
    "inThrow",
    "inCatch",
    "inNewClass",
    "astPrefix2",
]

# New features on the other mutants of the same line or expression.
SIBLING_FEATURES = [
    "mutantsOnLine",
    "mutantsOnExpression",
    "operatorsOnLine",
    "lineHasLiteral",
    "lineHasStatementDeletion",
]

# New features on the method that contains a mutant.
METHOD_FAMILY_FEATURES = [
    "methodName",
    "methodKind",
    "numParameters",
    "numMutantsInSameMethod",
    "methodLineSpan",
    "singleLineMethod",
    "inInnerClass",
]

# New features on the source text that a mutant changes.
TEXT_FEATURES = [
    "literalReplacement",
    "expressionLength",
    "involvesNull",
    "involvesCall",
]

# The four families of new features, by the part of the code they describe.
NEW_FEATURE_FAMILIES = {
    "Path summary": PATH_FEATURES,
    "Sibling mutants": SIBLING_FEATURES,
    "Enclosing method": METHOD_FAMILY_FEATURES,
    "Changed source text": TEXT_FEATURES,
}

# The 24 new features.
NEW_FEATURES = PATH_FEATURES + SIBLING_FEATURES + METHOD_FAMILY_FEATURES + TEXT_FEATURES

# The new features that are categorical.
NEW_CATEGORICAL = ["astPrefix2", "methodName", "methodKind", "literalReplacement"]

# The extended feature set: the 24 features of Kaufman et al. (2022), then the 24 new features.
F2_FEATURES = KAUFMAN_FEATURES + NEW_FEATURES


def nesting_depths(statement_paths: pd.Series) -> pd.DataFrame:
    """The three nesting depths, recounted from the statement paths by whole names, so a do-while loop counts once."""
    statement_names = statement_paths.str.split(";").explode()
    if_count = statement_names.eq("IF").groupby(level=0).sum()
    loop_count = statement_names.isin(LOOP_STATEMENTS).groupby(level=0).sum()

    depths = pd.DataFrame(index=statement_paths.index)
    depths["nestingTotal"] = 1 + if_count + loop_count
    depths["nestingLoop"] = 1 + loop_count
    depths["nestingIf"] = 1 + if_count

    return depths


def method_features(data: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    """The eight method-level features, recomputed with the mutants grouped by the given method key."""
    methods = data.groupby(key, dropna=False)

    features = pd.DataFrame(index=data.index)
    features["numMutantsInSameMethod"] = methods["mutantId"].transform("size")
    features["minLineNumberInSameMethod"] = methods["lineNumber"].transform("min")
    features["maxLineNumberInSameMethod"] = methods["lineNumber"].transform("max")
    features["maxNestingInSameMethod"] = methods["nestingTotal"].transform("max")

    features["nestingRatioTotal"] = data["nestingTotal"] / features["maxNestingInSameMethod"]
    features["nestingRatioLoop"] = data["nestingLoop"] / features["maxNestingInSameMethod"]
    features["nestingRatioIf"] = data["nestingIf"] / features["maxNestingInSameMethod"]

    line_span = features["maxLineNumberInSameMethod"] - features["minLineNumberInSameMethod"]
    features["lineRatio"] = (data["lineNumber"] - features["minLineNumberInSameMethod"]) / line_span

    return features


def tied_mutants(features: pd.DataFrame, mutants: pd.DataFrame) -> pd.DataFrame:
    """Flags for the mutants with the same features as another of their class, and for such ties with differing TCAP."""
    keys = pd.concat([mutants[["projectId", "className"]], features], axis=1)
    tied = keys.duplicated(keep=False)

    tied_group = keys.groupby(list(keys.columns), dropna=False).ngroup()
    tied_with_mixed_labels = mutants[TARGET].groupby(tied_group).transform("nunique") > 1

    return pd.DataFrame({"tied": tied, "tied_with_mixed_labels": tied_with_mixed_labels})
