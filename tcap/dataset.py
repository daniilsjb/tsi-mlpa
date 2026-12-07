"""Constants and utilities related to the artifact of Kaufman et al. (2022)."""

from pathlib import Path

import pandas as pd

from tcap.config import RAW_DATA_DIR

# The columns that identify a mutant and its place in the code.
IDENTIFIERS = [
    "projectId",
    "bugId",
    "compositeId",
    "mutantId",
    "className",
    "methodName",
    "lineNumber",
]

# The categorical features of Kaufman et al. (2022), including the mutation operator.
STATIC_CATEGORICAL = [
    "mutationOperatorGroup",
    "mutationOperator",
    "nodeTypeBasic",
    "nodeTypeDetailed",
    "nodeContextBasic",
    "astContextBasic",
    "astContextDetailed",
    "astStmtContextBasic",
    "astStmtContextDetailed",
    "parentContextBasic",
    "parentContextDetailed",
    "parentStmtContextBasic",
    "parentStmtContextDetailed",
]

# The binary features of Kaufman et al. (2022).
STATIC_BINARY = [
    "hasLiteralChild",
    "hasVariableChild",
    "hasOperatorChild",
]

# The numeric features of Kaufman et al. (2022).
STATIC_NUMERIC = [
    "nestingTotal",
    "nestingLoop",
    "nestingIf",
    "maxNestingInSameMethod",
    "nestingRatioTotal",
    "nestingRatioLoop",
    "nestingRatioIf",
    "lineRatio",
]

# Static method-level columns that Kaufman et al. (2022) left out of their model.
STATIC_METHOD_LEVEL = [
    "numMutantsInSameMethod",
    "minLineNumberInSameMethod",
    "maxLineNumberInSameMethod",
]

# The columns that come from running the tests, so a static model cannot use them.
DYNAMIC = [
    "isCovered",
    "coveringTests",
    "isKilled",
    "killingTests",
    "isTrivial",
    "trivialityScore",
    "trivialityTests",
    "isDominator",
    "dominatorStrength",
    "isFaultCoupled",
    "isUnproductive",
    "expKilledDomNodes",
]

# The label: the test completeness advancement probability (TCAP) of each mutant.
TARGET = "pKillsDom"

# The 24 features of the model of Kaufman et al. (2022).
KAUFMAN_FEATURES = STATIC_CATEGORICAL + STATIC_BINARY + STATIC_NUMERIC

# Every column that may serve as a feature.
STATIC = KAUFMAN_FEATURES + STATIC_METHOD_LEVEL


def project_dirs() -> list[Path]:
    """The folder of each project's files, ordered by project names."""
    return [path.parent for path in sorted(RAW_DATA_DIR.glob("*/*/customized-mutants.csv"))]


def load_mutants() -> pd.DataFrame:
    """The main table of all generated mutants of all projects."""
    paths = [project_dir / "customized-mutants.csv" for project_dir in project_dirs()]

    columns = pd.read_csv(paths[0], nrows=0).columns
    columns = [column for column in columns if column != "testSignature"]

    tables = [pd.read_csv(path, usecols=columns, engine="pyarrow") for path in paths]
    return pd.concat(tables, ignore_index=True)


def load_covered_mutants() -> pd.DataFrame:
    """The main table of the mutants covered by at least one test."""
    mutants = load_mutants()
    return mutants[mutants["isCovered"] == 1].reset_index(drop=True)


def load_targets() -> pd.DataFrame:
    """Every mutant's target in the mutation tool Major, e.g., `Outer$Inner@method(int)`, and its top-level class."""
    tables = []

    for project_dir in project_dirs():
        table = pd.read_csv(project_dir / "mutant_class.map", sep=":")
        tables.append(table.assign(projectId=project_dir.parent.name))

    targets = pd.concat(tables, ignore_index=True).rename(columns={"Mutant": "mutantId", "Target": "target"})

    # As in the main table, inner classes count as part of their top-level class.
    targets["className"] = targets["target"].str.replace(r"[$@].*", "", regex=True)
    return targets


def load_method_targets(mutants: pd.DataFrame) -> pd.Series:
    """The target of every mutant in Major, e.g., `Outer$Inner@method(int)`, aligned with the mutants."""
    targets = load_targets()[["projectId", "mutantId", "target"]]

    aligned = mutants[["projectId", "mutantId"]].merge(targets, on=["projectId", "mutantId"], how="left")
    return aligned["target"].set_axis(mutants.index)


def load_mutation_log() -> pd.DataFrame:
    """Major's log of every mutant, with its change split into the original and the replacement source text."""
    fields = ["mutantId", "operatorGroup", "fromOperator", "toOperator", "target", "line", "change"]
    tables = []

    for project_dir in project_dirs():
        # The change is the last of seven colon-separated fields, and may itself contain colons.
        lines = (project_dir / "mutants.log").read_text(encoding="utf-8").splitlines()
        table = pd.DataFrame([line.split(":", 6) for line in lines], columns=fields)
        tables.append(table.assign(projectId=project_dir.parent.name))

    log = pd.concat(tables, ignore_index=True).astype({"mutantId": int, "line": int})
    log[["original", "replacement"]] = log["change"].str.split(" |==> ", n=1, regex=False, expand=True)
    return log


def load_kill_map() -> pd.DataFrame:
    """One row per detection: a test, the mutant it detects, and the mutant's project and class."""
    tables = []

    for project_dir in project_dirs():
        table = pd.read_csv(project_dir / "killMap.csv", usecols=["TestNo", "MutantNo"], engine="pyarrow")
        tables.append(table.assign(projectId=project_dir.parent.name))

    kills = pd.concat(tables, ignore_index=True).rename(columns={"TestNo": "test", "MutantNo": "mutantId"})

    targets = load_targets()
    classes = targets[["projectId", "mutantId", "className"]]

    return kills.merge(classes, on=["projectId", "mutantId"])


def load_shipped_predictions(mutants: pd.DataFrame, feature_set: str) -> pd.Series:
    """The artifact's held-out ridge predictions for "all_features" or "few_features", aligned with the mutants."""
    path = RAW_DATA_DIR / f"predictions-linear-{feature_set}-project_only.csv.gz"
    shipped = pd.read_csv(path, usecols=["projectId", "mutantId", "predictedProbKillsDom"])

    aligned = mutants[["projectId", "mutantId"]].merge(shipped, on=["projectId", "mutantId"], how="left")
    return aligned["predictedProbKillsDom"].set_axis(mutants.index)
