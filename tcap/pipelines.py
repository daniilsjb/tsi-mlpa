"""The preprocessing that turns the features into inputs for the models."""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from tcap.dataset import STATIC_BINARY, STATIC_CATEGORICAL
from tcap.features import NEW_CATEGORICAL

# The node type columns, whose missing values the authors fill with "Unknown".
NODE_TYPES = ["nodeTypeBasic", "nodeTypeDetailed"]

# Every categorical feature, of Kaufman et al. (2022) and new.
CATEGORICAL_FEATURES = STATIC_CATEGORICAL + NEW_CATEGORICAL

# The skewed count features, which `one_hot_preprocessor` can log-transform.
COUNT_FEATURES = [
    "nestingTotal",
    "nestingLoop",
    "nestingIf",
    "maxNestingInSameMethod",
    "astDepth",
    "mutantsOnLine",
    "mutantsOnExpression",
    "numParameters",
    "numMutantsInSameMethod",
    "methodLineSpan",
    "expressionLength",
]

# Categories with fewer training mutants than this are merged into one.
MIN_CATEGORY_SIZE = 10


def paper_preprocessor() -> ColumnTransformer:
    """The preprocessing of Kaufman et al. (2022) for their 24 features, in their column order."""
    unscaled = ["nestingRatioLoop", "nestingRatioIf", "nestingRatioTotal", *STATIC_BINARY]
    nesting_counts = ["nestingIf", "nestingLoop", "nestingTotal", "maxNestingInSameMethod"]
    other_categorical = [column for column in STATIC_CATEGORICAL if column not in NODE_TYPES]

    line_ratio_steps = make_pipeline(
        SimpleImputer(strategy="mean"),
        StandardScaler(),
    )
    node_type_steps = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Unknown"),
        OneHotEncoder(handle_unknown="ignore"),
    )

    return ColumnTransformer(
        [
            ("line_ratio", line_ratio_steps, ["lineRatio"]),
            ("nesting_counts", StandardScaler(), nesting_counts),
            ("unscaled", "passthrough", unscaled),
            ("node_types", node_type_steps, NODE_TYPES),
            ("other_categorical", OneHotEncoder(handle_unknown="ignore"), other_categorical),
        ],
        sparse_threshold=1.0,
    )


def baseline_pipeline() -> Pipeline:
    """The model of Kaufman et al. (2022): ridge regression with their preprocessing."""
    return make_pipeline(paper_preprocessor(), Ridge(alpha=1.0, solver="sparse_cg"))


def one_hot_preprocessor(columns: list[str], log_counts: bool = False) -> ColumnTransformer:
    """One-hot encoding with rare categories merged, and standardized numeric features."""
    categorical = [column for column in columns if column in CATEGORICAL_FEATURES]
    numeric = [column for column in columns if column not in CATEGORICAL_FEATURES]
    counts = [column for column in numeric if column in COUNT_FEATURES] if log_counts else []
    other_numeric = [column for column in numeric if column not in counts]

    count_steps = make_pipeline(FunctionTransformer(np.log1p), StandardScaler())
    numeric_steps = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler())
    categorical_steps = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Unknown"),
        OneHotEncoder(min_frequency=MIN_CATEGORY_SIZE, handle_unknown="infrequent_if_exist"),
    )

    return ColumnTransformer(
        [
            ("counts", count_steps, counts),
            ("numeric", numeric_steps, other_numeric),
            ("categorical", categorical_steps, categorical),
        ],
        sparse_threshold=1.0,
    )


class RareCategoryMerger(TransformerMixin, BaseEstimator):
    """Merge rare and unseen categories into one, and return pandas categoricals with a fixed category list."""

    def fit(self, X: pd.DataFrame, y=None):
        self.categories_ = {}
        for column in X.columns:
            counts = X[column].fillna("Unknown").value_counts()
            frequent = counts.index[counts >= MIN_CATEGORY_SIZE]
            self.categories_[column] = sorted(frequent) + ["(rare)"]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        merged = pd.DataFrame(index=X.index)
        for column, categories in self.categories_.items():
            values = X[column].fillna("Unknown")
            values = values.where(values.isin(categories), "(rare)")
            merged[column] = pd.Categorical(values, categories=categories)
        return merged

    def get_feature_names_out(self, input_features=None):
        return np.array(list(self.categories_))


def native_preprocessor(columns: list[str]) -> ColumnTransformer:
    """Categorical features as pandas categoricals with rare categories merged, and numeric features unchanged."""
    categorical = [column for column in columns if column in CATEGORICAL_FEATURES]
    numeric = [column for column in columns if column not in CATEGORICAL_FEATURES]

    transformer = ColumnTransformer(
        [("categorical", RareCategoryMerger(), categorical), ("numeric", "passthrough", numeric)],
        verbose_feature_names_out=False,
    )

    return transformer.set_output(transform="pandas")
