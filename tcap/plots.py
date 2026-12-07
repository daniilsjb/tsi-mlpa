"""The figure and table style shared by all notebooks."""

import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns


def set_style() -> None:
    """Use one style for every figure and table."""
    sns.set_theme(style="ticks", context="paper", palette="colorblind")
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.figsize": (6.3, 3.2),
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })

    pd.set_option("display.max_columns", 50)
    pd.set_option("display.float_format", "{:.3f}".format)
