# Static Prioritization of Mutants in Mutation Testing

This repository contains a study on static prioritization of mutants in mutation testing, building on the research of
[Kaufman et al. (2022)](https://doi.org/10.1145/3510003.3510187). This work was performed in the scope of a course in
Machine Learning and Predictive Analytics of the master's program in Data Analytics and Artificial Intelligence at
Transport and Telecommunication Institute.

## Summary

Mutation testing introduces small artificial faults into a program, called *mutants*, and checks whether the tests
detect them. Kaufman et al. (2022) proposed to rank mutants by their *test completeness advancement probability* (TCAP).
As measuring TCAP requires running every test, they predicted it from 24 static features with ridge regression. This
study asks whether new features and non-linear algorithms predict TCAP better, and which features matter most.

- **Prediction.** LightGBM on 48 static features ranks mutants better than the authors' model in 72% of the Java
  classes, a consistent but modest gain. The new features help mainly in combination with the non-linear algorithm.
- **Interpretation.** The mutation operator is the strongest predictor, followed by the enclosing method. A
  method's role, such as `equals` or a constructor, informs the model more than the mutant's position in the code.

## Notebooks

The notebooks in `notebooks/` build on each other and are meant to be read in order. Each one answers a few questions
and ends with a summary of its findings.

| Notebook                       | Questions                                                                    |
| ------------------------------ | ---------------------------------------------------------------------------- |
| `1.0-db-dataset-and-target`    | What does the dataset contain, what is the label, and how to score models?   |
| `2.0-db-data-quality`          | Which data quality problems do the features have, and how to treat them?     |
| `3.0-db-baseline-and-protocol` | Does the rebuilt baseline match the authors', and how to compare models?     |
| `4.0-db-feature-engineering`   | Do features interact, which new features could help, do bug fixes help?      |
| `5.0-db-model-comparison`      | Which algorithm is best, why, how it compares to the paper, what it learned? |

Each `.ipynb` is paired with a percent-format `.py` script by [Jupytext](https://jupytext.readthedocs.io/), which is
easier to read, diff, and edit directly.

## Running Locally

### Prerequisites

To run the notebooks, you need:

- Python 3.14 or later (e.g., from [python.org](https://www.python.org/downloads/)).
- The artifact of Kaufman et al. (2022) from [figshare](https://doi.org/10.6084/m9.figshare.19074428.v3) (2.8 GB).

### Getting the Data

Download the artifact and extract it into `data/raw/kaufman2022/`. The archive holds one folder, `artifact/`, with the
data, the authors' code, and a 2.7 GB Docker image (not used here). From the repository root:

```shell
curl -L -o artifact.tar.gz https://ndownloader.figshare.com/files/34037084
tar -xzf artifact.tar.gz --exclude="*/docker_image.tar.gz"
mv artifact data/raw/kaufman2022
```

On Windows, run these commands in Git Bash, or in PowerShell with `curl.exe` in place of `curl`. Afterwards, this file
must exist: `data/raw/kaufman2022/data/Chart/1f/customized-mutants.csv`. The notebooks only read from `data/raw/` and
never modify it.

### Installing Dependencies

First, create and activate a virtual environment:

```shell
python -m venv .venv
source .venv/bin/activate      # Linux and macOS
.venv\Scripts\activate         # Windows
```

You may then install the shared `tcap` package together with the pinned dependencies:

```shell
pip install -e .
```

### Downloading the Cached Results (Optional)

Training every model from scratch takes about 90 CPU-hours, mostly for CatBoost and the random forest, with the folds of
each project trained in parallel on all CPU cores. To skip the training, download `models.zip` from the [latest
release](https://github.com/daniilsjb/tsi-mlpa/releases/latest) and extract it into the repository root, so that
`models/evaluation/` and `models/reproduction/` exist:

```shell
curl -L -o models.zip https://github.com/daniilsjb/tsi-mlpa/releases/latest/download/models.zip
python -m zipfile -e models.zip .
```

The archive holds the held-out predictions and timings of every model run, as written by the notebooks. With it, the
notebooks read the stored predictions instead of training; on a 12-core machine, all five ran in about 10 minutes. To
check that a cached result matches the code, delete its file and run the notebook again: it is then recomputed.

### Running

Start Jupyter and run the notebooks in order, as each may use the outputs of the ones before it:

```shell
jupyter notebook notebooks/
```

Alternatively, execute all notebooks without opening them:

```shell
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

Each model run is cached in `models/`; delete its file to recompute it, e.g., after changing the code.

### Editing

Edit the `.py` file of a notebook, then update its `.ipynb` while keeping the existing outputs:

```shell
jupytext --sync notebooks/*.py
```

Format and lint the code with Ruff:

```shell
ruff format && ruff check
```

## Project Organization

This repository adapts the recommended [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) project layout:

```txt
├── data
│   ├── processed      <- Data that one notebook writes for the next.
│   └── raw            <- The artifact of Kaufman et al. (2022), downloaded separately.
├── models             <- Cached predictions and timings of every model run.
├── notebooks          <- Jupyter notebooks, each paired with a percent-format script.
├── tcap               <- Code shared by the notebooks.
│   ├── config.py      <- Configuration shared by all notebooks.
│   ├── dataset.py     <- Access to the artifact of Kaufman et al. (2022).
│   ├── evaluation.py  <- The evaluation protocol.
│   ├── features.py    <- Feature engineering.
│   ├── pipelines.py   <- Preprocessing of the features for the models.
│   └── plots.py       <- The style of figures and tables.
├── LICENSE
├── pyproject.toml     <- Project metadata, pinned dependencies, and tool configuration.
└── README.md
```

## License

[MIT](LICENSE). The artifact of Kaufman et al. (2022) is distributed separately under its own license.
