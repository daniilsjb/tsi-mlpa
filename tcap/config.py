"""Common configuration shared by all notebooks."""

from pathlib import Path

# The root of the repository.
PROJECT_DIR = Path(__file__).resolve().parents[1]

# The artifact of Kaufman et al. (2022), extracted in its original layout.
RAW_DATA_DIR = PROJECT_DIR / "data" / "raw" / "kaufman2022" / "data"

# Data that one notebook writes for the next.
PROCESSED_DATA_DIR = PROJECT_DIR / "data" / "processed"

# Model outputs; deleting a file forces it to be recomputed.
MODELS_DIR = PROJECT_DIR / "models"

# A single random seed is used wherever randomness is involved.
SEED = 42
