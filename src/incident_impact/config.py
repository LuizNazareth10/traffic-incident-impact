import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

# Raw and silver files take several gigabytes, so they stay out of the repository.
LAKE = Path(os.environ.get("INCIDENT_LAKE", ROOT / "lake"))
BRONZE = LAKE / "bronze"
SILVER = LAKE / "silver"
RUNS = LAKE / "ml"
