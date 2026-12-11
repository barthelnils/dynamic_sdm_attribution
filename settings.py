"""Model settings and search grids for the Lower Saxony analysis."""
import json
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent / "config"
with (CONFIG_DIR / "selected_models.json").open(encoding="utf-8") as handle:
    SELECTED = json.load(handle)

TUNING_EPOCHS = 50
TUNING_PATIENCE = 5
MAX_EPOCHS = 500
PATIENCE = 10
SEED = 42
