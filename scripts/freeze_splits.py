"""write the frozen split id lists + content hashes to data/splits/ (cite these in the paper)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_fover.data import freeze_splits  # noqa: E402

if __name__ == "__main__":
    print(json.dumps(freeze_splits(), indent=1))
