import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TINY = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="session")
def tiny():
    from adaptive_fover.models import load_model_and_tokenizer
    return load_model_and_tokenizer(TINY, "auto", "float32")
