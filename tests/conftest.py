import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explainability import load_model, load_segmented  # noqa: E402


@pytest.fixture(scope="session")
def model():
    return load_model()


@pytest.fixture(scope="session")
def customers(model):
    return load_segmented(*model)
