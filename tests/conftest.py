import numpy as np
import pytest


@pytest.fixture(autouse=True)
def fixed_seed():
    """Models sample from NumPy's global random state: make every test repeatable."""
    np.random.seed(0)
