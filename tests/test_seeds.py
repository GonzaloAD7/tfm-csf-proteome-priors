"""Tests for deterministic seeding utilities."""

from __future__ import annotations

import os
import random

import numpy as np
import torch

from tfm.utils.seeds import set_all_seeds


def test_set_all_seeds_reproduces_numpy_torch_and_random() -> None:
    """Identical seeds should reproduce random draws across libraries."""
    seed = 123

    set_all_seeds(seed)
    first_random = random.random()
    first_numpy = np.random.rand(5)
    first_torch = torch.rand(5)

    set_all_seeds(seed)
    second_random = random.random()
    second_numpy = np.random.rand(5)
    second_torch = torch.rand(5)

    assert os.environ["PYTHONHASHSEED"] == str(seed)
    assert first_random == second_random
    np.testing.assert_allclose(first_numpy, second_numpy)
    assert torch.equal(first_torch, second_torch)
    assert torch.are_deterministic_algorithms_enabled()
