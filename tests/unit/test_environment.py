"""Phase 1: the environment and the package skeleton must be importable."""

import importlib
import sys

import pytest

REQUIRED_LIBRARIES = [
    "numpy", "scipy", "pandas", "matplotlib", "sklearn", "wfdb",
    "streamlit", "plotly", "yaml", "psutil", "torch",
]

SUBPACKAGES = [
    "generator", "datasets", "preprocessing", "cycle_analysis", "phase", "features",
    "pipeline", "models", "training", "detection", "streaming", "alerts",
    "monitoring", "storage", "evaluation", "config", "utils",
]


def test_python_version():
    assert sys.version_info >= (3, 11)


@pytest.mark.parametrize("name", REQUIRED_LIBRARIES)
def test_library_importable(name):
    importlib.import_module(name)


def test_package_importable():
    import ecg_phase_ai

    assert ecg_phase_ai.__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_importable(name):
    importlib.import_module(f"ecg_phase_ai.{name}")


def test_cuda_query_works():
    """GPU is optional (SRS 2.2): the test only checks that the query itself works."""
    import torch

    assert isinstance(torch.cuda.is_available(), bool)
