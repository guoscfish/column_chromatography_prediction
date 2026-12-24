"""Shared QGeoGNN training and evaluation code."""
import sys

# On macOS, importing PyTorch first can initialize a conflicting OpenMP library.
if sys.platform == "darwin":
    import numpy  # noqa: F401
