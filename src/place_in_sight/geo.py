"""Geographic utilities for (lat, lon) coordinates in degrees."""

import numpy as np
from numpy.typing import NDArray

EARTH_RADIUS_KM = 6371.0

FloatArray = NDArray[np.float64]


def unit_vectors(coords: FloatArray) -> FloatArray:
    """(lat, lon) degrees, shape (n, 2) -> points on the unit sphere, shape (n, 3)."""
    lat, lon = np.radians(coords).T
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)


def distance_km(a: FloatArray, b: FloatArray) -> FloatArray:
    """Great-circle distance in km between matching (lat, lon) rows of `a` and `b`."""
    dot = np.sum(unit_vectors(np.atleast_2d(a)) * unit_vectors(np.atleast_2d(b)), axis=1)
    return EARTH_RADIUS_KM * np.arccos(np.clip(dot, -1.0, 1.0))
