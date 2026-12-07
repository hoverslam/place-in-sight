"""Turn a probability distribution over gallery points into a few distinct, confident places."""

import heapq

import numpy as np

from place_in_sight.geo import EARTH_RADIUS_KM, FloatArray, unit_vectors
from place_in_sight.models.base import GeoPrediction


def find_clusters(
    coords: FloatArray, probs: FloatArray, radius_km: float, n: int
) -> list[GeoPrediction]:
    """The `n` most confident clusters, most confident first.

    `coords`/`probs` must cover the whole gallery, sorted by probability (highest first).
    Clusters are built greedily: start at the strongest unassigned point and take every
    unassigned point within `radius_km` of it. Building stops once the unassigned
    probability left is too small for any further cluster to enter the top `n`.
    """
    xyz = unit_vectors(coords)
    cos_r = np.cos(radius_km / EARTH_RADIUS_KM)
    remaining = np.arange(len(coords))  # stays sorted, so remaining[0] is the strongest
    left = float(probs.sum())
    found: list[GeoPrediction] = []
    top_n: list[float] = []  # min-heap of the n largest confidences so far
    while len(remaining) and not (len(top_n) == n and left <= top_n[0]):
        seed = remaining[0]
        inside = xyz[remaining] @ xyz[seed] >= cos_r
        mass = float(probs[remaining[inside]].sum())
        found.append(GeoPrediction(float(coords[seed, 0]), float(coords[seed, 1]), mass))
        remaining = remaining[~inside]
        left -= mass
        if len(top_n) < n:
            heapq.heappush(top_n, mass)
        else:
            heapq.heappushpop(top_n, mass)
    return sorted(found, key=lambda p: -p.confidence)[:n]
