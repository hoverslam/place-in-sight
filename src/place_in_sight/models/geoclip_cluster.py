"""GeoCLIP with clustering: the most confident clusters of gallery points are the predictions.

GeoCLIP assigns a probability to every point of its 100k-location gallery. Grouping those
points into areas of `radius_km` and summing their probabilities gives, per area, the
model's probability that the photo was taken within `radius_km` of that area's location.
"""

import heapq

import numpy as np
import torch
from geoclip import GeoCLIP
from numpy.typing import NDArray
from PIL import Image

from place_in_sight.geo import EARTH_RADIUS_KM, FloatArray, unit_vectors
from place_in_sight.models.base import GeoModel, GeoPrediction


class GeoCLIPCluster(GeoModel):
    """Confidence = model probability that the photo was taken within `radius_km`."""

    def __init__(self, radius_km: float = 100, device: str | None = None) -> None:
        self.radius_km = radius_km
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GeoCLIP().to(self.device).eval()

    def predict(self, image: NDArray[np.uint8], top_k: int = 1) -> list[GeoPrediction]:
        """The `top_k` most confident clusters. They are distinct places, at least
        `radius_km` apart, and `top_k` does not change their confidences."""
        coords, probs = self._distribution(image)
        return _find_clusters(coords, probs, self.radius_km, top_k)

    @torch.no_grad()
    def _distribution(self, image: NDArray[np.uint8]) -> tuple[FloatArray, FloatArray]:
        """All gallery points and their probabilities, sorted highest first."""
        pil = Image.fromarray(image).convert("RGB")
        x = self.model.image_encoder.preprocess_image(pil).to(self.device)
        gallery = self.model.gps_gallery
        probs = self.model(x, gallery).softmax(dim=-1)[0]
        order = torch.argsort(probs, descending=True)
        return (
            gallery[order].cpu().numpy().astype(np.float64),
            probs[order].cpu().numpy().astype(np.float64),
        )


def _find_clusters(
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
