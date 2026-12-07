"""GeoCLIP with clustering: the most confident clusters of gallery points are the predictions.

GeoCLIP assigns a probability to every point of its 100k-location gallery. Grouping those
points into areas of `radius_km` and summing their probabilities gives, per area, the
model's probability that the photo was taken within `radius_km` of that area's location.
"""

import numpy as np
import torch
from geoclip import GeoCLIP
from numpy.typing import NDArray
from PIL import Image

from place_in_sight.geo import FloatArray
from place_in_sight.models.base import GeoModel, GeoPrediction
from place_in_sight.models.clustering import find_clusters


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
        return find_clusters(coords, probs, self.radius_km, top_k)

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
