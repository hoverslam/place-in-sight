"""Common interface for geolocation models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class GeoPrediction:
    lat: float
    lon: float
    confidence: float  # 0 = no idea, 1 = certain


class GeoModel(ABC):
    @abstractmethod
    def predict(self, image: NDArray[np.uint8], top_k: int = 1) -> list[GeoPrediction]:
        """Up to `top_k` guesses where `image` (height x width x 3, RGB, uint8) was taken.

        Sorted by confidence, most confident first.
        """
