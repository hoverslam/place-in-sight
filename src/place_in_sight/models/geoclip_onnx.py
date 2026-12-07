"""GeoCLIP without torch: the same predictions as `GeoCLIPCluster`, run with onnxruntime.

Reads the files written by `scripts/export_geoclip_onnx.py`:

- `image_encoder.onnx` + `image_encoder.onnx.data`: CLIP's image encoder plus GeoCLIP's
  projection, with 8-bit weights. Maps a preprocessed photo to a unit-length 512-d embedding.
- `gallery.npz`: the 100k gallery coordinates, their unit-length location embeddings
  (8-bit; precomputed once, as they never change) and GeoCLIP's logit scale.

A gallery point's probability is the softmax over all points of
`logit_scale * (image embedding · location embedding)`, exactly as in GeoCLIP.
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from PIL import Image

from place_in_sight.geo import FloatArray
from place_in_sight.models.base import GeoModel, GeoPrediction
from place_in_sight.models.clustering import find_clusters

ENCODER_FILE = "image_encoder.onnx"
GALLERY_FILE = "gallery.npz"

# CLIP's preprocessing for openai/clip-vit-large-patch14.
INPUT_SIZE = 224
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

GALLERY_CHUNK = 10_000  # gallery rows widened to float32 at a time, to keep memory low


class GeoCLIPOnnx(GeoModel):
    """Confidence = model probability that the photo was taken within `radius_km`."""

    def __init__(self, model_dir: Path, radius_km: float = 100, threads: int = 0) -> None:
        """`threads` = 0 lets onnxruntime pick the number of threads."""
        self.radius_km = radius_km
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(model_dir / ENCODER_FILE), options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        with np.load(model_dir / GALLERY_FILE) as gallery:
            self.coords: FloatArray = gallery["coords"].astype(np.float64)
            # Location embeddings stored as int8 with one scale per row: row i is
            # embeddings[i] * scales[i]. Half the memory of float16, same predictions.
            self.embeddings: NDArray[np.int8] = gallery["embeddings"]
            self.scales: NDArray[np.float32] = gallery["scales"]
            self.logit_scale = float(gallery["logit_scale"])

    def predict(self, image: NDArray[np.uint8], top_k: int = 1) -> list[GeoPrediction]:
        """The `top_k` most confident clusters. They are distinct places, at least
        `radius_km` apart, and `top_k` does not change their confidences."""
        coords, probs = self._distribution(image)
        return find_clusters(coords, probs, self.radius_km, top_k)

    def _distribution(self, image: NDArray[np.uint8]) -> tuple[FloatArray, FloatArray]:
        """All gallery points and their probabilities, sorted highest first."""
        (embedding,) = self.session.run(None, {self.input_name: preprocess(image)})
        query = embedding[0].astype(np.float32)
        similarity = self.scales * np.concatenate(
            [
                self.embeddings[i : i + GALLERY_CHUNK].astype(np.float32) @ query
                for i in range(0, len(self.embeddings), GALLERY_CHUNK)
            ]
        )
        logits = self.logit_scale * similarity.astype(np.float64)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        order = np.argsort(-probs)
        return self.coords[order], probs[order]


def preprocess(image: NDArray[np.uint8]) -> NDArray[np.float32]:
    """RGB photo (height x width x 3) -> CLIP input (1 x 3 x 224 x 224): shortest side
    resized to 224 (bicubic), center crop, then normalized per channel."""
    pil = Image.fromarray(image).convert("RGB")
    width, height = pil.size
    short, long = min(width, height), max(width, height)
    long = int(INPUT_SIZE * long / short)
    size = (INPUT_SIZE, long) if width < height else (long, INPUT_SIZE)
    pil = pil.resize(size, Image.Resampling.BICUBIC)
    left = (pil.width - INPUT_SIZE) // 2
    top = (pil.height - INPUT_SIZE) // 2
    pil = pil.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE))
    pixels = (np.asarray(pil, dtype=np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32)
