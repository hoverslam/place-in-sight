"""
Place In Sight web app: upload a photo, see where it was likely taken on a map.

Usage:
    uv run scripts/export_geoclip_onnx.py   # once: writes the model files to artifacts/
    uv run frontend/app.py                  # then open http://localhost:5000

Environment variables:
    PLACE_IN_SIGHT_MODEL_DIR   where the model files are read from (default: artifacts/)
    PLACE_IN_SIGHT_THREADS     onnxruntime threads (default 0: one per core)
"""

import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_file
from PIL import Image

from place_in_sight.models import GeoModel
from place_in_sight.models.geoclip_onnx import GeoCLIPOnnx

MAX_TOP_K = 100
# The page shrinks photos before uploading them; these limits guard the server's memory
# against large files sent to /predict directly.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 4_000_000
DEFAULT_MODEL_DIR = Path(__file__).parent.parent / "artifacts" / "geoclip-onnx"

model: GeoModel = GeoCLIPOnnx(
    Path(os.environ.get("PLACE_IN_SIGHT_MODEL_DIR", DEFAULT_MODEL_DIR)),
    threads=int(os.environ.get("PLACE_IN_SIGHT_THREADS", "0")),
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error=f"file too large (max {MAX_UPLOAD_BYTES // 2**20} MB)"), 413


@app.get("/")
def index():
    return send_file(Path(__file__).parent / "index.html")


@app.post("/predict")
def predict():
    upload = request.files.get("image")
    if upload is None:
        return jsonify(error="no image uploaded"), 400
    top_k = request.form.get("top_k", 5, type=int)
    if not 1 <= top_k <= MAX_TOP_K:
        return jsonify(error=f"top_k must be between 1 and {MAX_TOP_K}"), 400
    try:
        with Image.open(upload.stream) as img:  # reads only the header so far
            if img.width * img.height > MAX_PIXELS:
                return jsonify(
                    error=f"image too large (max {MAX_PIXELS / 1e6:.0f} megapixels)"
                ), 400
            image = np.asarray(img.convert("RGB"))
    except OSError:  # not an image Pillow can read
        return jsonify(error="could not read that file as an image"), 400
    return jsonify(predictions=[asdict(p) for p in model.predict(image, top_k)])


if __name__ == "__main__":
    app.run(port=5000)
