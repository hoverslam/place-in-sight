"""
Place In Sight web app: upload a photo, see where it was likely taken on a map.

Usage:
    uv run frontend/app.py   # then open http://localhost:5000
"""

from dataclasses import asdict
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_file
from PIL import Image

from place_in_sight.models import GeoModel
from place_in_sight.models.geoclip_cluster import GeoCLIPCluster

MAX_TOP_K = 100

model: GeoModel = GeoCLIPCluster()

app = Flask(__name__)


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
        with Image.open(upload.stream) as img:
            image = np.asarray(img.convert("RGB"))
    except OSError:  # not an image Pillow can read
        return jsonify(error="could not read that file as an image"), 400
    return jsonify(predictions=[asdict(p) for p in model.predict(image, top_k)])


if __name__ == "__main__":
    app.run(port=5000)
