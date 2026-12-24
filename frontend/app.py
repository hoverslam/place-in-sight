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
MAX_UPLOAD_MB = 20
MAX_MEGAPIXELS = 50

model: GeoModel = GeoCLIPCluster()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error=f"the file is larger than {MAX_UPLOAD_MB} MB"), 413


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
    too_many_pixels = jsonify(error=f"the image is larger than {MAX_MEGAPIXELS} megapixels")
    try:
        # open() only reads the header, so the size is known before the pixels are decoded.
        with Image.open(upload.stream) as img:
            if img.width * img.height > MAX_MEGAPIXELS * 1_000_000:
                return too_many_pixels, 400
            image = np.asarray(img.convert("RGB"))
    except Image.DecompressionBombError:  # Pillow's own limit, hit by open() on huge images
        return too_many_pixels, 400
    except OSError:  # not an image Pillow can read
        return jsonify(error="could not read that file as an image"), 400
    return jsonify(predictions=[asdict(p) for p in model.predict(image, top_k)])


if __name__ == "__main__":
    app.run(port=5000)
