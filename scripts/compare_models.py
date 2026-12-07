"""Compare `GeoCLIPOnnx` against the original torch `GeoCLIPCluster` on the photos in data/.

    uv run scripts/compare_models.py [model_dir]   # default: artifacts/geoclip-onnx

The torch model's results are computed once and saved as reference.json in model_dir, so
later runs only need the ONNX model.
"""

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from place_in_sight.geo import distance_km
from place_in_sight.models import GeoModel, GeoPrediction
from place_in_sight.models.geoclip_onnx import GeoCLIPOnnx

ROOT = Path(__file__).parent.parent
TOP_K = 5
SAME_PLACE_KM = 1  # cluster seeds are gallery points, so a match is (nearly) exact


def load(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def run(model: GeoModel, photos: list[Path]) -> dict[str, list[GeoPrediction]]:
    results = {}
    start = time.perf_counter()
    for photo in photos:
        results[photo.name] = model.predict(load(photo), TOP_K)
    print(f"{type(model).__name__}: {(time.perf_counter() - start) / len(photos):.2f} s/photo")
    return results


def reference(model_dir: Path, photos: list[Path]) -> dict[str, list[GeoPrediction]]:
    path = model_dir / "reference.json"
    if not path.exists():
        from place_in_sight.models.geoclip_cluster import GeoCLIPCluster  # noqa: PLC0415

        results = run(GeoCLIPCluster(), photos)
        path.write_text(json.dumps({k: [asdict(p) for p in v] for k, v in results.items()}))
    saved = json.loads(path.read_text())
    return {k: [GeoPrediction(**p) for p in v] for k, v in saved.items()}


def same_place(a: GeoPrediction, b: GeoPrediction) -> bool:
    km = distance_km(np.array([a.lat, a.lon]), np.array([b.lat, b.lon]))[0]
    return bool(km < SAME_PLACE_KM)


def main() -> None:
    model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts" / "geoclip-onnx"
    photos = sorted((ROOT / "data").glob("*.webp"))
    ref = reference(model_dir, photos)
    new = run(GeoCLIPOnnx(model_dir), photos)

    top1_same = 0
    conf_diffs = []
    overlap = 0
    for name, expected in ref.items():
        got = new[name]
        if same_place(expected[0], got[0]):
            top1_same += 1
            conf_diffs.append(abs(expected[0].confidence - got[0].confidence))
        else:
            print(
                f"  top-1 differs for {name[:12]}: "
                f"{expected[0].lat:.3f},{expected[0].lon:.3f} ({expected[0].confidence:.2f}) vs "
                f"{got[0].lat:.3f},{got[0].lon:.3f} ({got[0].confidence:.2f})"
            )
        overlap += sum(any(same_place(e, g) for g in got) for e in expected)

    n = len(ref)
    print(f"photos: {n}")
    print(f"same top-1 place: {top1_same}/{n}")
    if conf_diffs:
        print(
            f"top-1 confidence diff: mean {np.mean(conf_diffs):.3f}, max {np.max(conf_diffs):.3f}"
        )
    print(f"top-{TOP_K} places shared: {overlap}/{n * TOP_K}")


if __name__ == "__main__":
    main()
