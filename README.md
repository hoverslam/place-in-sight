# Place In Sight

Find where a photo was taken. Drop an image into the web app and it shows its best
guesses on a map, each with a confidence score.

## How it works

Place In Sight is built on [GeoCLIP](https://github.com/VicenteVivan/geo-clip), a model
that scores a photo against a gallery of 100,000 GPS locations around the world. Its raw
output is a long list of points with tiny, near-identical probabilities, which is hard to
act on. Place In Sight groups nearby points into areas with a 100 km radius and adds up
their probabilities. Each guess is one such area, and its confidence is the model's
probability that the photo was taken within 100 km of it. Guesses are distinct places at
least 100 km apart, sorted most confident first.

## Running the app

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                 # install dependencies
uv run scripts/export_geoclip_onnx.py   # once: export the model to artifacts/
uv run frontend/app.py                  # start the app
```

Open http://localhost:5000 and drop a photo onto the page, or click to choose one.

The app runs GeoCLIP with onnxruntime on the CPU, without torch, so it fits on a small
server (about 500 MB of memory). The export downloads the original GeoCLIP weights (about
1.7 GB) and writes a compressed copy (about 380 MB): CLIP's image encoder with 8-bit
weights, and the gallery's location embeddings, precomputed once. On the photos in `data/`
it gives the same top guess as the original model, with confidences within a few percent;
`uv run scripts/compare_models.py` checks this.

In the app you can:

- set how many guesses to show (1–100)
- see each guess as a circle on the map, sized by confidence, with the best one in red
- open any guess in Google Maps

## API

The app exposes one endpoint:

```bash
curl -F image=@photo.jpg -F top_k=3 http://localhost:5000/predict
```

```json
{
  "predictions": [
    {"lat": 40.7521, "lon": -73.9775, "confidence": 0.44},
    {"lat": 41.8824, "lon": -87.6280, "confidence": 0.16},
    {"lat": 37.7934, "lon": -122.3969, "confidence": 0.13}
  ]
}
```

`top_k` defaults to 5 and must be between 1 and 100.

## Project layout

```text
src/place_in_sight/
  geo.py                     # great-circle distance and coordinate helpers
  models/
    base.py                  # GeoModel interface and GeoPrediction result
    clustering.py            # 100 km clustering of gallery probabilities
    geoclip_cluster.py       # original GeoCLIP (torch)
    geoclip_onnx.py          # GeoCLIP exported to ONNX, used by the app
scripts/
  export_geoclip_onnx.py     # writes the ONNX model files to artifacts/
  compare_models.py          # checks the ONNX model against the original
frontend/
  app.py                     # Flask server
  index.html                 # upload page and map
```

New models implement `GeoModel.predict(image, top_k)` and can be swapped into the app in
`frontend/app.py`.

## Development

```bash
uv run ruff check .          # lint
uv run ruff format .         # format
uv run mypy                  # type-check
```

## License

[MIT](LICENSE)
