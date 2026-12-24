# Place In Sight

Find where a photo was taken. Drop an image into the web app and it shows its best
guesses on a map, each with a confidence score.

![Place In Sight: a photo from Madrid with its five guesses listed and drawn on the map](assets/screenshot.png)

## Live demo

Try it at **https://place-in-sight-latest.onrender.com/**

The demo runs on Render's free tier, a small instance with a tenth of a CPU and 512 MB of
RAM, so expect:

- **about 1 minute to start** when it has been idle (free instances sleep after 15 minutes
  without visitors)
- **about 20 seconds per photo**, because of the small CPU
- **somewhat worse results than running it locally.** The original GeoCLIP model needs
  about 3.3 GB of RAM, so the demo runs a compressed version small enough to fit.

## How it works

Place In Sight is built on [GeoCLIP](https://github.com/VicenteVivan/geo-clip), a model
that scores a photo against a gallery of 100,000 GPS locations around the world. Its raw
output is a long list of points with tiny, near-identical probabilities, which is hard to
act on. Place In Sight groups nearby points into areas with a 50 km radius and adds up
their probabilities. Each guess is one such area, and its confidence is the model's
probability that the photo was taken within 50 km of it. Guesses are distinct places at
least 50 km apart, sorted most confident first.

## Running the app

Requires Python 3.14, [uv](https://docs.astral.sh/uv/) and about 4 GB of RAM.

```bash
uv sync                    # install dependencies
uv run frontend/app.py     # start the app
```

Open http://localhost:5000 and drop a photo onto the page, or click to choose one. The
first start sets up the model and takes a few minutes; later starts take a few seconds.

In the app you can:

- set how many guesses to show (1–100)
- see each guess as a circle on the map, sized by confidence, with the best one in red
- open any guess in Google Maps

### With Docker

```bash
docker build -t place-in-sight .
docker run -p 5000:5000 place-in-sight
```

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

`top_k` defaults to 5 and must be between 1 and 100. Images can be up to 20 MB and
50 megapixels.

## Project layout

```text
src/place_in_sight/
  geo.py                     # great-circle distance and coordinate helpers
  models/
    base.py                  # GeoModel interface and GeoPrediction result
    geoclip_cluster.py       # GeoCLIP with 50 km clustering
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
