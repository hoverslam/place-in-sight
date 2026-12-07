#!/usr/bin/env bash
# Build the image and push it to GitHub's container registry.
#
#   ./deploy.sh
#
# Needs the exported model in artifacts/ (uv run scripts/export_geoclip_onnx.py) and
# `docker login ghcr.io`.
set -euo pipefail

IMAGE="${IMAGE:-ghcr.io/hoverslam/place-in-sight}"

cd "$(dirname "$0")"
for file in image_encoder.onnx image_encoder.onnx.data gallery.npz; do
  if [[ ! -f "artifacts/geoclip-onnx/$file" ]]; then
    echo "missing artifacts/geoclip-onnx/$file: run uv run scripts/export_geoclip_onnx.py" >&2
    exit 1
  fi
done

# Tag with the commit as well as latest, so each pushed version can be found again.
TAG="$(git rev-parse --short HEAD)"
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  TAG="$TAG-dirty-$(date +%Y%m%d-%H%M%S)"  # uncommitted changes: not what the commit holds
fi

docker build --platform linux/amd64 -t "$IMAGE:$TAG" -t "$IMAGE:latest" .
docker push "$IMAGE:$TAG"
docker push "$IMAGE:latest"
echo "pushed $IMAGE:$TAG and $IMAGE:latest"
