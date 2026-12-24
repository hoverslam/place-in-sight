# Place In Sight web app: the full GeoCLIP model on the CPU.
#
#   docker build -t place-in-sight .
#   docker run -p 5000:5000 place-in-sight    # then open http://localhost:5000
#
# Everything is in the image, model weights included: the container downloads nothing.
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.14 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/opt/huggingface \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies before the code, so a code change neither reinstalls them nor downloads the
# weights again.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# The CLIP image encoder comes from Hugging Face; GeoCLIP's own weights ship
# with the geoclip package.
RUN python -c "from geoclip import GeoCLIP; GeoCLIP()"

COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# Encode the 100k gallery locations once, so the app reads them from
# $XDG_CACHE_HOME instead of computing them at every start. Set only here: uv would
# otherwise keep its download cache there too, inside the image.
ENV XDG_CACHE_HOME=/opt/cache
RUN python -c "from place_in_sight.models.geoclip_cluster import GeoCLIPCluster; GeoCLIPCluster()"
COPY frontend ./frontend

# The weights are already in the image: never contact Hugging Face at runtime.
ENV HF_HUB_OFFLINE=1
RUN useradd --create-home app
USER app

# One worker: each one holds its own copy of the model.
EXPOSE 5000
CMD ["gunicorn", "--chdir", "frontend", "--workers", "1", "--timeout", "120", \
     "--bind", "0.0.0.0:5000", "app:app"]
