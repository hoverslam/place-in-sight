# Place In Sight web app. Export the model first, then build:
#   uv run scripts/export_geoclip_onnx.py
#   docker build -t place-in-sight .
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Runtime dependencies only (no dev or export group, so no torch). Installed before the code
# is copied, so code changes don't reinstall them.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project

COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-editable

COPY frontend ./frontend
COPY artifacts/geoclip-onnx ./artifacts/geoclip-onnx

# One onnxruntime thread: Render's free instance has a tenth of a CPU.
ENV PATH="/app/.venv/bin:$PATH" PLACE_IN_SIGHT_THREADS=1 PORT=10000
EXPOSE 10000
CMD ["sh", "-c", "exec gunicorn --chdir frontend --workers 1 --timeout 120 --bind 0.0.0.0:$PORT app:app"]
