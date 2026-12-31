# Build from the REPO ROOT: docker build -f app/server/Dockerfile .
# The server imports the sheepshead package (game engine, agent, shared
# training utilities), so the build context must be the repo root.
#
# The model checkpoint is NOT baked in — mount it and set
# SHEEPSHEAD_MODEL_PATH (e.g. -v ./models/sheepsheadai-1.0-202610.pt:/models/model.pt
# and SHEEPSHEAD_MODEL_PATH=/models/model.pt).

FROM python:3.14.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /uvx /usr/local/bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

# Dependency layer first so code edits don't re-resolve torch (~200MB even
# as CPU wheels — the pyproject uv index pins Linux to the CPU-only build).
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --extra server --no-dev --no-install-project

COPY sheepshead ./sheepshead
COPY app/server ./server

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 9000

HEALTHCHECK --interval=30s --timeout=3s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:9000/health', timeout=2).status == 200 else 1)"]

# Exactly ONE worker: all live game state (tables, websockets, locks) lives
# in this process's memory. More workers would shard tables across processes
# and break the app. Scale up, not out.
# --ws-max-size: clients only ever send chat (500 chars max), so a 64 KiB
# frame cap replaces uvicorn's 16 MiB default, which let each socket make
# the server buffer and JSON-parse 16 MiB at a time.
CMD ["uvicorn", "server.app:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "9000", "--workers", "1", \
     "--proxy-headers", "--forwarded-allow-ips", "*", \
     "--ws-max-size", "65536", \
     "--timeout-graceful-shutdown", "25"]
