# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_HTTP_TIMEOUT=120
WORKDIR /app
ARG EXTRAS=""
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project $EXTRAS
COPY src src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-editable $EXTRAS

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home ironclad
WORKDIR /app
COPY --from=build /app/.venv .venv
COPY --chown=ironclad models models
COPY --chown=ironclad reports reports
COPY --chown=ironclad data/demo data/demo
COPY --chown=ironclad data/training data/training
RUN mkdir -p models/registry && chown -R ironclad models/registry
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1
USER ironclad
EXPOSE 8000
CMD ["ironclad", "api"]
