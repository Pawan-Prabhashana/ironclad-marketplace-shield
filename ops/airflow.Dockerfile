# Airflow pins hundreds of packages, so Ironclad lives in its own environment beside it.
FROM apache/airflow:2.10.4-python3.12
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/ironclad/models/registry && chown -R airflow /opt/ironclad
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv
USER airflow
WORKDIR /opt/ironclad
COPY --chown=airflow pyproject.toml uv.lock README.md ./
COPY --chown=airflow src src
RUN uv sync --frozen --no-dev --no-editable --extra mlops
COPY --chown=airflow models models
COPY --chown=airflow data/training data/training
WORKDIR /opt/airflow
CMD ["standalone"]
