FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN groupadd --gid 10001 sandbox \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin sandbox \
    && mkdir -p /sandbox /data

RUN pip install --no-cache-dir duckdb==2.0.1 pyarrow==26.0.1 \
    && rm -rf /root/.cache /tmp/*

COPY --chown=10001:10001 sandbox_runner.py /sandbox/sandbox_runner.py
RUN chmod 0555 /sandbox/sandbox_runner.py

USER 10001:10001
WORKDIR /tmp

ENTRYPOINT ["python3", "/sandbox/sandbox_runner.py"]
