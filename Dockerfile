FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy HF_HOME=/data/models FASTEMBED_CACHE_PATH=/data/models ANCHOR_DB=/data/anchor.db

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra models --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --extra models --no-editable

RUN useradd --create-home app && mkdir /data && chown app /data
USER app
VOLUME /data
EXPOSE 8000
HEALTHCHECK --start-period=90s CMD ["/app/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]
CMD ["/app/.venv/bin/anchor-rag", "serve", "--host", "0.0.0.0"]
