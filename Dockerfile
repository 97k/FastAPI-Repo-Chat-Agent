FROM python:3.13-slim
# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml .
# Install dependencies
RUN uv sync
COPY config/ config/
COPY src/ src/
RUN uv sync
