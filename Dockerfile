FROM python:3.13-slim
RUN apt-get update && apt-get install -y gcc python3-dev git
# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml .
COPY README.md .
# Install dependencies
RUN uv sync
COPY config/ config/
COPY src/ src/
RUN uv sync
