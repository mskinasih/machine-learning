FROM python:3.12.8-slim-bookworm AS builder
COPY --from=ghcr.io/astral-sh/uv:0.5.14 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY download_models.py ./
RUN python download_models.py

FROM python:3.12.8-slim-bookworm AS production
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libegl1 libfontconfig1 libdbus-1-3 libpulse0 \
        libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 \
        libxcb-keysyms1 libxcb-randr0 libxcb-render-util0 libxcb-shape0 \
        libxcb-xinerama0 libxcb-xkb1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 1000 app \
    && useradd -u 1000 -g 1000 -m app
WORKDIR /app
COPY --from=builder --chown=1000:1000 /app/.venv /app/.venv
COPY --from=builder --chown=1000:1000 /app/models /app/models
COPY --chown=1000:1000 *.py ./
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 QT_QPA_PLATFORM=xcb MPLCONFIGDIR=/tmp/mpl
USER 1000:1000
CMD ["python", "app.py"]
