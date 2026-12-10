# Slack client-support AI agent — Cloud Run image.
# Small, non-root, no secrets baked in (all config comes from the
# environment at runtime — see cloudbuild.yaml / README).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    XDG_DATA_HOME=/tmp/.local/share \
    XDG_CACHE_HOME=/tmp/.cache \
    CREWAI_STORAGE_DIR=/tmp/crewai \
    CREWAI_DISABLE_TELEMETRY=true \
    CREWAI_TRACING_ENABLED=false \
    OTEL_SDK_DISABLED=true

WORKDIR /app

# System user the app runs as (never root).
RUN groupadd -r app && useradd -r -g app -d /home/app app && mkdir -p /home/app && chown -R app:app /home/app

COPY requirements.txt requirements-worker.txt ./
RUN pip install --no-cache-dir -r requirements-worker.txt

COPY agent ./agent
COPY app.py server.py worker.py config.py checks.yaml policies.yaml repos.yaml soul.md ./
COPY knowledge ./knowledge
COPY memory ./memory

# Bake the knowledge-base index into the image (no secrets involved).
RUN mkdir -p data && python -m agent.ingest \
    && chown -R app:app /app

USER app

ENV APP_MODE=webhook \
    PORT=8080

EXPOSE 8080

# Webhook mode runs FastAPI on $PORT for <3s Slack/Telegram webhook acks;
# set APP_MODE=socket to run the legacy Slack Bolt Socket Mode loop.
CMD ["sh", "-c", "if [ \"$APP_MODE\" = \"socket\" ]; then exec python app.py; else exec uvicorn server:api --host 0.0.0.0 --port ${PORT:-8080}; fi"]
