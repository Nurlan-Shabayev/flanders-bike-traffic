# Serves the Shiny app. Build after `make train app-data` so artifacts/ is filled.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[app]"

COPY app ./app
COPY artifacts ./artifacts

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "shiny run app/app.py --host 0.0.0.0 --port ${PORT}"]
