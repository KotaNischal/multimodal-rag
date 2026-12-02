FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 APP_ENV=prod
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY data/domain_lexicon.json ./data/domain_lexicon.json
RUN useradd -m rag && mkdir -p /srv/data/pdfs /srv/data/assets /srv/data/uploads && chown -R rag /srv/data
USER rag
EXPOSE 8001
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')"
# One replica only until vectors/documents move to Postgres + S3 (see README).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
