FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8000
WORKDIR /app
COPY service/requirements.txt service/requirements.txt
RUN pip install --no-cache-dir -r service/requirements.txt && useradd --system --uid 10001 ipo
COPY service service
COPY artifacts artifacts
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import os,urllib.request;urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/readyz',timeout=2)"
CMD ["sh", "-c", "exec uvicorn service.app:app --host 0.0.0.0 --port $PORT --no-access-log --no-server-header"]
