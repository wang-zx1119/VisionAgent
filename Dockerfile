FROM node:24-bookworm-slim AS frontend
WORKDIR /app/apps/web
COPY apps/web/package*.json ./
RUN npm ci
COPY apps/web/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
ARG TORCH_INDEX=cpu
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.lock requirements-torch.txt ./
RUN pip install --no-cache-dir -r requirements.lock \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/${TORCH_INDEX} \
       -c requirements-torch.txt "torch==2.10.0+${TORCH_INDEX}" "torchvision==0.25.0+${TORCH_INDEX}" \
    && useradd --system --create-home studio && mkdir -p var/data && chown -R studio:studio var
COPY visionagent visionagent
COPY apps/api apps/api
COPY benchmarks/results benchmarks/results
COPY scripts/download_model.py scripts/download_model.py
COPY examples examples
COPY --from=frontend /app/apps/web/dist apps/web/dist
USER studio
RUN python -m scripts.download_model
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8765/api/health', timeout=3).close()"
CMD ["python", "-m", "uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8765"]
