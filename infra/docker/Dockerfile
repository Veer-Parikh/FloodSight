FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/workspace/src
WORKDIR /workspace

COPY src/ src/
COPY tests/ tests/

USER 10001:10001
CMD ["python", "-m", "floodsight"]
