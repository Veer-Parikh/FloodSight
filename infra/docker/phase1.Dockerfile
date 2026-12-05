FROM python:3.11-slim AS phase1

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/workspace/src
WORKDIR /workspace

RUN python -m pip install --no-cache-dir numpy==2.3.5 rasterio==1.4.3 \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

USER 10001:10001

FROM phase1 AS phase2
USER root
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torchvision==0.22.1
USER 10001:10001


FROM phase2 AS contextual
USER root
RUN python -m pip install --no-cache-dir \
    scikit-learn==1.7.2 scipy==1.16.3 joblib==1.5.2 threadpoolctl==3.6.0
USER 10001:10001
