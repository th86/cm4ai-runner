FROM python:3.12.14-slim-bookworm@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e
LABEL org.opencontainers.image.description="Prediction runner" \
      org.opencontainers.image.source="https://github.com/th86/cm4ai-runner"
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends bash tar ca-certificates libgomp1 git \
    && rm -rf /var/lib/apt/lists/*
# CUDA build matching ProtiCelli's supported range (torch>=2.0,<2.9)
RUN pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126 \
    && pip install numpy==2.1.3 pillow==11.3.0 transformers==4.57.1 \
    && python3 -c "import torch; assert torch.__version__.startswith('2.8.0')"
# ProtiCelli (GPL-3.0), pinned to the reviewed commit
ARG PROTICELLI_COMMIT=b1d4c49
RUN git clone --filter=blob:none https://github.com/CellProfiling/ProtiCelli.git /opt/proticelli-src \
    && git -C /opt/proticelli-src checkout -q ${PROTICELLI_COMMIT} \
    && pip install /opt/proticelli-src \
    && python3 -c "import proticelli; from proticelli import Model; print('proticelli ok')"
# ESM-2 (150M) for the rare protein whose sequence is unknown to Ensembl; baked in so nothing downloads at run time
RUN python3 -c "from transformers import AutoTokenizer, EsmModel; m='facebook/esm2_t30_150M_UR50D'; \
AutoTokenizer.from_pretrained(m).save_pretrained('/opt/esm2'); EsmModel.from_pretrained(m).save_pretrained('/opt/esm2')"
ENV CM4AI_ESM_DIR=/opt/esm2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY pc_predict.py esm_util.py pc_cfg.py /opt/runner/
RUN python3 -m py_compile /opt/runner/pc_predict.py /opt/runner/esm_util.py /opt/runner/pc_cfg.py \
    && python3 /opt/runner/pc_predict.py --help > /dev/null \
    && python3 -c "import sys; sys.path.insert(0, '/opt/runner'); from esm_util import ESM; print(ESM('/opt/esm2').embed_seq('MKTAYIAKQR').shape)"
