FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive

# Instalando dependências de sistema e o GIT
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    pkg-config \
    tzdata \
    git \
    && rm -rf /var/lib/apt/lists/*

# 1. Atualizar o pip e instalar setuptools/wheel para evitar falhas de build de pacotes antigos
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# 2. Instalamos as libs com --prefer-binary para evitar compilar numpy a partir do código fonte C
RUN pip install --no-cache-dir --prefer-binary \
    "numpy>=1.24.0,<2.0.0" \
    "dvc[s3]" \
    opencv-python \
    scikit-learn \
    joblib \
    tqdm \
    pillow \
    pandas \
    seaborn \
    matplotlib \
    boto3 \
    pyyaml \
    fiftyone \
    fiftyone-brain \
    umap-learn

# Opcional: Configurar o git
RUN git config --global user.email "anamasantos94@gmail.com" && \
    git config --global user.name "anamasantos"