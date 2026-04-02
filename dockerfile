FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-devel

WORKDIR /app

# O SEGREDO ESTÁ AQUI: Definir o modo não interativo
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    pkg-config \
    tzdata \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    opencv-python \
    scikit-learn \
    tqdm \
    pillow \
    pandas \
    matplotlib \
    boto3

RUN pip install pyyaml tqdm

# CMD ["python", "search_by_similarity.py"]