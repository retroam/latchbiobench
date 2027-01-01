# Unified scientific Python + bioinformatics Docker image for Tier 1 LatchBio tasks
# (SpatialBench, TxBench-PP, VariantBench, MetagenomicsBench).
# Includes uv and Node.js 22 for inspect_swe agents (minisweagent, claudecode, openaicodex).

FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    gcc \
    g++ \
    curl \
    wget \
    zlib1g-dev \
    libbz2-dev \
    liblzma-dev \
    samtools \
    bcftools \
    bedtools \
    && rm -rf /var/lib/apt/lists/*

# uv — needed by mini_swe_agent to install its wheels at runtime
RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && cp /root/.local/bin/uv /usr/local/bin/uv

# Node.js 22 — needed by claude_code and codex_cli agents
RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    scanpy==1.10.4 \
    anndata==0.11.1 \
    h5py==3.12.1 \
    numpy==1.26.4 \
    pandas==2.2.3 \
    pyarrow==18.1.0 \
    scipy==1.14.1 \
    scikit-learn==1.5.2 \
    statsmodels==0.14.4 \
    leidenalg==0.10.2 \
    igraph==0.11.8 \
    umap-learn==0.5.7 \
    biopython==1.85 \
    pysam==0.22.1 \
    openpyxl==3.1.5 \
    pillow==11.1.0 \
    matplotlib==3.9.4 \
    seaborn==0.13.2 \
    huggingface_hub==0.29.3

RUN useradd -m -s /bin/bash agent
USER agent
WORKDIR /home/agent

ENV PATH="/root/.local/bin:/home/agent/.local/bin:${PATH}"
