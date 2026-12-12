# CareerGPT backend, for a Hugging Face Docker Space (port 7860). See README "Deploying".
FROM python:3.11-slim

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    EMBED_MODEL=BAAI/bge-base-en-v1.5 \
    CHROMA_DIR=./chroma_db_bge \
    HYBRID_ENABLED=1
WORKDIR /home/user/app

# CPU-only torch first: the default Linux wheel pulls several GB of CUDA libraries.
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt constraints.txt ./
RUN pip install --no-cache-dir --user -r requirements.txt -c constraints.txt

# Bake the embedding model into the image so a cold start only fetches the index.
RUN python -c "import os; from sentence_transformers import SentenceTransformer; SentenceTransformer(os.environ['EMBED_MODEL'], device='cpu')"

COPY --chown=user server.py ./
COPY --chown=user careergpt ./careergpt

EXPOSE 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
