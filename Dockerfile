FROM python:3.11-slim

WORKDIR /app

# install deps first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy source
COPY ingest.py server.py ./

# build the knowledge base at image build time
ENV CHROMA_PATH=/app/chroma_db
RUN python ingest.py

# HF Spaces requires port 7860
EXPOSE 10000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "10000"]
