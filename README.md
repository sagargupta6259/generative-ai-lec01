# generative-ai-lec01

PDF text extraction, OCR extraction, and local vector embedding pipeline using `SentenceTransformer` (`all-MiniLM-L6-v2`) and `ChromaDB`.

## Setup

```bash
pip install -r requirement.txt
```

## Build Embeddings

Index all code, text, and PDF files in this repository into a local `chroma_db/` vector store:

```bash
python3 embed_repo.py --rebuild
```

## Semantic Search

Query the embedded repository:

```bash
python3 embed_repo.py --query "Dijkstra shortest path algorithm" --top-k 3
```
