"""Embed this repository's code, text, and PDF files into a persistent ChromaDB vector store."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

IGNORED_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", "output", "chroma_db"}
TEXT_EXTENSIONS = {".py", ".txt", ".md", ".json", ".yaml", ".yml", ".csv", ".toml"}
TEXT_FILENAMES = {".gitignore", "requirement.txt", "requirements.txt", "README"}


def load_pdf_pages(pdf_path: Path, repo_dir: Path) -> list[dict[str, Any]]:
    """Extract non-empty text page by page from a PDF file."""
    reader = PdfReader(str(pdf_path))
    rel_path = pdf_path.relative_to(repo_dir).as_posix()
    docs: list[dict[str, Any]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        docs.append(
            {
                "text": text,
                "source": rel_path,
                "file_type": "pdf",
                "page": page_num,
            }
        )
    return docs


def load_text_documents(repo_dir: Path) -> list[dict[str, Any]]:
    """Collect text content from code, text, and PDF files in repo_dir."""
    docs: list[dict[str, Any]] = []
    for path in sorted(repo_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part in IGNORED_DIRS for part in path.relative_to(repo_dir).parts):
            continue

        suffix = path.suffix.lower()
        if suffix == ".pdf":
            docs.extend(load_pdf_pages(path, repo_dir))
            continue

        if suffix not in TEXT_EXTENSIONS and path.name not in TEXT_FILENAMES:
            continue

        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        docs.append(
            {
                "text": text,
                "source": path.relative_to(repo_dir).as_posix(),
                "file_type": suffix.lstrip(".") or "text",
                "page": 0,
            }
        )
    return docs


def chunk_documents(
    docs: list[dict[str, Any]],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[dict[str, Any]]:
    """Split documents into overlapping chunks with deterministic IDs and metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[dict[str, Any]] = []
    for doc in docs:
        parts = splitter.split_text(doc["text"])
        for idx, part in enumerate(parts):
            chunk_id = f"{doc['source']}::p{doc['page']}::c{idx}"
            chunks.append(
                {
                    "id": chunk_id,
                    "text": part,
                    "metadata": {
                        "source": doc["source"],
                        "file_type": doc["file_type"],
                        "page": doc["page"],
                        "chunk_index": idx,
                    },
                }
            )
    return chunks


def load_embedder(model_name: str) -> SentenceTransformer:
    """Load a SentenceTransformer model, preferring the local HuggingFace cache."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def embed_and_store(
    chunks: list[dict[str, Any]],
    db_dir: Path,
    collection_name: str,
    model_name: str,
    rebuild: bool = False,
    batch_size: int = 64,
) -> int:
    """Generate normalized embeddings for chunks and persist them into ChromaDB."""
    if not chunks:
        raise ValueError("No chunks found to embed.")

    client = chromadb.PersistentClient(path=str(db_dir))
    if rebuild:
        existing = {c.name for c in client.list_collections()}
        if collection_name in existing:
            client.delete_collection(collection_name)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    embedder = load_embedder(model_name)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [item["text"] for item in batch]
        vectors = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        collection.upsert(
            ids=[item["id"] for item in batch],
            documents=texts,
            metadatas=[item["metadata"] for item in batch],
            embeddings=vectors.tolist(),
        )

    return collection.count()


def query_collection(
    query: str,
    db_dir: Path,
    collection_name: str,
    model_name: str,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Run a semantic similarity search against the persisted ChromaDB collection."""
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_collection(name=collection_name)
    embedder = load_embedder(model_name)
    query_vec = embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]

    result = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    matches: list[dict[str, Any]] = []
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result["distances"][0]
    for doc, meta, dist in zip(docs, metas, dists):
        matches.append(
            {
                "similarity": round(1.0 - float(dist), 4),
                "source": meta["source"],
                "page": meta["page"],
                "chunk_index": meta["chunk_index"],
                "text": doc,
            }
        )
    return matches


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed repo files into ChromaDB and query them.")
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--db", type=Path, default=Path("chroma_db"))
    parser.add_argument("--collection", default="generative_ai_lec01")
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the vector collection from scratch.")
    parser.add_argument("--query", help="Semantic search query to run against the collection.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    should_index = args.rebuild or not args.query
    if should_index:
        repo_dir = args.repo.resolve()
        if not repo_dir.exists():
            raise FileNotFoundError(f"Repository directory not found: {repo_dir}")
        docs = load_text_documents(repo_dir)
        chunks = chunk_documents(docs)
        total = embed_and_store(
            chunks=chunks,
            db_dir=args.db,
            collection_name=args.collection,
            model_name=args.model,
            rebuild=args.rebuild,
        )
        sources = sorted({d["source"] for d in docs})
        print(f"Indexed {len(docs)} document sections into {total} chunks from {len(sources)} files:")
        for src in sources:
            print(f"  - {src}")
        print(f"ChromaDB saved at: {args.db.resolve()} (collection: {args.collection})")

    if args.query:
        matches = query_collection(
            query=args.query,
            db_dir=args.db,
            collection_name=args.collection,
            model_name=args.model,
            top_k=args.top_k,
        )
        print(f"\nTop {len(matches)} matches for: {args.query!r}")
        for idx, match in enumerate(matches, start=1):
            page_info = f" (page {match['page']})" if match["page"] else ""
            snippet = " ".join(match["text"].split())[:220]
            print(f"{idx}. [{match['similarity']:.4f}] {match['source']}{page_info} -> {snippet}...")


if __name__ == "__main__":
    main()
