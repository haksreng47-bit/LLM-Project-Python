
import json
import os
import pickle

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

import config

os.makedirs(config.VECTOR_DB_DIR, exist_ok=True)


def chunk_text(text: str, size: int, overlap: int):
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("CHUNK_SIZE_CHARS must be positive and larger than CHUNK_OVERLAP_CHARS")

    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


def main():
    print(f"Loading embedding model: {config.EMBEDDING_MODEL_NAME}")
    embedder = SentenceTransformer(config.EMBEDDING_MODEL_NAME)

    all_chunks = []       
    chunk_metadata = []    
    print("Reading clean dataset and chunking...")
    with open(config.CLEAN_DATA_PATH, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Chunking documents"):
            record = json.loads(line)
            pieces = chunk_text(
                record["text"], config.CHUNK_SIZE_CHARS, config.CHUNK_OVERLAP_CHARS
            )
            for piece in pieces:
                if len(piece.strip()) < 50:
                    continue
                all_chunks.append(piece)
                chunk_metadata.append(
                    {
                        "title": record["title"],
                        "url": record.get("url", ""),
                        "source": record.get("source", ""),
                    }
                )

    print(f"Total chunks to embed: {len(all_chunks):,}")

    if not all_chunks:
        raise RuntimeError(
            f"No usable chunks were found in {config.CLEAN_DATA_PATH}. "
            "Run 01_crawl_data.py and 02_preprocess_data.py first, "
            "or lower MIN_ARTICLE_CHARS in config.py."
        )

    if len(all_chunks) != len(chunk_metadata):
        raise RuntimeError("Chunk and metadata counts do not match")

    print("Embedding chunks (this uses your GPU/CPU locally, no API)...")
    embeddings = embedder.encode(
        all_chunks,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True, 
    ).astype("float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  
    index.add(embeddings)

    faiss.write_index(index, config.FAISS_INDEX_PATH)
    with open(config.CHUNKS_METADATA_PATH, "wb") as f:
        pickle.dump({"chunks": all_chunks, "metadata": chunk_metadata}, f)

    print(f"\nSaved FAISS index -> {config.FAISS_INDEX_PATH}")
    print(f"Saved chunk metadata -> {config.CHUNKS_METADATA_PATH}")
    print(f"Vector DB ready with {index.ntotal:,} vectors of dimension {dim}.")


if __name__ == "__main__":
    main()
