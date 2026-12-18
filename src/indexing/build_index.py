
import json
from pathlib import Path

import chromadb


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EMBEDDINGS_FILE = PROJECT_ROOT / "data" / "embeddings" / "embedded_chunks.json"
CHROMA_DB_DIR = PROJECT_ROOT / "data" / "chroma_db"

# ChromaDB configuration
COLLECTION_NAME = "researchmate_papers"
BATCH_SIZE = 100


def load_embeddings():
    """Load chunks and their precomputed embeddings."""
    data = json.loads(EMBEDDINGS_FILE.read_text(encoding="utf-8"))

    chunks = data["chunks"]

    if not chunks:
        raise ValueError("No embedded chunks found!")

    if len(chunks) != data["count"]:
        raise ValueError("Chunk count does not match the declared count!")

    return chunks, data


def create_collection(client):
    """Create or retrieve the ChromaDB collection."""
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )


def index_chunks(collection, chunks):
    """Insert embeddings and metadata into ChromaDB."""

    ids = [chunk["chunk_id"] for chunk in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected!")

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        collection.upsert(
            ids=[chunk["chunk_id"] for chunk in batch],

            embeddings=[
                chunk["embedding"]
                for chunk in batch
            ],

            documents=[
                chunk["content"]
                for chunk in batch
            ],

            metadatas=[
                {
                    "source": chunk["source"],
                    "section": chunk.get("section", ""),
                    "section_path": json.dumps(
                        chunk.get("section_path", []),
                        ensure_ascii=False
                    ),
                    "chunk_index": chunk["chunk_index"],
                    "chunk_type": chunk["chunk_type"]
                }
                for chunk in batch
            ]
        )

        print(
            f"Indexed {min(start + len(batch), len(chunks))}"
            f"/{len(chunks)} chunks"
        )


def main():
    print("=" * 55)
    print("ResearchMate-AI | ChromaDB Indexing")
    print("=" * 55)

    print("\nLoading embeddings...")
    chunks, data = load_embeddings()

    print(f"Chunks loaded: {len(chunks)}")
    print(f"Embedding model: {data['model']}")
    print(f"Embedding dimension: {data['dimension']}")

    print("\nConnecting to ChromaDB...")
    CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_DIR)
    )

    collection = create_collection(client)

    print("\nIndexing chunks...")
    index_chunks(collection, chunks)

    print("\nVerifying index...")
    print(f"Collection name: {collection.name}")
    print(f"Stored chunks: {collection.count()}")

    print("\nIndexing completed!")


if __name__ == "__main__":
    main()
