
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"
EMBEDDINGS_DIR = PROJECT_ROOT / "data" / "embeddings"

# Embedding model
MODEL_NAME = "intfloat/multilingual-e5-base"
BATCH_SIZE = 16


def load_chunks():
    """Load all chunks from JSON files."""
    all_chunks = []

    for file_path in CHUNKS_DIR.glob("*_chunks.json"):
        data = json.loads(file_path.read_text(encoding="utf-8"))
        all_chunks.extend(data["chunks"])

    return all_chunks


def generate_embeddings(chunks, model):
    """Generate embeddings for document passages."""
    texts = [
        "passage: " + chunk["content"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return embeddings


def save_embeddings(chunks, embeddings):
    """Save chunks and their embeddings."""
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        "model": MODEL_NAME,
        "dimension": int(embeddings.shape[1]),
        "count": len(chunks),
        "chunks": [
            {
                **chunk,
                "embedding": embedding.tolist()
            }
            for chunk, embedding in zip(chunks, embeddings)
        ]
    }

    output_path = EMBEDDINGS_DIR / "embedded_chunks.json"

    output_path.write_text(
        json.dumps(output, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"\nEmbeddings saved to: {output_path}")
    print(f"Total embeddings: {len(embeddings)}")
    print(f"Vector dimension: {embeddings.shape[1]}")


def main():
    print("=" * 55)
    print("ResearchMate-AI | Embedding Generation")
    print("=" * 55)

    print("\nLoading chunks...")
    chunks = load_chunks()
    print(f"Chunks loaded: {len(chunks)}")

    if not chunks:
        raise ValueError("No chunks found!")

    print(f"\nLoading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print("\nGenerating embeddings...")
    embeddings = generate_embeddings(chunks, model)

    save_embeddings(chunks, embeddings)

    print("\nEmbedding generation completed!")


if __name__ == "__main__":
    main()
