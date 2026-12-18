
from pathlib import Path
import time
from typing import List, Dict, Tuple
import sys

import chromadb
from sentence_transformers import SentenceTransformer

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).resolve().parent))

# Import caching system
try:
    from cache import get_global_cache
except ImportError:
    # Fallback for direct execution
    from src.retrieval.cache import get_global_cache

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DB_DIR = PROJECT_ROOT / "data" / "chroma_db"

# Configuration
COLLECTION_NAME = "researchmate_papers"
MODEL_NAME = "intfloat/multilingual-e5-base"
TOP_K = 5


class ResearchRetriever:
    """Retrieve relevant scientific paper chunks using ChromaDB with caching support."""

    def __init__(self, enable_cache: bool = True, cache_maxsize: int = 128):
        """
        Initialize retriever with optional caching.
        
        Args:
            enable_cache: Enable query caching (default: True)
            cache_maxsize: Maximum number of cached queries (default: 128)
        """
        print("Loading embedding model...")
        self.model = SentenceTransformer(MODEL_NAME)

        print("Connecting to ChromaDB...")
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DB_DIR)
        )

        self.collection = self.client.get_collection(
            name=COLLECTION_NAME
        )

        # Initialize caching
        self.enable_cache = enable_cache
        if self.enable_cache:
            self.cache = get_global_cache(maxsize=cache_maxsize)
            print(f"✅ Query caching enabled (max size: {cache_maxsize})")
        else:
            self.cache = None
            print("⚠️  Query caching disabled")

        print(f"Collection loaded: {self.collection.name}")
        print(f"Available chunks: {self.collection.count()}")

    def retrieve_uncached(self, query: str, top_k: int = TOP_K) -> List[Dict]:
        """
        Retrieve without caching (internal method).
        
        Args:
            query: Search query
            top_k: Number of results to return
        
        Returns:
            List of retrieved chunks with metadata
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty!")

        # Generate query embedding using E5 format
        query_text = "query: " + query.strip()

        query_embedding = self.model.encode(
            [query_text],
            normalize_embeddings=True,
            convert_to_numpy=True
        )[0]

        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"]
        )

        # Format results
        retrieved_chunks = []

        for i in range(len(results["ids"][0])):
            retrieved_chunks.append({
                "chunk_id": results["ids"][0][i],
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

        return retrieved_chunks

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[Dict]:
        """
        Retrieve the most relevant chunks for a question (with caching if enabled).
        
        Args:
            query: Search query
            top_k: Number of results to return
        
        Returns:
            List of retrieved chunks with metadata
        """
        if self.enable_cache and self.cache is not None:
            # Use cache
            results, is_cached = self.cache.retrieve(query, top_k, self)
            return results
        else:
            # No cache - direct retrieval
            return self.retrieve_uncached(query, top_k)
    
    def get_cache_stats(self) -> Dict:
        """
        Get cache statistics.
        
        Returns:
            Dictionary with cache performance metrics or None if caching disabled
        """
        if self.enable_cache and self.cache is not None:
            return self.cache.get_stats()
        return {
            "cache_enabled": False,
            "message": "Caching is disabled"
        }
    
    def clear_cache(self):
        """Clear the query cache."""
        if self.enable_cache and self.cache is not None:
            self.cache.clear()
            print("✅ Cache cleared")
        else:
            print("⚠️  No cache to clear (caching disabled)")


if __name__ == "__main__":
    # Test with caching enabled
    print("=" * 70)
    print("TESTING RETRIEVAL WITH CACHING")
    print("=" * 70)
    
    retriever = ResearchRetriever(enable_cache=True, cache_maxsize=100)

    question = "What is self-attention?"

    # First query (cache miss)
    print("\n🔍 Query 1 (should be CACHE MISS):")
    start = time.time()
    results1 = retriever.retrieve(question, top_k=5)
    time1 = time.time() - start
    print(f"   ⏱️  Time: {time1:.3f}s")

    # Second query (cache hit)
    print("\n🔍 Query 2 - Same query (should be CACHE HIT):")
    start = time.time()
    results2 = retriever.retrieve(question, top_k=5)
    time2 = time.time() - start
    print(f"   ⏱️  Time: {time2:.3f}s")
    
    # Speedup
    if time1 > 0 and time2 > 0:
        speedup = time1 / time2
        print(f"\n⚡ Speedup: {speedup:.2f}x faster")

    # Cache stats
    stats = retriever.get_cache_stats()
    print("\n📊 CACHE STATISTICS:")
    print(f"   Cache hits: {stats['cache_hits']}")
    print(f"   Cache misses: {stats['cache_misses']}")
    print(f"   Hit rate: {stats['hit_rate_percent']}%")
    print(f"   Cache size: {stats['cache_size']}/{stats['max_size']}")

    print("\n" + "=" * 70)
    print("RETRIEVAL RESULTS (First 2 chunks)")
    print("=" * 70)

    for rank, result in enumerate(results1[:2], start=1):
        print(f"\nResult {rank}")
        print(f"Source: {result['metadata']['source']}")
        print(f"Section: {result['metadata']['section']}")
        print(f"Distance: {result['distance']:.4f}")
        print(f"Content: {result['content'][:200]}...")
        print("-" * 70)

