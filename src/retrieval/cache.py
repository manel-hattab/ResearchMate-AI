
"""
ResearchMate-AI Query Caching System
Implements an LRU cache for retrieval queries.
"""

from collections import OrderedDict
from threading import RLock
from typing import Any, Dict, List, Tuple


class QueryCache:
    """
    LRU cache for retrieval queries.

    Stores previously retrieved results to avoid repeating
    expensive embedding and vector search operations.
    """

    def __init__(self, maxsize: int = 128):
        if not isinstance(maxsize, int) or isinstance(maxsize, bool) or maxsize <= 0:
            raise ValueError("maxsize must be a positive integer")

        self.maxsize = maxsize
        self._cache = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._lock = RLock()

    @staticmethod
    def _make_cache_key(query: str, top_k: int, retriever: Any) -> tuple:
        """Create a normalized cache key."""
        normalized_query = " ".join(query.casefold().split())
        return retriever, normalized_query, top_k

    def retrieve(
        self, query: str, top_k: int, retriever: Any
    ) -> Tuple[List[Dict], bool]:
        """
        Retrieve results using the cache.

        Returns:
            Tuple containing (results, is_cached).
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty!")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        key = self._make_cache_key(query, top_k, retriever)

        # Check whether the key is hashable
        try:
            hash(key)
        except TypeError:
            with self._lock:
                self._cache_misses += 1

            results = retriever.retrieve_uncached(query, top_k)
            return results, False

        # Check cache
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._cache_hits += 1
                return self._cache[key], True

            self._cache_misses += 1

        # Cache miss: perform actual retrieval
        results = retriever.retrieve_uncached(query, top_k)

        # Store results and maintain LRU order
        with self._lock:
            self._cache[key] = results
            self._cache.move_to_end(key)

            while len(self._cache) > self.maxsize:
                self._cache.popitem(last=False)

        return results, False

    def get_stats(self) -> Dict:
        """Return cache performance statistics."""

        with self._lock:
            total = self._cache_hits + self._cache_misses

            hit_rate = (
                self._cache_hits / total * 100
                if total > 0 else 0.0
            )

            return {
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "total_queries": total,
                "hit_rate_percent": round(hit_rate, 2),
                "cache_size": len(self._cache),
                "max_size": self.maxsize
            }

    def clear(self) -> None:
        """Clear cache and reset statistics."""

        with self._lock:
            self._cache.clear()
            self._cache_hits = 0
            self._cache_misses = 0


# Singleton instance for global use
_global_cache = None


def get_global_cache(maxsize: int = 128) -> QueryCache:
    """Get or create the global cache instance."""

    global _global_cache

    if _global_cache is None:
        _global_cache = QueryCache(maxsize=maxsize)

    return _global_cache
