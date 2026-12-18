"""
ResearchMate-AI Query Caching System
Implements LRU cache for retrieval queries to improve performance on repeated queries.
"""

import hashlib
import json
from functools import lru_cache
from typing import List, Dict, Tuple


class QueryCache:
    """
    Caching system for retrieval queries.
    Uses LRU (Least Recently Used) strategy to cache query results.
    """
    
    def __init__(self, maxsize: int = 128):
        """
        Initialize cache with specified maximum size.
        
        Args:
            maxsize: Maximum number of cached queries (default: 128)
        """
        self.maxsize = maxsize
        self._cache_hits = 0
        self._cache_misses = 0
        
        # Create LRU cache function
        self._cached_retrieve = lru_cache(maxsize=maxsize)(self._retrieve_impl)
    
    @staticmethod
    def _make_cache_key(query: str, top_k: int) -> str:
        """
        Create a hashable cache key from query and top_k.
        
        Args:
            query: Search query
            top_k: Number of results
        
        Returns:
            Hash string for caching
        """
        # Normalize query (lowercase, strip whitespace)
        normalized_query = query.strip().lower()
        
        # Create cache key with query and top_k
        key_data = f"{normalized_query}|{top_k}"
        
        # Return MD5 hash for consistent key length
        return hashlib.md5(key_data.encode()).hexdigest()
    
    @staticmethod
    def _retrieve_impl(cache_key: str, query: str, top_k: int, retriever) -> Tuple[str, List[Dict]]:
        """
        Internal implementation called by LRU cache.
        Returns tuple (cache_key, results) for caching.
        """
        results = retriever.retrieve_uncached(query, top_k)
        return (cache_key, results)
    
    def retrieve(self, query: str, top_k: int, retriever) -> Tuple[List[Dict], bool]:
        """
        Retrieve with caching.
        
        Args:
            query: Search query
            top_k: Number of results
            retriever: ResearchRetriever instance
        
        Returns:
            Tuple of (results, is_cached)
        """
        cache_key = self._make_cache_key(query, top_k)
        
        try:
            # Try to get from cache
            _, results = self._cached_retrieve(cache_key, query, top_k, retriever)
            self._cache_hits += 1
            return results, True
        except TypeError:
            # Cache miss - retrieve normally
            self._cache_misses += 1
            results = retriever.retrieve_uncached(query, top_k)
            return results, False
    
    def get_stats(self) -> Dict:
        """
        Get cache statistics.
        
        Returns:
            Dictionary with cache hits, misses, and hit rate
        """
        total = self._cache_hits + self._cache_misses
        hit_rate = (self._cache_hits / total * 100) if total > 0 else 0.0
        
        return {
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "total_queries": total,
            "hit_rate_percent": round(hit_rate, 2),
            "cache_size": self._cached_retrieve.cache_info().currsize,
            "max_size": self.maxsize
        }
    
    def clear(self):
        """Clear the cache."""
        self._cached_retrieve.cache_clear()
        self._cache_hits = 0
        self._cache_misses = 0


# Singleton instance for global use
_global_cache = None


def get_global_cache(maxsize: int = 128) -> QueryCache:
    """
    Get or create the global cache instance.
    
    Args:
        maxsize: Maximum cache size (only used on first call)
    
    Returns:
        Global QueryCache instance
    """
    global _global_cache
    if _global_cache is None:
        _global_cache = QueryCache(maxsize=maxsize)
    return _global_cache
