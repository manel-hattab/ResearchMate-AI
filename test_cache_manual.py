
from src.retrieval.cache import QueryCache


class FakeRetriever:
    def __init__(self):
        self.calls = 0

    def retrieve_uncached(self, query, top_k):
        self.calls += 1
        return [{"content": "Test result", "query": query}]


retriever = FakeRetriever()
cache = QueryCache(maxsize=128)

# First query
results1, cached1 = cache.retrieve(
    "What is self-attention?", 5, retriever
)

# Second identical query
results2, cached2 = cache.retrieve(
    "What is self-attention?", 5, retriever
)

print("First query cached:", cached1)
print("Second query cached:", cached2)
print("Retriever calls:", retriever.calls)
print("Statistics:", cache.get_stats())

assert cached1 is False
assert cached2 is True
assert retriever.calls == 1

stats = cache.get_stats()

assert stats["cache_hits"] == 1
assert stats["cache_misses"] == 1
assert stats["hit_rate_percent"] == 50.0

print("\nAll cache tests passed!")


# Test LRU eviction
small_cache = QueryCache(maxsize=2)
fake = FakeRetriever()

small_cache.retrieve("question A", 5, fake)
small_cache.retrieve("question B", 5, fake)

# Access A again, so B becomes the least recently used
small_cache.retrieve("question A", 5, fake)

# Adding C should evict B
small_cache.retrieve("question C", 5, fake)

# B must be retrieved again (MISS)
_, cached = small_cache.retrieve("question B", 5, fake)

assert cached is False
assert fake.calls == 4

print("LRU eviction test passed!")