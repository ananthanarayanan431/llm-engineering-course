"""A tiny offline research library, so every script runs without a web-search key.

The agent's own tool is `search_library`. The sample notes are what we drop into the
agent's virtual filesystem in steps 03 onwards.
"""

from langchain.tools import tool

FACTS = [
    "HNSW is a graph index: queries walk a layered graph of neighbours. Recall above 95% at millisecond latency is typical.",
    "HNSW keeps the whole graph in RAM, so memory is its main cost: roughly 1.5x to 2x the size of the raw vectors.",
    "IVF splits vectors into clusters with k-means and searches only the nearest few clusters (the nprobe setting).",
    "IVF uses less memory than HNSW and builds faster, but recall drops when nprobe is set too low.",
    "Product quantization (PQ) compresses each vector into a few bytes, cutting memory by 10x to 50x at some cost in recall.",
    "A flat index compares the query with every vector: perfect recall, but latency grows linearly with the collection.",
    "Below about 100,000 vectors a flat index is usually fast enough, and it is the simplest option to operate.",
    "Hybrid search merges keyword scores (BM25) with vector scores, which helps on exact terms such as product codes.",
    "Reranking the top 50 results with a cross-encoder typically improves precision more than tuning the index does.",
    "Metadata filtering before the vector search (pre-filtering) keeps recall high when filters are selective.",
]

_STOPWORDS = {"a", "an", "and", "the", "is", "of", "or", "to", "in", "for", "with", "vs", "what", "how", "does", "on"}


def search_facts(query: str, limit: int = 3) -> list[str]:
    """Rank facts by how many query words they share. Plain Python, no embeddings."""
    words = {w.strip(".,?!()").lower() for w in query.split()} - _STOPWORDS - {""}  # "?" alone strips to ""
    scored = [(sum(w in fact.lower() for w in words), fact) for fact in FACTS]
    return [fact for score, fact in sorted(scored, key=lambda pair: -pair[0]) if score > 0][:limit]


@tool
def search_library(query: str) -> str:
    """Search the vector-search research library. Returns up to 3 matching facts."""
    return "\n".join(search_facts(query)) or "No facts found. Try different keywords."


# Files we place in the agent's filesystem (path -> text).
SAMPLE_NOTES = {
    "/notes/hnsw.md": "# HNSW\n" + "\n".join(f"- {f}" for f in FACTS[:2]),
    "/notes/ivf.md": "# IVF\n" + "\n".join(f"- {f}" for f in FACTS[2:4]),
    "/notes/flat.md": "# Flat index\n" + "\n".join(f"- {f}" for f in FACTS[5:7]),
}
