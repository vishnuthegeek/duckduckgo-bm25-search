from duckduckgo_search import DDGS
from .fetcher import fetch_snippet
from .rerank import bm25_rerank

def search(query, num_results=5, snippet_tokens=500):
    """Search DuckDuckGo and return BM25-reranked snippets."""
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=num_results))
    
    enriched_results = []
    for r in results:
        snippet = fetch_snippet(r["href"], snippet_tokens)
        enriched_results.append({
            "title": r["title"],
            "url": r["href"],
            "snippet": snippet
        })
    
    return bm25_rerank(query, enriched_results)
