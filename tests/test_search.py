from duckduckgo_bm25_search import search

def test_search():
    results = search("BM25 search algorithm", num_results=3, snippet_tokens=100)
    assert isinstance(results, list)
    assert "snippet" in results[0]
