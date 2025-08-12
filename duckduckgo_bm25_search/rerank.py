from rank_bm25 import BM25Okapi

def bm25_rerank(query, results):
    """Rerank search results by BM25 lexical similarity."""
    corpus = [r["snippet"].split() for r in results]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(query.split())
    
    ranked = sorted(
        zip(results, scores),
        key=lambda x: x[1],
        reverse=True
    )
    
    return [
        {**res, "bm25_score": score}
        for res, score in ranked
    ]
