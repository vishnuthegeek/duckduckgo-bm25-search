# duckduckgo_bm25_search/bm25_search.py
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from rank_bm25 import BM25Okapi
import nltk

nltk.download("punkt", quiet=True)


class DuckDuckGoBM25:
    def __init__(self, max_results=5, snippet_tokens=500):
        self.max_results = max_results
        self.snippet_words = int(snippet_tokens * 1.5)  # approx 1.5 words/token

    def search_duckduckgo(self, query):
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=self.max_results)
            return [{"title": r["title"], "url": r["href"], "ddg_snippet": r["body"]} for r in results]

    def fetch_snippet(self, url, query):
        try:
            html = requests.get(url, timeout=8).text
        except Exception:
            return None

        soup = BeautifulSoup(html, "html.parser")
        text = " ".join(soup.stripped_strings)

        words = text.split()
        query_lower = query.lower()
        idx = next((i for i, w in enumerate(words) if query_lower in w.lower()), -1)

        if idx == -1:
            snippet_words = words[: self.snippet_words]
        else:
            start = max(0, idx - self.snippet_words // 2)
            end = min(len(words), idx + self.snippet_words // 2)
            snippet_words = words[start:end]

        return " ".join(snippet_words) + "..."

    def bm25_rerank(self, query, snippets):
        tokenized_docs = [nltk.word_tokenize(doc.lower()) for doc in snippets]
        bm25 = BM25Okapi(tokenized_docs)
        tokenized_query = nltk.word_tokenize(query.lower())
        scores = bm25.get_scores(tokenized_query)
        return sorted(zip(snippets, scores), key=lambda x: x[1], reverse=True)

    def run(self, query):
        results = self.search_duckduckgo(query)
        for r in results:
            snippet = self.fetch_snippet(r["url"], query)
            r["page_snippet"] = snippet or ""

        snippets = [r["page_snippet"] for r in results]
        ranked = self.bm25_rerank(query, snippets)

        for r in results:
            for snip, score in ranked:
                if r["page_snippet"] == snip:
                    r["bm25_score"] = float(score)
                    break

        results.sort(key=lambda x: x.get("bm25_score", 0), reverse=True)
        return [
            {
                "title": r["title"],
                "url": r["url"],
                "snippet": r["page_snippet"],
                "bm25_score": r["bm25_score"]
            }
            for r in results
        ]
