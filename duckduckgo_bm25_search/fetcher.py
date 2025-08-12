import requests
from bs4 import BeautifulSoup

def fetch_snippet(url, max_tokens=500):
    """Fetch page and return snippet of approx max_tokens tokens."""
    try:
        html = requests.get(url, timeout=8).text
    except Exception:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    text = " ".join(s.strip() for s in soup.stripped_strings)
    words = text.split()
    approx_words = int(max_tokens * 1.5)  # ~1.5 words/token
    return " ".join(words[:approx_words]) + "..."
