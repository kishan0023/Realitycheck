"""
Web search module using DuckDuckGo (no API key needed).
Falls back to a simple Google-scrape if duckduckgo-search is not installed,
or if the DuckDuckGo search fails.

Linter warning for DDGS is avoided by using importlib. The Google fallback
works with requests if available, otherwise falls back to urllib.
"""

import importlib
import re
from typing import List, Dict

# ---------------------------------------------------------------------------
# Try to import the DuckDuckGo search library (avoids static import warning)
# ---------------------------------------------------------------------------
try:
    from ddgs import DDGS
    USE_DUCK = True
except ImportError:
    DDGS = None
    USE_DUCK = False
    print("⚠️ ddgs not installed. Install with: pip install ddgs")

# ---------------------------------------------------------------------------
# We prefer requests, but have urllib as a fallback for the Google scraper
# ---------------------------------------------------------------------------
try:
    import requests
    _HAS_REQUESTS = True
except ImportError:
    requests = None
    _HAS_REQUESTS = False
    import urllib.request
    import urllib.parse


# ===========================================================================
def search_web(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Search the web and return a list of dicts with keys 'title', 'snippet', 'url'.

    Tries DuckDuckGo first; if that fails or isn't available, falls back to Google.
    """
    if USE_DUCK and DDGS is not None:
        return _duck_search(query, max_results)
    else:
        return _google_search_safe(query, max_results)


# ===========================================================================
# DuckDuckGo
# ===========================================================================
def _duck_search(query: str, max_results: int) -> List[Dict[str, str]]:
    """Perform a DuckDuckGo search, falling back to Google on any error."""
    try:
        with DDGS() as ddgs:
            results = []
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "snippet": r.get("body", ""),
                    "url": r.get("href", "")
                })
            return results
    except Exception as e:
        print(f"⚠️ DuckDuckGo search error: {e}. Falling back to Google.")
        return _google_search_safe(query, max_results)


# ===========================================================================
# Google fallback (safe wrapper)
# ===========================================================================
def _google_search_safe(query: str, max_results: int) -> List[Dict[str, str]]:
    """Wrap the actual Google fallback to catch any exception."""
    try:
        return _google_fallback(query, max_results)
    except Exception as e:
        print(f"⚠️ Google fallback also failed: {e}")
        return []


# ===========================================================================
# Google fallback implementation
# ===========================================================================
def _google_fallback(query: str, max_results: int) -> List[Dict[str, str]]:
    """Basic Google fallback – fragile, may break when Google changes its layout.
    Uses requests if available, otherwise urllib.
    """
    # Build the search URL
    if _HAS_REQUESTS and requests is not None:
        safe_query = requests.utils.quote(query)
    else:
        safe_query = urllib.parse.quote(query)
    url = f"https://www.google.com/search?q={safe_query}&num={max_results}"

    # Fetch the page
    if _HAS_REQUESTS and requests is not None:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        html = resp.text
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

    # Extremely brittle regexes – will stop working whenever Google updates its HTML
    snippets = re.findall(r'<div class="BNeawe s3v9rd AP7Wnd">(.*?)</div>', html)
    titles = re.findall(r'<h3 class="zBAuLc l97dz">(.*?)</h3>', html)
    links = re.findall(r'<a href="/url\?q=(.*?)&', html)

    results = []
    for i in range(min(max_results, len(titles))):
        title = re.sub(r"<.*?>", "", titles[i])
        snippet = re.sub(r"<.*?>", "", snippets[i]) if i < len(snippets) else ""
        link = links[i] if i < len(links) else ""
        results.append({
            "title": title,
            "snippet": snippet,
            "url": link
        })
    return results