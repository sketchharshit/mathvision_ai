"""
Free, no-API-key web search fallback using DuckDuckGo.

Used as a LAST resort — after the symbolic solver (math_solver.py) and the
fine-tuned local model (llm_solver.py) have both failed or declined to
answer. DuckDuckGo's free tools are not specialized for math, so results
here are much less reliable than the symbolic solver; always treat this as
a "best effort, verify independently" answer.

No signup, no API key, no cost — just needs an internet connection.
"""

from __future__ import annotations

import re
from html import unescape
from urllib.parse import quote_plus

import requests

TIMEOUT = 8
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}


MOBILE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Mobile Safari/537.36"
    )
}


def _try_google(question: str) -> str | None:
    """
    Direct Google search scraping — no API key, no signup, no cost. Uses a
    mobile user-agent because Google's mobile results page has simpler,
    more scrape-friendly HTML than the desktop version. NOTE: this is
    fragile by nature (no official API), can break if Google changes their
    markup, and Google may occasionally block/CAPTCHA automated requests —
    that's the tradeoff for not needing an API key.
    """
    try:
        resp = requests.get(
            "https://www.google.com/search",
            params={"q": question, "hl": "en", "num": 3},
            headers=MOBILE_HEADERS,
            timeout=TIMEOUT,
        )
        html = resp.text
    except Exception as e:
        print(f"[web_search_solver] Google search failed: {e!r}")
        return None

    if "unusual traffic" in html.lower() or "captcha" in html.lower():
        print("[web_search_solver] Google blocked the request (CAPTCHA/rate-limit)")
        return None

    # Mobile Google search results wrap snippet text in these divs. Google's
    # markup shifts over time, so we try a couple of known patterns.
    for pattern in (
        r'<div class="BNeawe s3v9rd AP7Wnd">(.*?)</div>',
        r'<div class="BNeawe[^"]*">(.*?)</div>',
        r'<span class="aCOpRe">(.*?)</span>',
    ):
        matches = re.findall(pattern, html, re.DOTALL)
        if matches:
            snippet = re.sub(r"<[^>]+>", "", matches[0])
            snippet = unescape(snippet).strip()
            if snippet and len(snippet) > 15:
                return snippet

    print("[web_search_solver] Google search returned no matching snippet (page structure may differ, or no results)")
    return None


def _try_wikipedia(question: str) -> str | None:
    """
    Wikipedia's official free REST API — no key, no signup, and far more
    stable/reliable than scraping a search engine's HTML (which can change
    layout or block automated requests at any time). Best source for
    "who/what/explain X" style general-knowledge math questions.
    """
    try:
        search_resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "query", "list": "search", "srsearch": question,
                    "format": "json", "srlimit": 1},
            headers=HEADERS,
            timeout=TIMEOUT,
        )
        results = search_resp.json().get("query", {}).get("search", [])
        if not results:
            return None
        title = results[0]["title"]

        summary_resp = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote_plus(title)}",
            headers=HEADERS,
            timeout=TIMEOUT,
        )
        extract = summary_resp.json().get("extract")
        return extract.strip() if extract else None
    except Exception as e:
        print(f"[web_search_solver] Wikipedia lookup failed: {e!r}")
        return None


def _try_instant_answer(question: str) -> str | None:
    """DuckDuckGo's Instant Answer API — free, no key, JSON, but only
    covers well-known facts/definitions (weak for arbitrary math)."""
    try:
        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": question, "format": "json", "no_html": 1, "skip_disambig": 1},
            headers=HEADERS,
            timeout=TIMEOUT,
        )
        data = resp.json()
    except Exception as e:
        print(f"[web_search_solver] Instant Answer API failed: {e!r}")
        return None

    for field in ("AbstractText", "Answer", "Definition"):
        value = data.get(field)
        if value:
            return value.strip()

    related = data.get("RelatedTopics") or []
    for topic in related:
        text = topic.get("Text")
        if text:
            return text.strip()

    return None


def _try_html_search(question: str) -> str | None:
    """Fallback: scrape the first result snippet from DuckDuckGo's HTML
    (non-JS) search page. No key needed, but fragile — page structure can
    change, and there's no guarantee the snippet directly answers the
    question."""
    try:
        resp = requests.get(
            f"https://html.duckduckgo.com/html/?q={quote_plus(question)}",
            headers=HEADERS,
            timeout=TIMEOUT,
        )
        html = resp.text
    except Exception as e:
        print(f"[web_search_solver] HTML search failed: {e!r}")
        return None

    match = re.search(
        r'class="result__snippet"[^>]*>(.*?)</a>', html, re.DOTALL
    )
    if not match:
        print("[web_search_solver] HTML search returned no matching snippet (page structure may differ, or no results)")
        return None

    snippet = re.sub(r"<[^>]+>", "", match.group(1))  # strip any nested tags
    snippet = snippet.replace("&#x27;", "'").replace("&amp;", "&").strip()
    return snippet or None


def search_web(question: str) -> str | None:
    """
    Try to answer `question` using free DuckDuckGo tools. Returns a plain
    text snippet, or None if nothing useful was found (e.g. no internet,
    DuckDuckGo down, or genuinely no relevant result).
    """
    answer = _try_google(question)
    if answer:
        return answer
    answer = _try_wikipedia(question)
    if answer:
        return answer
    answer = _try_instant_answer(question)
    if answer:
        return answer
    return _try_html_search(question)