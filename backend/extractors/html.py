"""Deterministic HTML/DOM feature extractor backed by the SSRF-protected fetcher."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from backend.security.ssrf import SSRFBlockedError, safe_fetch_html


def parse_html_features(html: str, final_url: str, uses_https: bool) -> dict[str, Any]:
    """Parse static HTML into PhishMMF website_features structure."""
    soup = BeautifulSoup(html or "", "html.parser")
    base_host = (urlparse(final_url).hostname or "").lower()

    forms = soup.find_all("form")
    inputs = soup.find_all("input")
    hidden_inputs = [i for i in inputs if (i.get("type") or "").lower() == "hidden"]
    scripts = soup.find_all("script")
    iframes = soup.find_all("iframe")

    external_links = 0
    privacy_policy_valid = False
    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        text = a.get_text(" ", strip=True).lower()
        if "privacy" in text or "privacy" in href.lower():
            privacy_policy_valid = True
        parsed_href = urlparse(href)
        if parsed_href.hostname and parsed_href.hostname.lower() != base_host:
            external_links += 1

    meta_redirect = any(
        (m.get("http-equiv") or "").lower() == "refresh" for m in soup.find_all("meta")
    )

    # Title-to-URL token overlap
    title_text = (soup.title.string or "").lower() if soup.title and soup.title.string else ""
    title_tokens = set(re.findall(r"[a-z0-9]{3,}", title_text))
    url_tokens = set(re.findall(r"[a-z0-9]{3,}", base_host))
    title_url_relevance = round(len(title_tokens & url_tokens) / max(1, len(url_tokens)), 4) if url_tokens else 0.0

    hidden_style = any(
        "display:none" in (el.get("style") or "").replace(" ", "").lower()
        or "visibility:hidden" in (el.get("style") or "").replace(" ", "").lower()
        for el in soup.find_all(style=True)
    )

    return {
        "structure": {
            "form_count": len(forms),
            "external_link_count": external_links,
            "script_count": len(scripts),
            "iframe_count": len(iframes),
            "input_form_count": len(inputs),
            "hidden_inputs_count": len(hidden_inputs),
            "contains_iframe": len(iframes) > 0,
            "meta_redirect": meta_redirect,
        },
        "content": {
            "title_url_relevance": title_url_relevance,
            "contains_hidden_elements": hidden_style or len(hidden_inputs) > 0,
            "privacy_policy_valid": privacy_policy_valid,
        },
        "security": {
            "uses_https": uses_https,
            "ssl_certificate_status": "valid" if uses_https else "unknown",
        },
    }


def fetch_and_extract_html(url: str) -> tuple[dict[str, Any], int | None, dict[str, str]]:
    """Fetch URL via SSRF-protected client and extract website_features."""
    errors: dict[str, str] = {}
    if not url or not url.strip():
        return {}, None, errors

    try:
        fetched = safe_fetch_html(url)
    except SSRFBlockedError as exc:
        errors["html_ssrf"] = str(exc)
        return {}, None, errors
    except Exception as exc:
        errors["html_fetch"] = f"HTML fetch failed: {exc}"
        return {}, None, errors

    features = parse_html_features(
        html=fetched["html"],
        final_url=fetched["final_url"],
        uses_https=bool(fetched["uses_https"]),
    )
    return features, int(fetched["redirect_count"]), errors

