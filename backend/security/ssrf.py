"""
SSRF & Network Safety Guard for untrusted user-submitted URLs.
Enforces:
- http/https scheme allowlist
- DNS resolution check blocking loopback, RFC1918 private, link-local/cloud metadata, and reserved IPs
- Manual redirect hop re-validation (max 3 hops)
- Strict timeout and payload size cap (1 MB)
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

ALLOWED_SCHEMES = {"http", "https"}
MAX_REDIRECTS = 3
MAX_BYTES = 1_000_000  # 1 MB hard cap
DEFAULT_TIMEOUT_SEC = 6.0


class SSRFBlockedError(Exception):
    """Raised when a URL violates network security or SSRF rules."""


def is_ip_disallowed(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_url_safety(url: str, resolve_dns: bool = True) -> dict[str, Any]:
    """Validate URL syntax, scheme, and resolved IP addresses."""
    if not url or not isinstance(url, str):
        raise SSRFBlockedError("Empty or invalid URL.")

    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise SSRFBlockedError(f"Blocked URL scheme: '{parsed.scheme}'. Only http/https allowed.")

    hostname = parsed.hostname
    if not hostname:
        raise SSRFBlockedError("URL missing hostname.")

    lower_host = hostname.lower()
    if lower_host in ("localhost", "localhost.localdomain") or lower_host.endswith(".local"):
        raise SSRFBlockedError(f"Blocked internal hostname: '{hostname}'.")

    # Check if hostname is an IP literal
    ip_literal = None
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if is_ip_disallowed(str(ip_literal)):
            raise SSRFBlockedError(f"Blocked private/reserved IP address: '{hostname}'.")
        return {"url": url.strip(), "hostname": hostname, "resolved_ips": [str(ip_literal)]}

    resolved_ips: list[str] = []
    if resolve_dns:
        try:
            infos = socket.getaddrinfo(
                hostname,
                parsed.port or (443 if parsed.scheme == "https" else 80),
                type=socket.SOCK_STREAM,
            )
            resolved_ips = sorted({info[4][0] for info in infos})
        except socket.gaierror as exc:
            raise SSRFBlockedError(f"DNS resolution failed for '{hostname}': {exc}") from exc

        for ip_str in resolved_ips:
            if is_ip_disallowed(ip_str):
                raise SSRFBlockedError(f"Hostname '{hostname}' resolved to blocked IP '{ip_str}'.")

    return {"url": url.strip(), "hostname": hostname, "resolved_ips": resolved_ips}


def safe_fetch_html(url: str, timeout: float = DEFAULT_TIMEOUT_SEC) -> dict[str, Any]:
    """
    Safely fetch HTML from an untrusted URL with per-hop SSRF re-validation,
    redirect cap, and streaming byte cap. Never executes downloaded content.
    """
    current_url = url.strip()
    redirect_count = 0

    with httpx.Client(
        follow_redirects=False,
        timeout=timeout,
        headers={"User-Agent": "PhishMMF-SecurityScanner/1.0"},
    ) as client:
        while True:
            validate_url_safety(current_url, resolve_dns=True)

            with client.stream("GET", current_url) as resp:
                if resp.is_redirect and "location" in resp.headers:
                    redirect_count += 1
                    if redirect_count > MAX_REDIRECTS:
                        raise SSRFBlockedError(f"Exceeded max redirects ({MAX_REDIRECTS}).")
                    current_url = urljoin(current_url, resp.headers["location"])
                    continue

                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > MAX_BYTES:
                        chunks.append(chunk[: MAX_BYTES - (total - len(chunk))])
                        break
                    chunks.append(chunk)

                raw_html = b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
                return {
                    "final_url": str(resp.url),
                    "status_code": resp.status_code,
                    "redirect_count": redirect_count,
                    "uses_https": str(resp.url).lower().startswith("https://"),
                    "content_type": resp.headers.get("content-type", ""),
                    "html": raw_html,
                }
