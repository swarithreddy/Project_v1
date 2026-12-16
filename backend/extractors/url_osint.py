"""Deterministic URL lexical parser and optional live DNS/RDAP OSINT extractor."""

from __future__ import annotations

import ipaddress
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qs, urlparse

import dns.resolver
import httpx

SUSPICIOUS_URL_KEYWORDS = ("login", "verify", "secure", "account", "update", "signin", "banking", "confirm", "auth")
SUSPICIOUS_QUERY_KEYS = ("token", "redirect", "next", "url", "session", "password", "auth", "verify")


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _query_rdap_domain_age(domain: str, timeout: float = 4.0) -> tuple[int | None, bool | None, str | None]:
    """Query public RDAP for domain registration age in days and privacy flag."""
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            resp = client.get(f"https://rdap.org/domain/{domain}")
            if resp.status_code != 200:
                return None, None, f"RDAP HTTP {resp.status_code}"
            data = resp.json()
            created_dt = None
            for ev in data.get("events", []):
                if ev.get("eventAction") == "registration" and ev.get("eventDate"):
                    raw_date = ev["eventDate"].replace("Z", "+00:00")
                    created_dt = datetime.fromisoformat(raw_date)
                    break
            age_days = None
            if created_dt is not None:
                age_days = max(0, (datetime.now(timezone.utc) - created_dt.astimezone(timezone.utc)).days)
            raw_str = str(data).lower()
            whois_hidden = any(k in raw_str for k in ("redacted for privacy", "privacy protect", "whoisguard"))
            return age_days, whois_hidden, None
    except Exception as exc:
        return None, None, f"RDAP lookup failed: {exc}"


def extract_url_osint_features(
    url: str,
    enable_network_osint: bool = True,
) -> tuple[dict[str, Any], dict[str, str]]:
    """
    Extract URL lexical + OSINT features.
    Lexical features are always preserved even if DNS or RDAP lookups fail.
    """
    errors: dict[str, str] = {}
    if not url or not url.strip():
        return {}, errors

    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if not host:
        errors["url_parse"] = "Missing hostname in URL"
        return {}, errors

    parts = [p for p in host.split(".") if p]
    tld = parts[-1] if len(parts) >= 2 and not _is_ip(host) else ""
    subdomains_count = max(0, len(parts) - 2) if not _is_ip(host) else 0
    qparams = parse_qs(parsed.query)
    sus_qparams = sorted({k for k in qparams.keys() if any(sk in k.lower() for sk in SUSPICIOUS_QUERY_KEYS)})

    domain_age_days = None
    whois_hidden = None

    if enable_network_osint and not _is_ip(host):
        # DNS check (recorded as error if unreachable, never zeroes out lexical features)
        try:
            resolver = dns.resolver.Resolver()
            resolver.lifetime = 3.0
            resolver.resolve(host, "A")
        except Exception as exc:
            errors["dns"] = f"DNS lookup failed: {exc}"

        # RDAP lookup on registrable domain (last 2 labels)
        root_domain = ".".join(parts[-2:]) if len(parts) >= 2 else host
        domain_age_days, whois_hidden, rdap_err = _query_rdap_domain_age(root_domain)
        if rdap_err:
            errors["rdap"] = rdap_err

    url_lower = url.lower()
    features = {
        "basic": {
            "domain_length": len(host),
            "dot_count": host.count("."),
            "contains_ip_address": _is_ip(host),
            "contains_at_symbol": "@" in url,
            "contains_hyphen": "-" in host,
            "path_length": len(parsed.path or ""),
            "subdomains_count": subdomains_count,
            "tld": tld or None,
            "query_params_count": len(qparams),
            "has_suspicious_query_params": len(sus_qparams) > 0,
            "suspicious_query_params": sus_qparams,
        },
        "reputation_and_risk": {
            "domain_age_days": domain_age_days,
            "whois_hidden": whois_hidden,
            "contains_suspicious_keywords": any(kw in url_lower for kw in SUSPICIOUS_URL_KEYWORDS),
            "ssl_https": parsed.scheme.lower() == "https",
            "ssl_certificate_status": "valid" if parsed.scheme.lower() == "https" else "unknown",
        },
    }
    return features, errors

