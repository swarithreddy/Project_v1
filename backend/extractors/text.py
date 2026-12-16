"""Deterministic email text, subject, sender, and lexical cue extractor."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

URL_REGEX = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)
URGENCY_WORDS = {
    "urgent", "immediately", "asap", "suspend", "suspended", "expire", "expired",
    "deadline", "final notice", "action required", "within 24 hours", "locked",
}
THREAT_WORDS = {
    "terminated", "legal action", "penalty", "account closed", "unauthorized",
    "compromised", "deactivated", "frozen", "arrest", "lawsuit",
}
SEDUCTIVE_WORDS = {
    "winner", "congratulations", "free gift", "prize", "lottery", "claim now",
    "reward", "bonus", "exclusive offer",
}
SUSPICIOUS_KEYWORDS = {
    "verify", "confirm", "update", "password", "credential", "login", "sign in",
    "billing", "invoice", "bank", "wire transfer", "security alert", "click here",
}
CTA_PHRASES = (
    "click here", "verify your account", "confirm your identity", "log in now",
    "update your payment", "reset your password", "claim your",
)
PII_PHRASES = ("ssn", "social security", "date of birth", "credit card", "cvv", "passport", "driver license")
FIN_PHRASES = ("wire transfer", "gift card", "bitcoin", "crypto", "bank account", "routing number", "iban")
OTP_PHRASES = ("otp", "one-time password", "verification code", "2fa", "mfa", "security code")
KNOWN_BRANDS = ("paypal", "microsoft", "apple", "google", "amazon", "netflix", "chase", "wellsfargo", "dhl", "fedex")


def detect_language(text: str) -> str:
    """Return ISO codes matching PhishMMF feature_schema.json top_categories."""
    if not text.strip():
        return "unknown"
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if cjk > latin:
        return "zh"
    if latin > 0:
        return "en"
    return "unknown"


def extract_urls_from_text(text: str) -> list[str]:
    return list(dict.fromkeys(URL_REGEX.findall(text or "")))


def _brand_similarity(domain: str) -> float:
    base = domain.lower().split(".")[0] if domain else ""
    if not base:
        return 0.0
    return round(max(SequenceMatcher(None, base, b).ratio() for b in KNOWN_BRANDS), 4)


def extract_text_features(
    subject: str = "",
    body: str = "",
    sender: str = "",
) -> tuple[dict[str, Any], list[str]]:
    """Return (text_features nested dict, extracted_urls)."""
    if not any([subject.strip(), body.strip(), sender.strip()]):
        return {}, []

    subj_l = subject.lower()
    body_l = body.lower()
    combined_l = f"{subj_l} {body_l}"

    urls = extract_urls_from_text(body)
    words = re.findall(r"\b\w+\b", body)
    word_count = len(words)

    urg_hits = sum(1 for w in URGENCY_WORDS if w in combined_l)
    subj_urg_hits = sum(1 for w in URGENCY_WORDS if w in subj_l)
    if subj_urg_hits >= 2:
        urgency_level = "High"
    elif subj_urg_hits == 1:
        urgency_level = "Moderate"
    else:
        urgency_level = "Low"

    sus_hits = sorted({kw for kw in SUSPICIOUS_KEYWORDS if kw in combined_l})
    avg_word_len = (sum(len(w) for w in words) / word_count) if word_count > 0 else 0.0
    complexity = round(min(100.0, avg_word_len * 10.0), 2)

    # Sender analysis aligned to PhishMMF categorical vocabulary
    sender_domain = sender.split("@")[-1].strip().lower() if "@" in sender else ""
    brand_sim = _brand_similarity(sender_domain)
    sender_anomaly = "none"
    if sender_domain and (any(ch.isdigit() for ch in sender_domain) or sender_domain.count("-") >= 2):
        sender_anomaly = "suspicious_domain"
    elif sender and "@" not in sender:
        sender_anomaly = "invalid_format"

    mentions_brand = any(b in combined_l for b in KNOWN_BRANDS)
    impersonation_type = (
        "brand_impersonation"
        if (sender_anomaly == "suspicious_domain" and (brand_sim >= 0.45 or mentions_brand))
        else "none"
    )

    has_obfuscation = bool(re.search(r"[\u200b-\u200d\ufeff]", body) or re.search(r"[a-z][013457][a-z]", body_l))

    features = {
        "subject": {
            "urgency_level": urgency_level,
            "contains_threatening_language": any(w in subj_l for w in THREAT_WORDS),
            "contains_seductive_language": any(w in subj_l for w in SEDUCTIVE_WORDS),
            "contains_emergency_action_request": any(w in subj_l for w in ("urgent", "immediately", "action required", "suspended")),
        },
        "sender": {
            "email_address_anomalies": sender_anomaly,
            "impersonation_type": impersonation_type,
            "domain_similarity_to_known_brands": brand_sim if sender_domain else None,
        },
        "content": {
            "word_count": word_count,
            "url_count": len(urls),
            "suspicious_keywords": sus_hits,
            "urgency_words_count": urg_hits,
            "contains_personal_information_request": any(p in body_l for p in PII_PHRASES),
            "contains_abnormal_financial_request": any(p in body_l for p in FIN_PHRASES),
            "text_complexity": complexity,
            "language": detect_language(f"{subject} {body}"),
            "contains_obfuscated_text": has_obfuscation,
            "requests_otp_or_mfa": any(p in body_l for p in OTP_PHRASES),
            "contains_phishing_call_to_action": any(p in body_l for p in CTA_PHRASES),
        },
    }
    return features, urls
