"""Evidence-backed mapping from technical PhishMMF features to user-facing explanations."""

from __future__ import annotations

from typing import Any

import numpy as np

FEATURE_LABELS: dict[str, tuple[str, str]] = {
    # path: (phishing-direction label, benign-direction label)
    "text_features.subject.urgency_level": ("Urgent or pressuring subject line", "Calm, non-urgent subject line"),
    "text_features.subject.contains_threatening_language": ("Threatening language in subject", "No threatening subject language"),
    "text_features.subject.contains_emergency_action_request": ("Subject demands immediate action", "No emergency action demand in subject"),
    "text_features.sender.impersonation_type": ("Possible brand or authority impersonation", "No impersonation indicators in sender"),
    "text_features.sender.email_address_anomalies": ("Anomalous sender email address", "Standard sender address pattern"),
    "text_features.sender.sender_reputation_score": ("Low sender reputation score", "Strong sender reputation score"),
    "text_features.sender.domain_similarity_to_known_brands": ("Sender domain mimics a known brand", "Sender domain shows no brand spoofing"),
    "text_features.content.contains_personal_information_request": ("Requests personal or sensitive information", "Does not request personal info"),
    "text_features.content.contains_abnormal_financial_request": ("Contains unusual financial request", "No unusual financial request"),
    "text_features.content.requests_otp_or_mfa": ("Requests OTP or MFA verification code", "Does not ask for OTP or MFA"),
    "text_features.content.contains_phishing_call_to_action": ("Contains phishing-style call to action", "No deceptive call to action"),
    "text_features.content.text_similarity_to_legitimate_emails": ("Low similarity to legitimate emails", "Consistent with legitimate email style"),
    "text_features.content.suspicious_keywords": ("Contains suspicious phishing keywords", "No suspicious keywords detected"),
    "url_intelligence_features.basic.domain_length": ("Unusually long domain name", "Standard domain length"),
    "url_intelligence_features.basic.subdomains_count": ("Excessive number of subdomains", "Normal subdomain structure"),
    "url_intelligence_features.basic.contains_ip_address": ("URL uses raw IP address instead of domain", "URL uses a standard domain name"),
    "url_intelligence_features.reputation_and_risk.domain_age_days": ("Recently registered domain", "Established domain age"),
    "url_intelligence_features.reputation_and_risk.risk_score": ("High URL intelligence risk score", "Low URL intelligence risk score"),
    "url_intelligence_features.reputation_and_risk.is_blacklisted": ("URL appears on security blocklists", "URL not found on blocklists"),
    "url_intelligence_features.reputation_and_risk.whois_hidden": ("WHOIS domain ownership is hidden", "Public WHOIS domain record"),
    "url_intelligence_features.reputation_and_risk.ssl_https": ("Missing or weak HTTPS configuration", "Valid HTTPS configuration"),
    "website_features.structure.hidden_inputs_count": ("Hidden input fields detected in webpage", "No suspicious hidden inputs"),
    "website_features.structure.external_link_count": ("Suspicious external link behavior", "Normal external link count"),
    "website_features.content.title_url_relevance": ("Webpage title does not match URL", "Webpage title matches URL"),
    "website_features.content.content_similarity_to_legitimate_site": ("Low similarity to legitimate website", "Matches legitimate site structure"),
    "website_features.security.uses_https": ("Destination webpage does not use HTTPS", "Destination webpage uses HTTPS"),
    "image_features.layout.contains_login_form": ("Credential login form detected visually", "No login form detected visually"),
    "image_features.visual_similarity.brand_mismatch": ("Page visuals mismatch the claimed brand", "Page visuals align with brand"),
    "image_features.risk_elements.visual_phishing_risk": ("High visual phishing layout risk", "Low visual phishing risk"),
}


def humanize_feature(path: str, shap_val: float) -> str:
    if path in FEATURE_LABELS:
        return FEATURE_LABELS[path][0] if shap_val >= 0 else FEATURE_LABELS[path][1]
    clean = path.split(".")[-1].replace("_", " ").capitalize()
    direction = "increases phishing risk" if shap_val >= 0 else "reduces phishing risk"
    return f"{clean} ({direction})"


def format_evidence_explanations(
    vector: np.ndarray,
    shap_values: np.ndarray,
    output_columns: list[str],
    categorical_paths: set[str],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return top_k explanations backed strictly by non-missing extracted evidence."""
    candidates: list[dict[str, Any]] = []
    for idx, col in enumerate(output_columns):
        if col.startswith("mask."):
            continue  # Availability masks are reported separately, not as phishing evidence
        val = float(vector[idx])
        if np.isnan(val):
            continue
        if col in categorical_paths and val == 0.0:
            continue  # 0.0 is __MISSING__ in categorical vocab

        sv = float(shap_values[idx])
        candidates.append({
            "feature": col,
            "explanation": humanize_feature(col, sv),
            "impact": "increases_risk" if sv >= 0 else "reduces_risk",
            "shap_value": round(sv, 4),
            "observed_value": round(val, 4),
        })

    candidates.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
    return candidates[:top_k]
