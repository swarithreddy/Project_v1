"""
SSRF-guarded Playwright visual and rendered-layout extractor for the 4th PhishMMF modality
(image_features). Extracts deterministic rendered-page signals while leaving unmeasured
brand-logo similarity fields as None (NaN) for native tree routing.
"""

from __future__ import annotations

import re
from typing import Any

from backend.security.ssrf import SSRFBlockedError, validate_url_safety

CARD_PATTERNS = re.compile(r"(card\s*number|cvv|cvc|expir(y|ation)|credit\s*card|debit\s*card)", re.IGNORECASE)
VISUAL_KEYWORDS = (
    "verify", "sign in", "log in", "password", "suspend", "confirm",
    "urgent", "account", "otp", "security code", "update payment",
)


def build_image_features_from_dom_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Deterministically map rendered-page layout metrics into PhishMMF image_features."""
    visible_forms = int(snapshot.get("visible_forms", 0))
    password_inputs = int(snapshot.get("password_inputs", 0))
    card_inputs = int(snapshot.get("card_inputs", 0))
    visible_links = int(snapshot.get("suspicious_links", 0))
    popup_count = int(snapshot.get("popup_overlays", 0))
    total_elements = int(snapshot.get("total_elements", 0))
    visible_text = str(snapshot.get("visible_text", ""))

    text_l = visible_text.lower()
    found_keywords = sorted({kw for kw in VISUAL_KEYWORDS if kw in text_l})
    login_detected = password_inputs > 0 or ("password" in text_l and visible_forms > 0)
    bank_card_detected = card_inputs > 0 or bool(CARD_PATTERNS.search(text_l))
    element_complexity = round(min(100.0, total_elements / 10.0), 2)

    suspicious_visual_elements = (
        int(login_detected)
        + int(bank_card_detected)
        + min(3, popup_count)
        + (1 if len(found_keywords) >= 3 else 0)
    )
    visual_risk = round(min(100.0, suspicious_visual_elements * 18.0 + len(found_keywords) * 4.0), 2)

    return {
        "layout": {
            "contains_login_form": login_detected,
            "contains_bank_card_input": bank_card_detected,
            "form_present": visible_forms > 0,
            "login_form_detected": login_detected,
            "element_complexity": element_complexity,
        },
        "visual_similarity": {
            "suspicious_ui_layout": (popup_count > 0 and login_detected) or bank_card_detected,
        },
        "risk_elements": {
            "suspicious_links": visible_links,
            "contains_suspicious_popup": popup_count > 0,
            "suspicious_visual_elements": suspicious_visual_elements,
            "visual_phishing_risk": visual_risk,
            "image_text_keywords": found_keywords,
        },
    }


def capture_and_extract_visual_features(
    url: str,
    timeout_ms: int = 8000,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Render URL in headless Chromium with SSRF request interception and extract image_features."""
    errors: dict[str, str] = {}
    if not url or not url.strip():
        return {}, errors

    try:
        validate_url_safety(url, resolve_dns=True)
    except SSRFBlockedError as exc:
        errors["screenshot_ssrf"] = str(exc)
        return {}, errors

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        errors["screenshot_runtime"] = "Playwright is not installed."
        return {}, errors

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": 1280, "height": 800},
                accept_downloads=False,
                user_agent="PhishMMF-VisualScanner/1.0",
            )
            page = context.new_page()

            # Block any sub-request or redirect pointing to private/internal/unsafe targets
            def _guard_route(route: Any) -> None:
                req_url = route.request.url
                try:
                    validate_url_safety(req_url, resolve_dns=False)
                    route.continue_()
                except SSRFBlockedError:
                    route.abort()

            page.route("**/*", _guard_route)
            page.goto(url.strip(), wait_until="domcontentloaded", timeout=timeout_ms)

            # Re-validate final landed URL after any client-side/HTTP redirect
            validate_url_safety(page.url, resolve_dns=True)

            snapshot = page.evaluate(
                """() => {
                    const isVisible = (el) => {
                        const s = window.getComputedStyle(el);
                        return s.display !== 'none' && s.visibility !== 'hidden' && el.offsetWidth > 0 && el.offsetHeight > 0;
                    };
                    const forms = Array.from(document.querySelectorAll('form')).filter(isVisible);
                    const inputs = Array.from(document.querySelectorAll('input')).filter(isVisible);
                    const passwordInputs = inputs.filter(i => (i.type || '').toLowerCase() === 'password');
                    const cardInputs = inputs.filter(i => /card|cvv|cvc|cc-number/i.test((i.name || '') + ' ' + (i.id || '') + ' ' + (i.placeholder || '')));
                    const overlays = Array.from(document.querySelectorAll('div, section, dialog')).filter(el => {
                        const s = window.getComputedStyle(el);
                        return isVisible(el) && (s.position === 'fixed' || s.position === 'sticky') && parseInt(s.zIndex || '0', 10) >= 100;
                    });
                    const susLinks = Array.from(document.querySelectorAll('a[href]')).filter(a => /login|verify|secure|account|auth|password/i.test(a.href)).length;
                    return {
                        visible_forms: forms.length,
                        password_inputs: passwordInputs.length,
                        card_inputs: cardInputs.length,
                        popup_overlays: overlays.length,
                        suspicious_links: susLinks,
                        total_elements: document.querySelectorAll('*').length,
                        visible_text: (document.body ? document.body.innerText : '').slice(0, 4000)
                    };
                }"""
            )
            browser.close()
        return build_image_features_from_dom_snapshot(snapshot), errors
    except SSRFBlockedError as exc:
        errors["screenshot_ssrf"] = str(exc)
        return {}, errors
    except Exception as exc:
        errors["screenshot_capture"] = f"Visual capture failed: {exc}"
        return {}, errors
