"""Deduplication and leakage-resistant group construction for PhishMMF."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def _stable_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def deduplicate_aligned(
    X_aligned: np.ndarray,
    X_228d: np.ndarray,
    y: np.ndarray,
    records: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], dict[str, int]]:
    """Remove exact duplicate feature vectors and drop any conflicting-label duplicates."""
    seen: dict[bytes, tuple[int, set[int]]] = {}
    for idx in range(len(y)):
        key = np.nan_to_num(X_aligned[idx], nan=-999999.0).tobytes()
        if key not in seen:
            seen[key] = (idx, {int(y[idx])})
        else:
            seen[key][1].add(int(y[idx]))

    keep_indices: list[int] = []
    conflicting = 0
    for first_idx, label_set in seen.values():
        if len(label_set) > 1:
            conflicting += 1
            continue
        keep_indices.append(first_idx)

    keep_indices.sort()
    idx_arr = np.array(keep_indices, dtype=np.int64)
    stats = {
        "original_rows": int(len(y)),
        "kept_rows": int(len(idx_arr)),
        "removed_exact_duplicates": int(len(y) - len(idx_arr) - conflicting),
        "removed_conflicting_label_groups": int(conflicting),
    }
    kept_records = [records[i] for i in keep_indices]
    return X_aligned[idx_arr], X_228d[idx_arr], y[idx_arr], kept_records, stats


def build_campaign_groups(records: list[dict[str, Any]]) -> np.ndarray:
    """Protocol A: Group emails sharing campaign-level text/sender signatures."""
    groups = []
    for i, rec in enumerate(records):
        tf = rec.get("text_features", {})
        subj = tf.get("subject", {})
        snd = tf.get("sender", {})
        cnt = tf.get("content", {})
        sig = (
            subj.get("urgency_level"),
            subj.get("sentiment_score"),
            snd.get("impersonation_type"),
            snd.get("email_address_anomalies"),
            cnt.get("word_count"),
            cnt.get("url_count"),
            cnt.get("text_complexity"),
            sorted(cnt.get("suspicious_keywords") or []),
        )
        # If text modality is completely absent, keep sample in its own group
        if all(v in (None, []) for v in sig):
            groups.append(f"singleton_text_{i}")
        else:
            groups.append("camp_" + _stable_hash(sig))
    return np.array(groups)


def build_domain_groups(records: list[dict[str, Any]]) -> np.ndarray:
    """Protocol B: Group samples sharing URL/infrastructure domain fingerprints."""
    groups = []
    for i, rec in enumerate(records):
        uf = rec.get("url_intelligence_features", {})
        basic = uf.get("basic", {})
        rep = uf.get("reputation_and_risk", {})
        wf_sec = rec.get("website_features", {}).get("security", {})
        sig = (
            basic.get("tld"),
            basic.get("domain_length"),
            basic.get("dot_count"),
            basic.get("subdomains_count"),
            rep.get("domain_age_days"),
            wf_sec.get("server_location"),
            wf_sec.get("domain_registration_country"),
        )
        if all(v is None for v in sig):
            groups.append(f"singleton_dom_{i}")
        else:
            groups.append("dom_" + _stable_hash(sig))
    return np.array(groups)


def make_stratified_group_splits(
    y: np.ndarray,
    groups: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create leakage-free ~70/15/15 train/val/test index splits via StratifiedGroupKFold."""
    n = len(y)
    all_idx = np.arange(n)

    # Step 1: 70% train vs 30% temp (use 10 folds -> 3 folds = 30%)
    sgkf_outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = list(sgkf_outer.split(all_idx, y, groups))
    temp_idx = np.concatenate([folds[0][1], folds[1][1], folds[2][1]])
    train_idx = np.setdiff1d(all_idx, temp_idx)

    # Step 2: Split 30% temp into 15% val and 15% test (2 folds)
    sgkf_inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    val_rel, test_rel = next(sgkf_inner.split(temp_idx, y[temp_idx], groups[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    # Hard assertion: zero group leakage
    g_train = set(groups[train_idx])
    g_val = set(groups[val_idx])
    g_test = set(groups[test_idx])
    assert g_train.isdisjoint(g_val), "Group leakage detected between train and val!"
    assert g_train.isdisjoint(g_test), "Group leakage detected between train and test!"
    assert g_val.isdisjoint(g_test), "Group leakage detected between val and test!"

    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)
