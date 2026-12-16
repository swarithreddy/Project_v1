"""Phase 2A: Align all.jsonl, deduplicate, and generate Protocol A & Protocol B splits."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

from shared.aligner import FeatureAligner
from shared.preprocessing import (
    build_campaign_groups,
    build_domain_groups,
    deduplicate_aligned,
    make_stratified_group_splits,
)

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def summarize_split(name: str, y: np.ndarray, tr: np.ndarray, va: np.ndarray, te: np.ndarray, groups: np.ndarray) -> dict:
    info = {
        "unique_groups": int(len(set(groups))),
        "train": {"n": int(len(tr)), "phish_rate": round(float(y[tr].mean()), 4)},
        "val": {"n": int(len(va)), "phish_rate": round(float(y[va].mean()), 4)},
        "test": {"n": int(len(te)), "phish_rate": round(float(y[te].mean()), 4)},
    }
    print(f"\n[{name}] unique_groups={info['unique_groups']}")
    for split_name in ("train", "val", "test"):
        s = info[split_name]
        print(f"  {split_name:5s}: n={s['n']:5d} ({s['n']/len(y)*100:5.1f}%) | phish_rate={s['phish_rate']:.4f}")
    return info


def main() -> None:
    aligner = FeatureAligner()
    with zipfile.ZipFile(RAW_DIR / "all.zip", "r") as zf:
        with zf.open("all.jsonl") as f:
            records = [json.loads(ln) for ln in f.read().decode("utf-8").splitlines() if ln.strip()]

    X_228d = np.load(RAW_DIR / "email_phishing_features_228d.npy").astype(np.float32)
    raw_y = np.load(RAW_DIR / "email_phishing_labels.npy").astype(np.int32)
    # PhishMMF email_phishing_labels.npy encodes 0=phishing, 1=legitimate -> normalize to 1=phishing, 0=legitimate
    y = (1 - raw_y).astype(np.int32)

    print("Aligning 11,836 records via FeatureAligner...")
    X_aligned = aligner.transform_batch(records)

    cta_idx = aligner.output_columns.index("text_features.content.contains_phishing_call_to_action")
    assert float(y[X_aligned[:, cta_idx] == 1].mean()) > 0.70, "Label polarity check failed: expected 1=phishing!"

    X_aligned, X_228d, y, kept_records, dedup_stats = deduplicate_aligned(X_aligned, X_228d, y, records)
    print("Deduplication summary:", dedup_stats)

    camp_groups = build_campaign_groups(kept_records)
    dom_groups = build_domain_groups(kept_records)

    tr_a, va_a, te_a = make_stratified_group_splits(y, camp_groups, seed=42)
    tr_b, va_b, te_b = make_stratified_group_splits(y, dom_groups, seed=42)

    summary = {
        "deduplication": dedup_stats,
        "aligned_shape": list(X_aligned.shape),
        "benchmark_228d_shape": list(X_228d.shape),
        "protocol_a_campaign": summarize_split("Protocol A (Campaign-Grouped)", y, tr_a, va_a, te_a, camp_groups),
        "protocol_b_domain": summarize_split("Protocol B (Domain-Disjoint)", y, tr_b, va_b, te_b, dom_groups),
    }

    np.savez_compressed(
        OUT_DIR / "dataset_splits.npz",
        X_aligned=X_aligned,
        X_228d=X_228d,
        y=y,
        train_a=tr_a,
        val_a=va_a,
        test_a=te_a,
        train_b=tr_b,
        val_b=va_b,
        test_b=te_b,
    )
    (OUT_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved splits to {OUT_DIR / 'dataset_splits.npz'} and summary to {OUT_DIR / 'split_summary.json'}")


if __name__ == "__main__":
    main()
