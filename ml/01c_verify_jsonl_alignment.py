"""Verify 11,837 vs 11,836 row difference and modality presence in all.jsonl."""

import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

RAW_DIR = Path("data/raw")
MODALITIES = [
    "text_features",
    "url_intelligence_features",
    "image_features",
    "website_features",
]

with zipfile.ZipFile(RAW_DIR / "all.zip", "r") as zf:
    with zf.open("all.jsonl") as f:
        raw_lines = f.read().decode("utf-8").splitlines()

non_empty = [ln for ln in raw_lines if ln.strip()]
print(f"Total lines: {len(raw_lines)} | Non-empty lines: {len(non_empty)}")

records = []
bad_lines = []
for idx, ln in enumerate(non_empty):
    try:
        obj = json.loads(ln)
        if not isinstance(obj, dict) or not any(m in obj for m in MODALITIES):
            bad_lines.append((idx, str(obj)[:120]))
        else:
            records.append(obj)
    except Exception as e:
        bad_lines.append((idx, f"JSONError: {e}"))

print(f"Valid modality records: {len(records)} | Unusual/bad lines: {len(bad_lines)}")
for b in bad_lines[:5]:
    print("  Unusual line:", b)

# Check first and last record keys and whether any label/id/source key exists anywhere
all_top_keys = Counter()
mask_counts = Counter()
empty_records = 0
for r in records:
    for k in r.keys():
        all_top_keys[k] += 1
    mask = tuple(1 if (isinstance(r.get(m), dict) and len(r[m]) > 0) else 0 for m in MODALITIES)
    mask_counts[mask] += 1
    if sum(mask) == 0:
        empty_records += 1

print("\nAll top-level keys across all.jsonl:", dict(all_top_keys))
print(f"Completely empty records (mask 0000): {empty_records}")
print("\n4-bit Modality Mask distribution (Text, URL, Image, Website):")
for mask, cnt in mask_counts.most_common():
    bits = "".join(map(str, mask))
    print(f"  {bits}: {cnt:5d} ({cnt / len(records) * 100:5.2f}%)")

# Compare first record's subject.urgency_level against .npy Col 0 to check row alignment
X = np.load(RAW_DIR / "email_phishing_features_228d.npy")
y = np.load(RAW_DIR / "email_phishing_labels.npy")
print(f"\n.npy shapes -> X: {X.shape}, y: {y.shape}")
print("First 5 records' subject.urgency_level vs X[:5, 0] and y[:5]:")
for i in range(5):
    urg = records[i].get("text_features", {}).get("subject", {}).get("urgency_level")
    print(f"  Row {i}: urgency={str(urg):10s} | X[i,0]={X[i, 0]:.4f} | y[i]={y[i]}")

print("\nLast 3 records' subject.urgency_level vs X[-3:, 0] and y[-3:]:")
for offset in [-3, -2, -1]:
    urg = records[offset].get("text_features", {}).get("subject", {}).get("urgency_level")
    print(f"  records[{offset}]: urgency={str(urg):10s} | X[{offset},0]={X[offset, 0]:.4f} | y[{offset}]={y[offset]}")
