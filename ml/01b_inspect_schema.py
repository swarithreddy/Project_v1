"""Inspect json_schema.py, all.csv (all 85 features), and all.jsonl inside all.zip."""

import json
import zipfile
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")

print("=== 1. all.csv (All 85 Atomic Features) ===")
df = pd.read_csv(RAW_DIR / "all.csv", encoding="utf-8")
for idx, row in df.iterrows():
    print(f"{idx:2d} | {row.iloc[0]} | missing={row.iloc[2]}")

print("\n=== 2. all.zip -> all.jsonl Structure ===")
with zipfile.ZipFile(RAW_DIR / "all.zip", "r") as zf:
    with zf.open("all.jsonl") as f:
        lines = f.read().decode("utf-8").splitlines()
print(f"Total JSONL records in all.jsonl: {len(lines)}")
sample = json.loads(lines[0])
print("Top-level keys:", list(sample.keys()))
for k, v in sample.items():
    if isinstance(v, dict):
        print(f"  {k}: dict with {len(v)} keys -> {list(v.keys())[:10]}")
    else:
        preview = str(v)[:100].replace("\n", " ")
        print(f"  {k}: {type(v).__name__} -> {preview}")

print("\n=== 3. Check 5 Source ZIPs Record Counts ===")
for name in ["CEAS_08_0.zip", "SpamAssasin_0.zip", "phishing_pot.zip", "datacon2023_1.zip", "datacon2023_2.zip"]:
    with zipfile.ZipFile(RAW_DIR / name, "r") as zf:
        inner = zf.namelist()[0]
        with zf.open(inner) as f:
            src_lines = f.read().decode("utf-8", errors="replace").splitlines()
        first = json.loads(src_lines[0])
        print(f"  {name} ({inner}): {len(src_lines)} records | keys={list(first.keys())}")
