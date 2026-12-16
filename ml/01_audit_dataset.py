"""Phase 1: PhishMMF Dataset Audit."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def inspect_features(npy_path: Path) -> dict[str, Any]:
    print(f"\n=== 1. Features: {npy_path.name} ===")
    arr = np.load(npy_path, allow_pickle=True)
    print(f"Shape: {arr.shape} | Dtype: {arr.dtype}")

    n_rows, n_cols = arr.shape
    is_float = np.issubdtype(arr.dtype, np.floating)
    nan_count = int(np.isnan(arr).sum()) if is_float else 0
    inf_count = int(np.isinf(arr).sum()) if is_float else 0

    binary_cols, constant_cols, neg1_cols = [], [], []
    for i in range(n_cols):
        col = arr[:, i]
        valid = col[~np.isnan(col)] if is_float else col
        uniq = np.unique(valid)
        if len(uniq) <= 1:
            constant_cols.append(i)
        if len(uniq) == 2 and set(uniq.tolist()).issubset({0, 1, 0.0, 1.0}):
            binary_cols.append(i)
        if -1 in uniq or -1.0 in uniq:
            neg1_cols.append(i)

    unique_rows = np.unique(np.nan_to_num(arr, nan=-999999.0), axis=0).shape[0]
    dupes = n_rows - unique_rows

    print(f"NaN count: {nan_count} | Inf count: {inf_count} | Exact duplicate rows: {dupes}/{n_rows}")
    print(f"Global min: {np.nanmin(arr):.4f} | Global max: {np.nanmax(arr):.4f}")
    print(f"Constant cols ({len(constant_cols)}): {constant_cols[:15]}")
    print(f"Binary 0/1 cols ({len(binary_cols)}): first 8={binary_cols[:8]}, last 8={binary_cols[-8:]}")
    print(f"Cols with -1 sentinel ({len(neg1_cols)}): {neg1_cols[:15]}")

    print("\nFirst 6 columns summary:")
    for i in range(min(6, n_cols)):
        col = arr[:, i]
        valid = col[~np.isnan(col)] if is_float else col
        print(f"  Col {i:3d}: min={np.min(valid):.3f}, max={np.max(valid):.3f}, mean={np.mean(valid):.3f}, uniq[:5]={np.unique(valid)[:5].tolist()}")

    print("\nLast 6 columns summary:")
    for i in range(max(0, n_cols - 6), n_cols):
        col = arr[:, i]
        valid = col[~np.isnan(col)] if is_float else col
        print(f"  Col {i:3d}: min={np.min(valid):.3f}, max={np.max(valid):.3f}, mean={np.mean(valid):.3f}, uniq[:5]={np.unique(valid)[:5].tolist()}")

    return {
        "shape": [n_rows, n_cols],
        "dtype": str(arr.dtype),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "exact_duplicate_rows": dupes,
        "constant_cols": constant_cols,
        "binary_cols_count": len(binary_cols),
        "binary_cols_tail": binary_cols[-8:],
    }


def inspect_labels(npy_path: Path) -> dict[str, Any]:
    print(f"\n=== 2. Labels: {npy_path.name} ===")
    y = np.load(npy_path, allow_pickle=True)
    vals, counts = np.unique(y, return_counts=True)
    dist = {str(v): int(c) for v, c in zip(vals, counts)}
    print(f"Shape: {y.shape} | Dtype: {y.dtype} | Distribution: {dist}")
    return {"shape": list(y.shape), "dtype": str(y.dtype), "distribution": dist}


def inspect_csv(csv_path: Path) -> dict[str, Any]:
    print(f"\n=== 3. CSV: {csv_path.name} ===")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst 5 rows:")
    print(df.head(5).to_string())
    return {"shape": list(df.shape), "columns": list(df.columns)}


def inspect_zips() -> dict[str, Any]:
    print("\n=== 4. ZIP Archives (peek inside without extracting) ===")
    zip_summary = {}
    for zp in sorted(RAW_DIR.glob("*.zip")):
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            zip_summary[zp.name] = {"file_count": len(names), "sample_files": names[:5]}
            print(f"  {zp.name}: {len(names)} entries | sample={names[:3]}")
    return zip_summary


def main() -> None:
    report = {
        "features": inspect_features(RAW_DIR / "email_phishing_features_228d.npy"),
        "labels": inspect_labels(RAW_DIR / "email_phishing_labels.npy"),
        "all_csv": inspect_csv(RAW_DIR / "all.csv"),
        "zips": inspect_zips(),
    }
    report_path = OUT_DIR / "audit_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved audit report to {report_path}")


if __name__ == "__main__":
    main()
