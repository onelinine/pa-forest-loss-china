#!/usr/bin/env python
"""
Assemble the Zenodo deposit for this study.

Builds a staging tree containing exactly the files that belong in the data record,
writes a manifest and (optionally) SHA-256 checksums. Uses hard links so staging costs
almost no extra disk space on the same volume.

    python tools/make_zenodo_package.py --data-root "D:/pa_data" --out zenodo_staging
    python tools/make_zenodo_package.py --data-root "D:/pa_data" --out zenodo_staging --hash
    python tools/make_zenodo_package.py --data-root "D:/pa_data" --dry-run

Then upload the contents of ``zenodo_staging/dataset/`` to Zenodo as one record.
Folders drag-and-drop in the Zenodo web UI; the API needs one request per file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: (source, destination-inside-record, description)
#: source paths are relative to --data-root unless they start with "repo:"
DATASET_FILES = [
    ("feature_engineering_20260414_103528/ml_features_final_20260414_103528.parquet",
     "tables/ml_features_final_20260414_103528.parquet",
     "Pixel-year feature table, 41,646,936 rows x 61 columns. Input to Figures 2 and 4."),
    ("feature_engineering_20260414_103528/ml_features_final_with_province_pa_methodA_20260420_220215.parquet",
     "tables/ml_features_final_with_province_pa_methodA.parquet",
     "Main analysis table, 41,646,936 rows x 69 columns. Adds province and reserve "
     "attributes and the per-pixel zone assignment. Input to Figures 3, 5, 6 and S4."),
    ("feature_engineering_20260414_103528/causal_matching_pixel_v4_1_20260512_145136/matched_sample_PSM.parquet",
     "matching/matched_sample_PSM.parquet",
     "1:1 nearest-neighbour PSM sample, caliper 0.2 SD of the logit propensity score."),
    ("feature_engineering_20260414_103528/causal_matching_pixel_v4_1_20260512_145136/matched_sample_CEM.parquet",
     "matching/matched_sample_CEM.parquet",
     "Coarsened exact matching sample."),
    ("feature_engineering_20260414_103528/xgb_dirC_v45113_pa_strat_20260512_171134/pixel_level_features.parquet",
     "xgboost/pixel_level_features.parquet",
     "Model input table for the six XGBoost classifiers."),
]

#: directories copied with a name filter (only analytical outputs, not preview figures)
DATASET_DIRS = [
    ("feature_engineering_20260414_103528/xgb_dirC_v45113_pa_strat_20260512_171134",
     "xgboost",
     ("*.json", "*.csv", "*.txt"),
     "Trained XGBoost models (JSON), cross-validation metrics and SHAP importance tables."),
]

REPO_DIRS = [
    ("data_summary", "summary", "Every number plotted in Figures 1-6."),
    ("metadata", "metadata", "Table S1 covariates with GEE asset IDs; data citations."),
]

TOTAL_LIMIT_GB = 50  # Zenodo per-record limit


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024
    return f"{n:.1f} TB"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path,
                    help="folder holding feature_engineering_20260414_103528/")
    ap.add_argument("--out", type=Path, default=REPO / "zenodo_staging",
                    help="staging folder (default: <repo>/zenodo_staging)")
    ap.add_argument("--hash", action="store_true",
                    help="compute SHA-256 (reads every byte; slow on ~11 GB)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan without touching the filesystem")
    args = ap.parse_args()

    data_root: Path = args.data_root
    if not data_root.is_dir():
        print(f"error: --data-root {data_root} is not a directory", file=sys.stderr)
        return 2

    plan: list[tuple[Path, str, str]] = []
    missing: list[Path] = []

    for rel, dest, desc in DATASET_FILES:
        src = data_root / rel
        (plan if src.exists() else missing).append(
            (src, dest, desc) if src.exists() else src)

    for rel_dir, dest_dir, pattern, desc in DATASET_DIRS:
        base = data_root / rel_dir
        if not base.is_dir():
            missing.append(base)
            continue
        for pat in pattern:
            for src in sorted(base.rglob(pat)):
                dest = f"{dest_dir}/{src.relative_to(base).as_posix()}"
                plan.append((src, dest, desc))

    for rel_dir, dest_dir, desc in REPO_DIRS:
        base = REPO / rel_dir
        if not base.is_dir():
            missing.append(base)
            continue
        for src in sorted(base.glob("*.csv")):
            plan.append((src, f"{dest_dir}/{src.name}", desc))

    if missing:
        print("missing inputs:", file=sys.stderr)
        for m in missing:
            print(f"  {m}", file=sys.stderr)
        return 1

    total = sum(src.stat().st_size for src, _, _ in plan)
    print(f"{len(plan)} files, {human(total)}")
    if total > TOTAL_LIMIT_GB * 1024**3:
        print(f"warning: exceeds the {TOTAL_LIMIT_GB} GB Zenodo record limit", file=sys.stderr)

    if args.dry_run:
        for src, dest, _ in plan:
            print(f"  {human(src.stat().st_size):>10}  {dest}")
        return 0

    out = args.out.resolve()
    dataset_dir = out / "dataset"
    rows = []
    for src, dest, desc in plan:
        dst = dataset_dir / dest
        link_or_copy(src, dst)
        size = dst.stat().st_size
        digest = sha256(dst) if args.hash else ""
        rows.append({"path": dest, "bytes": size, "sha256": digest,
                     "description": desc, "source": str(src)})
        print(f"  {human(size):>10}  {dest}")

    with (out / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "bytes", "sha256", "description", "source"])
        w.writeheader()
        w.writerows(rows)

    if args.hash:
        with (out / "CHECKSUMS.sha256").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(f"{r['sha256']}  {r['path']}\n")

    print(f"\nstaged in {dataset_dir}")
    print(f"manifest: {out / 'manifest.csv'}")
    print("next: upload the contents of dataset/ to Zenodo, then fill the DOI into "
          "README.md and docs/ZENODO_UPLOAD.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
