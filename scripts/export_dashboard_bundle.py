#!/usr/bin/env python3
"""Export minimal dashboard bundles (Parquet + JSON) from SCEval dataset trees.

Reads evaluation CSVs and extracts intervention sweep parameters from manipulation
h5ads (``uns`` only). Does not copy h5ads or embeddings into the bundle.

Example::

  uv run python scripts/export_dashboard_bundle.py \\
    --source /path/to/results_or_dataset_tree \\
    --output data/dashboard_bundles
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "metrics_dashboard") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "metrics_dashboard"))

from metrics_dashboard.bundle import (  # noqa: E402
    export_dataset_bundle,
    resolve_dataset_dirs,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="SCEval dataset dir or parent containing multiple datasets",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_REPO_ROOT / "data" / "dashboard_bundles",
        help="Output root (one subdirectory per dataset)",
    )
    parser.add_argument(
        "--compression",
        default="zstd",
        choices=("zstd", "snappy", "gzip", "none"),
        help="Parquet compression (default: zstd)",
    )
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    compression = None if args.compression == "none" else args.compression

    pairs = resolve_dataset_dirs(source)
    if not pairs:
        print(f"No datasets found under {source}", file=sys.stderr)
        return 1

    output.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for dataset_id, dataset_root in pairs:
        try:
            out = export_dataset_bundle(
                dataset_id,
                dataset_root,
                output,
                compression=compression or "snappy",
            )
            import json

            manifest = json.loads((out / "manifest.json").read_text())
            print(
                f"{dataset_id}: {manifest['n_rows']:,} rows, "
                f"{len(manifest['models'])} models -> {out}"
            )
            written.append(out)
        except FileNotFoundError as exc:
            print(f"{dataset_id}: skip ({exc})", file=sys.stderr)

    if not written:
        return 1
    print(f"Exported {len(written)} dataset(s) to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
