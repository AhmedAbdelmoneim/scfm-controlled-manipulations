"""CLI: prepare input h5ad gene metadata before manipulate."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import anndata as ad

from scfm_controlled_manipulations.precheck.gene_metadata import prepare_input_adata

logger = logging.getLogger(__name__)

_H5AD_COMPRESSION = "gzip"


def _configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )


def _write_h5ad(adata: ad.AnnData, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(path, compression=_H5AD_COMPRESSION)


def precheck_file(
    input_path: Path,
    output_path: Path,
    *,
    gene_name_column: str,
    ensembl_id_column: str,
) -> None:
    logger.info("Precheck %s -> %s", input_path, output_path)
    adata = ad.read_h5ad(input_path)
    prepare_input_adata(
        adata,
        gene_name_column=gene_name_column,
        ensembl_id_column=ensembl_id_column,
    )
    _write_h5ad(adata, output_path)
    logger.info(
        "Wrote prepared AnnData (%d cells, %d genes) to %s",
        adata.n_obs,
        adata.n_vars,
        output_path,
    )


def _iter_input_h5ads(input_dir: Path) -> list[Path]:
    paths = sorted(p for p in input_dir.glob("*.h5ad") if p.is_file())
    if not paths:
        raise FileNotFoundError(f"No .h5ad files found under {input_dir}")
    return paths


def run_precheck(args: argparse.Namespace) -> None:
    gene_name_column = str(args.gene_name_column)
    ensembl_id_column = str(args.ensembl_id_column)

    if args.input is not None:
        input_path = Path(args.input)
        if args.in_place:
            output_path = input_path
        elif args.output is not None:
            output_path = Path(args.output)
        else:
            raise ValueError("Provide --output or --in-place with --input")
        precheck_file(
            input_path,
            output_path,
            gene_name_column=gene_name_column,
            ensembl_id_column=ensembl_id_column,
        )
        return

    if args.input_dir is not None:
        input_dir = Path(args.input_dir)
        paths = _iter_input_h5ads(input_dir)
        if args.in_place:
            for path in paths:
                precheck_file(
                    path,
                    path,
                    gene_name_column=gene_name_column,
                    ensembl_id_column=ensembl_id_column,
                )
            return
        if args.output_dir is None:
            raise ValueError("Provide --output-dir or --in-place with --input-dir")
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for path in paths:
            precheck_file(
                path,
                output_dir / path.name,
                gene_name_column=gene_name_column,
                ensembl_id_column=ensembl_id_column,
            )
        return

    raise ValueError("Provide --input or --input-dir")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare input AnnData for manipulate: ensure gene_name / ensembl_id "
            "columns and set var_names to gene symbols."
        )
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="Single input .h5ad")
    src.add_argument("--input-dir", type=Path, help="Directory of .h5ad files")
    parser.add_argument("--output", type=Path, help="Output .h5ad (with --input)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory (with --input-dir)",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite input file(s) instead of writing to --output / --output-dir",
    )
    parser.add_argument("--gene-name-column", default="gene_name")
    parser.add_argument("--ensembl-id-column", default="ensembl_id")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(str(args.log_level))
    run_precheck(args)


if __name__ == "__main__":
    main()
