"""Ensure input AnnData has stable gene_name / ensembl_id columns and symbol var_names."""

from __future__ import annotations

from collections.abc import Sequence
import logging
import re
from typing import Any

import anndata as ad

logger = logging.getLogger(__name__)

_ENSEMBL_ID_PATTERN = re.compile(r"^ENS[A-Z]*G\d+(?:\.\d+)?$")

_GENE_NAME_CANDIDATES = (
    "gene_name",
    "gene_names",
    "gene_symbol",
    "gene_symbols",
    "symbol",
    "feature_name",
    "name",
)

_ENSEMBL_ID_CANDIDATES = (
    "ensembl_id",
    "ensembl_gene_id",
    "gene_id",
    "gene_ids",
    "feature_id",
    "id",
)


def first_existing_var_column(adata: ad.AnnData, candidates: Sequence[str]) -> str | None:
    return next((column for column in candidates if column in adata.var), None)


def looks_like_ensembl_ids(values: Sequence[Any]) -> bool:
    values = [str(value) for value in values]
    return bool(values) and all(_ENSEMBL_ID_PATTERN.match(value) for value in values)


def ensure_gene_metadata(
    adata: ad.AnnData,
    *,
    gene_name_column: str = "gene_name",
    ensembl_id_column: str = "ensembl_id",
) -> None:
    """Ensure stable gene name and Ensembl ID columns exist in ``adata.var``."""
    if gene_name_column not in adata.var:
        source = first_existing_var_column(adata, _GENE_NAME_CANDIDATES)
        adata.var[gene_name_column] = (
            adata.var[source].astype(str).to_numpy() if source else adata.var_names.astype(str)
        )
        logger.info(
            "Added var[%s] from %s",
            gene_name_column,
            f"var[{source}]" if source else "var_names",
        )

    if ensembl_id_column in adata.var:
        return

    source = first_existing_var_column(adata, _ENSEMBL_ID_CANDIDATES)
    if source:
        adata.var[ensembl_id_column] = adata.var[source].astype(str).to_numpy()
        logger.info("Added var[%s] from var[%s]", ensembl_id_column, source)
        return

    if looks_like_ensembl_ids(adata.var_names):
        adata.var[ensembl_id_column] = adata.var_names.astype(str)
        logger.info("Added var[%s] from var_names", ensembl_id_column)
        return

    raise ValueError(
        "Could not infer Ensembl gene IDs. Add an `ensembl_id` column to `adata.var`, "
        "or provide one of: ensembl_gene_id, gene_id, gene_ids, feature_id, id."
    )


def set_var_names_to_gene_names(
    adata: ad.AnnData,
    *,
    gene_name_column: str = "gene_name",
) -> None:
    """Use gene symbols as AnnData variable names for embedding-ready outputs."""
    if gene_name_column not in adata.var:
        raise ValueError(f"Cannot set var_names: adata.var['{gene_name_column}'] is missing")

    gene_names = adata.var[gene_name_column].astype(str)
    invalid = adata.var[gene_name_column].isna() | (gene_names.str.strip() == "")
    if invalid.any():
        raise ValueError(
            f"Cannot set var_names: adata.var['{gene_name_column}'] contains "
            f"{int(invalid.sum())} missing or empty gene names"
        )

    adata.var_names = gene_names.to_numpy()


def require_gene_metadata(
    adata: ad.AnnData,
    *,
    gene_name_column: str = "gene_name",
    ensembl_id_column: str = "ensembl_id",
) -> None:
    """Fail fast if ``make precheck`` has not been applied to this AnnData."""
    missing = [
        col for col in (gene_name_column, ensembl_id_column) if col not in adata.var.columns
    ]
    if missing:
        raise ValueError(
            f"Input AnnData is missing var columns {missing}. "
            "Run `make precheck INPUT=...` (or INPUT_DIR=...) before manipulate."
        )

    gene_names = adata.var[gene_name_column].astype(str)
    if not (adata.var_names.astype(str) == gene_names.to_numpy()).all():
        raise ValueError(
            f"adata.var_names must match adata.var[{gene_name_column!r}]. "
            "Run `make precheck INPUT=...` before manipulate."
        )


def prepare_input_adata(
    adata: ad.AnnData,
    *,
    gene_name_column: str = "gene_name",
    ensembl_id_column: str = "ensembl_id",
) -> None:
    """Apply gene-metadata precheck transforms in place."""
    ensure_gene_metadata(
        adata,
        gene_name_column=gene_name_column,
        ensembl_id_column=ensembl_id_column,
    )
    set_var_names_to_gene_names(adata, gene_name_column=gene_name_column)
    adata.uns["scfm_precheck"] = {
        "gene_name_column": gene_name_column,
        "ensembl_id_column": ensembl_id_column,
        "var_names": gene_name_column,
    }
