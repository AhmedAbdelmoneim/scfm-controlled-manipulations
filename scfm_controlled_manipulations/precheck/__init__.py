"""Input AnnData precheck (gene metadata / var_names) before manipulate."""

from scfm_controlled_manipulations.precheck.gene_metadata import (
    ensure_gene_metadata,
    prepare_input_adata,
    require_gene_metadata,
    set_var_names_to_gene_names,
)

__all__ = [
    "ensure_gene_metadata",
    "prepare_input_adata",
    "require_gene_metadata",
    "set_var_names_to_gene_names",
]
