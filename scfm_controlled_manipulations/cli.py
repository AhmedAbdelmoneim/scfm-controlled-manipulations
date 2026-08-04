"""Package CLI: manipulate, evaluate, evaluate-scib, evaluate-trajectory, umap."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_COMMANDS: dict[str, str] = {
    "manipulate": "Run interventions on input_h5ad",
    "evaluate": "Structure metrics (embedding) vs reference for each manipulation",
    "evaluate-scib": "scIB bio/batch metrics on reference embedding only (separate CSV)",
    "evaluate-trajectory": (
        "Trajectory inference metrics on reference embedding only (separate CSV)"
    ),
    "umap": "Reference-fit UMAP coords for every model/manipulation (Parquet)",
}


def _configure_logging(level: str = "INFO") -> None:
    class _FlushingStreamHandler(logging.StreamHandler):
        def emit(self, record: logging.LogRecord) -> None:
            super().emit(record)
            self.flush()

    handler = _FlushingStreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(processName)s] %(name)s: %(message)s")
    )
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        handlers=[handler],
        force=True,
    )
    for dependency_logger in ("httpx", "httpcore", "biothings", "biothings.client", "mygene"):
        logging.getLogger(dependency_logger).setLevel(logging.WARNING)


def _load_config(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _handlers() -> dict[str, Callable[[dict[str, Any]], None]]:
    from scfm_controlled_manipulations.evaluation.run import run_evaluate
    from scfm_controlled_manipulations.evaluation.run_scib import run_evaluate_scib
    from scfm_controlled_manipulations.evaluation.run_trajectory import run_evaluate_trajectory
    from scfm_controlled_manipulations.evaluation.run_umap import run_umap
    from scfm_controlled_manipulations.interventions.run import run_manipulate

    return {
        "manipulate": run_manipulate,
        "evaluate": run_evaluate,
        "evaluate-scib": run_evaluate_scib,
        "evaluate-trajectory": run_evaluate_trajectory,
        "umap": run_umap,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="scFM controlled manipulations")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in _COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = _load_config(args.config)
    _configure_logging(str(cfg.get("log_level", "INFO")))
    logger.info("Loaded config from %s", args.config)
    _handlers()[args.command](cfg)
