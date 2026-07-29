import marimo

__generated_with = "0.23.5"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Manipulation schematic

    One panel per intervention used in the evaluation. Each bar is a gene’s
    expression in a toy cell; light ghost bars show the original profile under
    each corruption.
    """)
    return


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    def _find_repo_root() -> Path:
        candidates = []
        try:
            candidates.append(Path(__file__).resolve().parent)
            candidates.append(Path(__file__).resolve().parents[1])
        except NameError:
            pass
        cwd = Path.cwd().resolve()
        candidates.extend([cwd, *cwd.parents])
        for cand in candidates:
            if (cand / "data" / "test-datasets.csv").is_file() and (
                cand / "figures"
            ).is_dir():
                return cand
        for cand in candidates:
            if (cand / "data" / "test-datasets.csv").is_file():
                return cand
        return cwd

    repo_root = _find_repo_root()

    # Palette matched to the hand-drawn schematic
    COLOR_ORIGINAL = "#5D85A6"
    COLOR_MANIP = "#A65D6C"
    COLOR_GHOST = "#D9E2EB"

    # Irregular expression profile (9 genes, like the reference schematic)
    genes = np.array([6.8, 9.0, 4.2, 7.6, 5.5, 8.3, 3.1, 5.8, 7.1], dtype=float)

    def downsample(x, fraction=0.55):
        return x * fraction

    def gene_dropout(x, rate=0.3, seed=0):
        local = np.random.default_rng(seed)
        out = x.copy()
        drop = local.random(out.size) < rate
        if int(drop.sum()) < 2:
            drop[np.array([2, 5])] = True
        if int((~drop).sum()) < 1:
            drop[0] = False
        out[drop] = 0.0
        return out

    def poisson_resampling(x, seed=1):
        local = np.random.default_rng(seed)
        scale = 2.2
        draws = local.poisson(np.clip(x * scale, 0.1, None))
        return draws.astype(float) / scale

    def local_smoothing(x, alpha=0.55):
        padded = np.pad(x, 1, mode="edge")
        neigh = (padded[:-2] + padded[1:-1] + padded[2:]) / 3.0
        return (1.0 - alpha) * x + alpha * neigh

    panels = [
        ("Original", None, genes),
        ("Downsampling", genes, downsample(genes)),
        ("Gene dropout", genes, gene_dropout(genes)),
        ("Poisson resampling", genes, poisson_resampling(genes)),
        ("Local smoothing", genes, local_smoothing(genes)),
    ]

    def draw_panel(ax, original, manipulated):
        # Wide bars with visible gutters (center spacing > bar width)
        step = 1.35
        idx = np.arange(len(original)) * step
        width = 1.05
        if manipulated is None:
            ax.bar(idx, original, width=width, color=COLOR_ORIGINAL, linewidth=0)
        else:
            ax.bar(idx, original, width=width, color=COLOR_GHOST, linewidth=0, zorder=1)
            ax.bar(
                idx, manipulated, width=width, color=COLOR_MANIP, linewidth=0, zorder=2
            )
        ymax = float(original.max())
        if manipulated is not None:
            ymax = max(ymax, float(np.max(manipulated)))
        ax.set_xlim(idx[0] - width, idx[-1] + width)
        ax.set_ylim(0, ymax * 1.12)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_facecolor("white")

    # 180 mm wide; tight gutters between panels (like the reference grid)
    fig_w_in = 180.0 / 25.4
    fig_h_in = 28.0 / 25.4
    fig, axes = plt.subplots(
        1,
        5,
        figsize=(fig_w_in, fig_h_in),
        sharey=True,
        gridspec_kw={"wspace": 0.18},
    )
    for ax, (_title, ghost, values) in zip(axes, panels):
        if ghost is None:
            draw_panel(ax, values, None)
        else:
            draw_panel(ax, ghost, values)

    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.01, right=0.995, bottom=0.04, top=0.98, wspace=0.18)

    out_dir = repo_root / "figures" / "figure_1"
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "manipulation_schematic.svg"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor="white")
    fig
    return


if __name__ == "__main__":
    app.run()
