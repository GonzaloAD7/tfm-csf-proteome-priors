"""Figure and summary table of the masks (outcome-free, pre-G0).

Reads the composition config ``configs/mask_figures.yaml`` and, with
:mod:`tfm.data.mask_description`, describes the masks built by
``05_build_masks.py``:

* ``reports/figures/stage3_masks_v1.pdf``, four panels: (a) node sizes of
  the 2,146 pathways before the dedup, of ``expert_tau1`` (K = 576) and of
  ``expert_tau08``; (b) proteins per degree stratum of the primary control
  (degree = nodes per protein); (c) share of the expert connections that
  every control mask keeps (permuted, strict, uniform, Curveball); (d) the
  Jaccard of the expert's overlapping node pairs (Jaccard > 0.2) in one
  permuted and one Curveball mask;
* ``reports/tables/mask_summary.csv``: one row per mask or control family;
* ``reports/logs/mask_figures.txt``: the numbers of the figure and their
  check against the expected values of the config and the mask audit log.

Inputs: the mask files and their manifest (every file sha256-checked), the
pathway mask of ``03_map_pathways.py`` and its metadata, and
``masks_audit.txt``. Metadata
only: no patient value, no outcome.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import matplotlib

matplotlib.use("Agg")  # noqa: E402 — headless backend before pyplot import.
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402
from omegaconf import DictConfig  # noqa: E402

from tfm.data.mask_description import (  # noqa: E402
    control_summary,
    pair_jaccards,
    strata_table,
    summary_row,
)
from tfm.data.masks import node_sizes, sha256_file  # noqa: E402
from tfm.data.pathways import UNASSIGNED_NODE_ID  # noqa: E402
from tfm.utils.io import ensure_dir  # noqa: E402
from tfm.utils.logging import get_logger  # noqa: E402
from tfm.utils.seeds import set_all_seeds  # noqa: E402

logger = get_logger(__name__)

# Palette of the thesis figures (as in the dominant-axis figure).
_EXPERT_COLOR = "#2a78d6"
_PERM_COLOR = "#eb6834"
_OTHER_COLOR = "#898781"
_BAND_COLOR = "#c3c2b7"
_INK = "#0b0b0b"
_INK_2 = "#52514e"
_GRID = "#e1e0d9"
_WIDTH_IN = 5.9  # text width of the thesis (A4, 3 cm margins)

_FAMILY_LABELS = {
    "perm": "Permutada",
    "perm_strict": "Estricta",
    "perm_uniform": "Uniforme",
    "curveball": "Curveball",
}


def _resolve_git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _int(n: float) -> str:
    """Integer with a point as thousands separator (Spanish style)."""
    return f"{int(round(n)):,}".replace(",", ".")


def _dec(x: float, decimals: int) -> str:
    return f"{x:.{decimals}f}".replace(".", ",")


# -----------------------------------------------------------------------------
# Inputs.
# -----------------------------------------------------------------------------


def load_masks(cfg_mf: DictConfig) -> dict[str, Any]:
    """Load every mask the figure needs, each checked against the manifest."""
    masks_dir = Path(cfg_mf.masks_dir)
    manifest = pd.read_csv(masks_dir / "manifest.csv")
    sha = dict(zip(manifest["file"], manifest["sha256"], strict=True))

    def load(file: str) -> sp.csr_matrix:
        path = masks_dir / file
        if sha256_file(path) != sha[file]:
            raise ValueError(f"{file} differs from its sha256 in manifest.csv.")
        return sp.load_npz(path).tocsr()

    expert = load(f"{cfg_mf.expert}.npz")
    variant = load(f"{cfg_mf.expert_variant}.npz")
    unassigned_file = "unassigned_rows.npy"
    if sha256_file(masks_dir / unassigned_file) != sha[unassigned_file]:
        raise ValueError(f"{unassigned_file} differs from its sha256 in manifest.csv.")
    unassigned = np.load(masks_dir / unassigned_file)

    families: dict[str, dict[str, sp.csr_matrix]] = {}
    for kind in cfg_mf.families:
        rows = manifest[manifest["kind"] == kind].sort_values("seed")
        families[str(kind)] = {
            Path(f).stem: load(str(f)) for f in rows["file"].tolist()
        }

    meta = pd.read_parquet(cfg_mf.pathway_meta_parquet)
    full = sp.load_npz(cfg_mf.pathway_mask_npz).tocsc()
    keep = np.asarray(meta.index.astype(str) != UNASSIGNED_NODE_ID)
    pathways = full[:, np.flatnonzero(keep)].tocsr()
    return {
        "expert": expert,
        "variant": variant,
        "unassigned": unassigned,
        "families": families,
        "pathways": pathways,
    }


def parse_masks_audit(text: str) -> dict[str, dict[str, float]]:
    """Mask count, strata and mean "frac kept" per family from masks_audit.txt."""
    out: dict[str, dict[str, float]] = {}
    pattern = re.compile(
        r"^\s+(\w+): (\d+) masks, strata (\S+)\n\s+frac kept\s+([0-9.]+)", re.M
    )
    for kind, n_masks, strata, frac in pattern.findall(text):
        out[kind] = {
            "n_masks": float(n_masks),
            "n_strata": float(strata) if strata != "-" else float("nan"),
            "frac_kept_mean": float(frac),
        }
    return out


# -----------------------------------------------------------------------------
# Figure.
# -----------------------------------------------------------------------------


def _comma(decimals: int) -> FuncFormatter:
    return FuncFormatter(lambda v, _pos: _dec(v, decimals))


def _style(ax: Any, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_BAND_COLOR)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=_INK_2, labelsize=7, length=3, width=0.6)
    ax.grid(True, axis=grid_axis, color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _title(ax: Any, text: str) -> None:
    ax.set_title(text, loc="left", color=_INK, fontsize=8)


def _ecdf(ax: Any, values: np.ndarray, **kwargs: Any) -> None:
    x = np.sort(values)
    y = np.arange(1, x.size + 1) / x.size
    ax.step(x, y, where="post", **kwargs)


def draw_figure(
    panels: Mapping[str, Any], path: Path, preview_dir: Path | None
) -> None:
    """Four panels of the masks (see the module docstring)."""
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7.5})
    fig, axes = plt.subplots(2, 2, figsize=(_WIDTH_IN, 5.2), constrained_layout=True)
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # (a) Node sizes.
    for key, color, style in (
        ("pathways", _OTHER_COLOR, "-"),
        ("expert", _EXPERT_COLOR, "-"),
        ("variant", _EXPERT_COLOR, (0, (3, 2))),
    ):
        sizes = panels["sizes"][key]
        label = (
            f"{panels['size_labels'][key]} ({_int(sizes.size)}; "
            f"mediana {_dec(float(np.median(sizes)), 0)})"
        )
        _ecdf(ax_a, sizes, color=color, linestyle=style, linewidth=1.5, label=label)
    ax_a.set_xscale("log")
    ticks = [5, 10, 20, 50, 100, 200]
    ax_a.xaxis.set_major_locator(FixedLocator(ticks))
    ax_a.xaxis.set_minor_locator(NullLocator())
    ax_a.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax_a.set_xlim(4.5, 220)
    ax_a.set_ylim(0, 1.02)
    ax_a.yaxis.set_major_formatter(_comma(1))
    ax_a.set_xlabel("Proteínas por nodo (escala log)", color=_INK_2)
    ax_a.set_ylabel("Proporción acumulada de nodos", color=_INK_2)
    ax_a.legend(
        loc="upper left",
        frameon=False,
        fontsize=6.3,
        labelcolor=_INK_2,
        handlelength=1.6,
        borderaxespad=0.2,
    )
    _title(ax_a, "a  Tamaño de los nodos")
    _style(ax_a, grid_axis="both")

    # (b) Degree strata of the primary control.
    strata = panels["strata"]
    labels = [
        (
            f"{r.degree_min}"
            if r.degree_min == r.degree_max
            else f"{r.degree_min}–{r.degree_max}"
        )
        for r in strata.itertuples()
    ]
    x = np.arange(len(strata))
    ax_b.bar(x, strata["n_proteins"], width=0.75, color=_EXPERT_COLOR, linewidth=0)
    ax_b.axhline(
        panels["min_stratum"], color=_INK_2, linewidth=0.8, linestyle=(0, (2, 2))
    )
    ax_b.set_xticks(x, labels, rotation=45, ha="right", rotation_mode="anchor")
    ax_b.set_xlim(-0.6, len(strata) - 0.4)
    ax_b.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: _int(v)))
    ax_b.set_xlabel("Grado (nodos por proteína) de cada estrato", color=_INK_2)
    ax_b.set_ylabel("Proteínas", color=_INK_2)
    ax_b.text(
        0.98,
        0.97,
        f"{_int(panels['n_assigned'])} proteínas con pathway\n"
        f"{_int(panels['n_unassigned'])} sin pathway (bloque denso)\n"
        f"Línea: mínimo de {panels['min_stratum']} por estrato",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
        color=_INK_2,
    )
    _title(ax_b, f"b  Estratos de grado del control ({len(strata)})")
    _style(ax_b)

    # (c) Share of the expert connections kept.
    rng = np.random.default_rng(panels["seed"])
    families = list(panels["kept"])
    top = 0.0
    for i, fam in enumerate(families):
        vals = 100.0 * panels["kept"][fam]
        color = _PERM_COLOR if fam == "perm" else _OTHER_COLOR
        size = 5 if vals.size > 100 else 12
        ax_c.scatter(
            i + rng.uniform(-0.18, 0.18, size=vals.size),
            vals,
            s=size,
            color=color,
            alpha=0.55 if vals.size > 100 else 0.8,
            linewidths=0,
            zorder=3,
        )
        med = float(np.median(vals))
        ax_c.plot([i - 0.28, i + 0.28], [med, med], color=_INK, linewidth=1.2, zorder=4)
        ax_c.text(
            i,
            float(vals.max()) + 0.8,
            f"{_dec(med, 1)} %",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color=_INK,
        )
        top = max(top, float(vals.max()))
    ax_c.set_xticks(
        range(len(families)),
        [f"{_FAMILY_LABELS.get(f, f)}\n({len(panels['kept'][f])})" for f in families],
        fontsize=6.8,
    )
    ax_c.set_xlim(-0.6, len(families) - 0.4)
    ax_c.set_ylim(0, top * 1.18)
    ax_c.yaxis.set_major_formatter(_comma(0))
    ax_c.set_ylabel("Conexiones expertas conservadas (%)", color=_INK_2)
    _title(ax_c, "c  Conexiones expertas que conserva el control")
    _style(ax_c)

    # (d) Jaccard of the expert's overlapping node pairs in two controls.
    ax_d.plot([0, 1], [0, 1], color=_BAND_COLOR, linewidth=0.8, zorder=1)
    for name, (xj, yj) in panels["pairs"].items():
        is_perm = name.startswith("perm")
        ax_d.scatter(
            xj,
            yj,
            s=7,
            color=_PERM_COLOR if is_perm else _OTHER_COLOR,
            alpha=0.6,
            linewidths=0,
            zorder=3 if is_perm else 2,
            label=(
                f"Permutada ({name}): igual que la experta"
                if is_perm
                else f"Curveball ({name})"
            ),
        )
    n_pairs = len(next(iter(panels["pairs"].values()))[0])
    ax_d.set_xlim(panels["jaccard_threshold"], 1.0)
    ax_d.set_ylim(0, 1.0)
    ax_d.xaxis.set_major_formatter(_comma(1))
    ax_d.yaxis.set_major_formatter(_comma(1))
    ax_d.set_xlabel(
        f"Jaccard del par en la experta (> {_dec(panels['jaccard_threshold'], 1)})",
        color=_INK_2,
    )
    ax_d.set_ylabel("Jaccard del mismo par en el control", color=_INK_2)
    ax_d.legend(loc="upper left", frameon=False, fontsize=6.3, labelcolor=_INK_2)
    _title(ax_d, f"d  Pares de nodos solapados ({_int(n_pairs)})")
    _style(ax_d, grid_axis="both")

    ensure_dir(path.parent)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    if preview_dir is not None:
        ensure_dir(preview_dir)
        fig.savefig(preview_dir / f"{path.stem}.png", dpi=200)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Run.
# -----------------------------------------------------------------------------


def _check(found: float, expected: float, decimals: int = 0) -> str:
    return "MATCH" if round(found, decimals) == round(expected, decimals) else "DIFF"


def run(cfg: DictConfig) -> pd.DataFrame:
    """Build the table, the figure and the log; return the table."""
    mf = cfg.mask_figures
    thr = float(mf.jaccard_threshold)
    masks = load_masks(mf)
    expert, variant, pathways = masks["expert"], masks["variant"], masks["pathways"]

    rows: list[dict[str, Any]] = [
        summary_row("pathways_before_dedup", pathways, thr),
        summary_row(str(mf.expert), expert, thr),
        summary_row(str(mf.expert_variant), variant, thr),
    ]
    kept: dict[str, np.ndarray] = {}
    strata_counts: dict[str, int] = {}
    for kind, min_size in mf.families.items():
        n_strata = (
            None
            if kind == "curveball"
            else len(strata_table(expert, None if min_size is None else int(min_size)))
        )
        row, frac = control_summary(
            str(kind), expert, masks["families"][str(kind)], thr, n_strata
        )
        rows.append(row)
        kept[str(kind)] = frac
        if n_strata is not None:
            strata_counts[str(kind)] = n_strata
    table = pd.DataFrame(rows)

    strata = strata_table(expert, int(mf.families.perm))
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in mf.pair_examples:
        kind = str(name).rsplit("_s", 1)[0]
        pairs[str(name)] = pair_jaccards(
            expert, masks["families"][kind][str(name)], thr
        )

    sizes = {
        "pathways": node_sizes(pathways),
        "expert": node_sizes(expert),
        "variant": node_sizes(variant),
    }
    size_labels = {
        "pathways": "Sin depurar",
        "expert": "Experta τ = 1",
        "variant": "τ = 0,8",
    }
    n_assigned = int(
        table.loc[table["mask"] == str(mf.expert), "covered_proteins"].iloc[0]
    )
    panels = {
        "sizes": sizes,
        "size_labels": size_labels,
        "strata": strata,
        "min_stratum": int(mf.families.perm),
        "n_assigned": n_assigned,
        "n_unassigned": int(masks["unassigned"].size),
        "kept": kept,
        "pairs": pairs,
        "jaccard_threshold": thr,
        "seed": int(cfg.seed),
    }
    preview = Path(str(mf.preview_png_dir)) if mf.preview_png_dir else None
    draw_figure(panels, Path(mf.figure), preview)

    ensure_dir(Path(mf.table).parent)
    table.to_csv(mf.table, index=False, float_format="%.6g")
    write_log(cfg, table, panels, strata_counts)
    return table


def write_log(
    cfg: DictConfig,
    table: pd.DataFrame,
    panels: Mapping[str, Any],
    strata_counts: Mapping[str, int],
) -> None:
    """The figure's numbers and their checks (aggregates only)."""
    mf = cfg.mask_figures
    exp = mf.expected
    by = table.set_index("mask")
    e = by.loc[str(mf.expert)]
    audit = parse_masks_audit(Path(mf.masks_audit_log).read_text(encoding="utf-8"))
    lines = [
        "Mask figure and summary table (outcome-free, pre-G0)",
        "=" * 66,
        f"Run (UTC)      : {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Git SHA (HEAD) : {_resolve_git_sha()}",
        "Inputs         : mask files (sha256 checked against",
        "                 manifest.csv), the pathway mask, masks_audit.txt.",
        "                 Metadata only: no patient value, no outcome.",
        f"Figure         : {Path(mf.figure).name}",
        f"Table          : {Path(mf.table).name}",
        "",
        "Expected values and cross-check with masks_audit.txt",
        "-" * 66,
    ]
    n_path = by.loc["pathways_before_dedup", "K"]
    checks: list[tuple[str, float, float, int]] = [
        ("pathways before dedup", n_path, float(exp.n_pathways_before_dedup), 0),
        ("K (expert_tau1)", e["K"], float(exp.K), 0),
        ("proteins with a pathway", e["covered_proteins"], float(exp.n_covered), 0),
        ("connections (nnz)", e["nnz"], float(exp.nnz), 0),
        ("unassigned proteins", panels["n_unassigned"], float(exp.n_unassigned), 0),
        ("strata of the primary control", strata_counts["perm"], exp.n_strata_perm, 0),
    ]
    for kind in mf.families:
        kind = str(kind)
        if kind not in audit:
            lines.append(f"  {kind}: not found in masks_audit.txt")
            continue
        checks.append(
            (f"{kind}: masks", by.loc[kind, "n_masks"], audit[kind]["n_masks"], 0)
        )
        checks.append(
            (
                f"{kind}: mean share kept",
                by.loc[kind, "frac_kept_mean"],
                audit[kind]["frac_kept_mean"],
                4,
            )
        )
        if kind in strata_counts:
            checks.append(
                (f"{kind}: strata", strata_counts[kind], audit[kind]["n_strata"], 0)
            )
    for label, found, expected, decimals in checks:
        lines.append(
            f"  {label:<34} {float(found):>10.{decimals}f} "
            f"{float(expected):>10.{decimals}f}"
            f"  {_check(float(found), float(expected), decimals)}"
        )
    lines += [
        "",
        "Panel (a), node sizes (median [q25, q75]; min–max)",
        "-" * 66,
    ]
    for name in ("pathways_before_dedup", str(mf.expert), str(mf.expert_variant)):
        r = by.loc[name]
        lines.append(
            f"  {name:<24} K {int(r['K']):>5}  median {r['size_median']:>5.0f} "
            f"[{r['size_q25']:.0f}, {r['size_q75']:.0f}]; {r['size_min']:.0f}–"
            f"{r['size_max']:.0f}; nodes < 5: {int(r['n_nodes_lt5'])}; mean degree "
            f"{r['mean_degree']:.2f}"
        )
    lines += ["", "Panel (b), degree strata of the primary control", "-" * 66]
    for r in panels["strata"].itertuples():
        lines.append(
            f"  stratum {r.stratum:>2}: degree {r.degree_min:>3}–{r.degree_max:<3} "
            f"{r.n_proteins:>5} proteins"
        )
    lines += ["", "Panel (c), share of the expert connections kept", "-" * 66]
    for kind in mf.families:
        r = by.loc[str(kind)]
        vals = panels["kept"][str(kind)]
        lines.append(
            f"  {str(kind):<13} {int(r['n_masks']):>4} masks: "
            f"mean {r['frac_kept_mean']:.4f} "
            f"(median {np.median(vals):.4f}, sd {r['frac_kept_sd']:.4f}, "
            f"{r['frac_kept_min']:.4f}–{r['frac_kept_max']:.4f}); mean |degree "
            f"change| {r['mean_abs_degree_change']:.4f}; MtM equal "
            f"{int(r['n_gram_equal'])}/{int(r['n_masks'])}"
        )
    lines += ["", "Panel (d), expert node pairs with Jaccard > threshold", "-" * 66]
    lines.append(
        f"  expert pairs: {int(e['n_pairs_jaccard_gt'])} "
        f"(threshold {mf.jaccard_threshold})"
    )
    for name, (xj, yj) in panels["pairs"].items():
        lines.append(
            f"  {name}: max |Jaccard change| {np.max(np.abs(yj - xj)):.4f}; "
            f"Jaccard in the control median {np.median(yj):.4f}, max {np.max(yj):.4f}"
        )
    for kind in mf.families:
        r = by.loc[str(kind)]
        lines.append(
            f"  {str(kind):<13} largest Jaccard of those pairs over all masks: "
            f"{r['pairs_max_jaccard']:.4f}"
        )
    log_path = Path(mf.log)
    ensure_dir(log_path.parent)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Mask figure written: %s", Path(mf.figure).name)


@hydra.main(version_base=None, config_path="../configs", config_name="mask_figures")
def main(cfg: DictConfig) -> None:
    set_all_seeds(int(cfg.seed))
    run(cfg)


if __name__ == "__main__":
    main()
